"""Strict preflight of local research tables. There is no plant signing authority in V5."""

from __future__ import annotations

import csv
import hashlib
import io
import math
from datetime import datetime, timezone

import numpy as np

from ..hami_v3.afd import ALL, incident_basis, metrics, parse_table, preset, resolve
from ..hami_v4.exchange import encoded
from ..hami_v4.spec import clean

VERSION = "incident-afd/2"
DEFAULT_FIELDS = dict(
    protocol=VERSION,
    area="receiver_surface",
    height="relative_0_1",
    unit="kW/m2",
    temperature="panel_mean_C",
    flow="branch_kg_s",
    interpolation="panel_linear",
    tube="unsupported",
    lateral="unsupported",
    direction="unsupported",
    history="unsupported",
)
REQUIRED = set(DEFAULT_FIELDS) | {
    "version",
    "source",
    "basis",
    "validFrom",
    "validUntil",
    "sha256",
    "signedBy",
    "temperatureC",
    "flowKgS",
    "alpha",
}


def utc(value):
    if not isinstance(value, str):
        raise ValueError("有效期必须包含明确时区")
    when = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if when.tzinfo is None:
        raise ValueError("有效期必须包含明确时区")
    return when.astimezone(timezone.utc)


def interval(pair, name):
    if (
        not isinstance(pair, list)
        or len(pair) != 2
        or any(type(x) not in (int, float) or not math.isfinite(x) for x in pair)
        or pair[0] >= pair[1]
    ):
        raise ValueError("缺少有效域或范围无效 " + name)
    return pair


def preflight(request, *, now=None):
    if not isinstance(request, dict) or set(request) != {"manifest", "csv", "temperatureC", "flowKgS"}:
        raise ValueError("预检须提供限值清单、CSV、屏均温和分路流量")
    meta, text = request["manifest"], request["csv"]
    if not isinstance(meta, dict) or set(meta) != REQUIRED or not isinstance(text, str):
        raise ValueError("限值清单字段或 CSV 不完整，不能补值或接受客户端核准")
    for name, value in DEFAULT_FIELDS.items():
        if meta[name] != value:
            raise ValueError("口径不支持或必需维度缺失 · " + name)
    if (
        not isinstance(meta["version"], str)
        or not meta["version"].strip()
        or meta["source"] not in ("research", "vendor")
        or not isinstance(meta["signedBy"], str)
        or (meta["source"] == "vendor" and not meta["signedBy"].strip())
    ):
        raise ValueError("缺少来源、版本或声明签发人")
    if hashlib.sha256(text.encode("utf-8")).hexdigest() != meta["sha256"]:
        raise ValueError("CSV 与声明摘要不匹配")
    start, end = utc(meta["validFrom"]), utc(meta["validUntil"])
    clock = now if now is not None else datetime.now(timezone.utc)
    if not start <= clock < end:
        raise ValueError("限值已过期或尚未生效")
    for name in ("temperatureC", "flowKgS"):
        lo, hi = interval(meta[name], name)
        value = request[name]
        if (
            type(value) not in (int, float)
            or not math.isfinite(value)
            or not lo <= value <= hi
            or (name == "flowKgS" and (lo <= 0 or value <= 0))
        ):
            raise ValueError("热状态不在有效域 · " + name)
    kind, series, flags = parse_table(text, ALL, include_flags=True)
    if kind != "absolute":
        raise ValueError("外部预检仅接受带量纲的绝对限值，形状表请走 V3 研究接口")
    alpha = meta["alpha"]
    if meta["basis"] == "absorbed" and (type(alpha) not in (int, float) or not 0 < alpha <= 1):
        raise ValueError("吸收口径缺少有效吸收率")
    # The result is a transient query, never mounted as an operational limit source.
    table = io.StringIO()
    writer = csv.writer(table)
    writer.writerow(("panel", "u", "value", "type", "unit", "forbidden", "zero_capacity"))
    for panel in ALL:
        for (u, value), blocked in zip(series[panel], flags[panel]):
            x = float(incident_basis(value, meta["basis"], alpha, meta["area"]))
            writer.writerow((panel, u, x, kind, meta["unit"], int(blocked), int(not blocked and x == 0)))
    sc = resolve(preset(source="csv", csv=table.getvalue()))
    return clean(
        dict(
            protocol=VERSION,
            version=meta["version"],
            signedBy=meta["signedBy"],
            source=meta["source"],
            sha256=meta["sha256"],
            scenario=sc.id,
            covered=list(ALL),
            validUntil=meta["validUntil"],
            state="preflight",
            compatible=True,
            approved=False,
            usableForControl=False,
            points=sum(len(a) for a in series.values()),
            basis="incident",
            unit="kW/m²",
            values=[
                dict(
                    panel=p,
                    minimum=min(x for _, x in sc.table[p]),
                    maximum=max(x for _, x in sc.table[p]),
                    forbidden=sum(flags[p]),
                )
                for p in ALL
            ],
            reason="仅通过结构和有效域预检。缺可信签发验证器，正式限值未就绪，未替换在用模型。",
        )
    )


def grid_review(q, limit, sc, grid, valid):
    """Keep the float64 verdict and exact values alongside the legacy binary32 API."""
    shape = tuple(grid)
    q, limit = (np.asarray(x, float).reshape(shape) for x in (q, limit))
    result = dict(
        protocol=VERSION,
        scenario=sc.id,
        check=sc.check,
        solve=sc.work,
        approved=False,
        fd64=encoded(q),
        afd64=encoded(limit),
        valid=bool(valid),
        basis="incident",
        unit="kW/m²",
    )
    if not valid:
        return dict(result, reason="有效域或采样不足", flags=None, extrema=None, counts=None)
    blocked = None
    if sc.table:
        panels = np.arange(shape[1]) * 16 // shape[1]
        blocked = sc.forbidden(panels[None, :], ((np.arange(shape[0]) + 0.5) / shape[0])[:, None])
    m = metrics(q, limit, sc, forbidden=blocked)
    names = (
        "no_light",
        "zero_capacity",
        "work_touch",
        "check_touch",
        "afd_touch",
        "work_over",
        "check_over",
        "afd_over",
    )
    flags = np.zeros(shape, np.uint8)
    for i, name in enumerate(names):
        flags |= m[name].astype(np.uint8) << i
    return dict(
        result,
        flags=encoded(flags, "u1"),
        bits=names,
        counts={n: int(m[n].sum()) for n in (*names, "forbidden")},
        extrema=dict(
            fd=int(q.argmax()),
            afd=int(limit.argmin()),
            margin=int(m["left"].argmin()),
            ratio=int(np.nanargmax(m["afd_ratio"])) if (limit > 0).any() else None,
        ),
        minimumRaw=float(m["raw_left"].min()),
        minimumCheck=float(m["left"].min()),
        minimumSolve=float(m["work_left"].min()),
        maxRatio=float(np.nanmax(m["afd_ratio"])) if (limit > 0).any() else None,
        maxCheckRatio=float(np.nanmax(m["check_ratio"])) if (limit > 0).any() else None,
    )
