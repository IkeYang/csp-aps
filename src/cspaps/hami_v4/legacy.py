"""Read V3's archived static or transient mirror states without changing the historical job."""

from __future__ import annotations

import shutil
import time

import numpy as np
import pandas as pd

from ..hami_study import replay_cloud
from ..hami_v3.afd import resolve
from ..hami_v3.common import OUT as V3_ROOT
from ..hami_v3.common import incident, key, location, masked, means, sha, snapshot
from ..hami_v3.jobs import run_path
from .archive import base_scene, control, folder_for, new_id, publish, safe_id
from .plans import beams
from .spec import DEFAULT, read, write


def verify_library(s, sc, meta, event, options, static):
    """Authenticate the V3 optical inputs even for externally stored V3 libraries.

    The older catalog binds inputs with the clock-v2 identifier. Reconstruct
    exact cloud transmission (multiplication and division by DNI loses bits).
    Thermal outputs are independently read from the signed trajectory.
    """
    from ..clouds import CloudField
    from ..hami_v3.afd import ALL

    cloud_panel = event.get("cloud_panel") or event["panel"]
    cloud = replay_cloud(s.model, ALL.index(cloud_panel), "sudden")
    tau = CloudField([cloud], s.start).transmittance(
        s.model.field.xyz[:, :2], s.start + pd.Timedelta(seconds=285)
    )
    if (
        not np.array_equal(options["ids"], s.model.field.ids)
        or not np.array_equal(options["kks"], s.kks)
        or not np.array_equal(s.dni * tau, options["dni_under"])
        or meta["input_id"] != s.signature
        or meta["scene"]["id"] != sc.id
        or meta["target"] != event["panel"]
    ):
        raise ValueError("V3 控制库镜位、云图或场景不匹配")
    # Old fixed-plan archives can carry a frozen state even when the
    # displayed scene itself was configured as a re-optimization.
    for fixed in (False, True):
        token = key(
            np.array(
                [
                    "clock-v2",
                    s.signature,
                    sc.id,
                    cloud_panel,
                    event["panel"],
                    str(meta["mask_scope"]),
                    str(fixed),
                ]
            ),
            static["pose"],
            options["masks"],
            options["poses"],
            tau,
            static["outlets"],
            options["initial_temp"],
        )
        if token == meta["library"] == event["library_id"]:
            return tau
    raise ValueError("V3 控制库光学摘要不匹配")


def source(eid):
    safe_id(eid)
    for folder in ("static", "replays", "replays_extended"):
        p = V3_ROOT / folder / eid
        if (p / "checksums.json").is_file():
            return p
    return run_path(eid)


def available():
    found = []
    for group in ("static/*", "replays/*", "replays_extended/R-*", "runs/*/*"):
        for p in V3_ROOT.glob(group + "/summary.json"):
            if not (p.parent / "checksums.json").exists():
                continue
            summary = read(p)
            found.append(
                dict(
                    id=p.parent.name,
                    scenario=summary["scenario"],
                    mode=summary["mode"],
                    time=summary["time"],
                    code=summary["scenario_id"],
                )
            )
    return sorted(found, key=lambda r: r["id"], reverse=True)


def import_run(eid, notify=print, identifier=None):
    tic = time.perf_counter()
    folder = source(eid)
    hashes = read(folder / "checksums.json")

    def checked(name):
        if name not in hashes or sha(folder / name) != hashes[name]:
            raise ValueError(f"{eid} 的 {name} 与归档不匹配")
        return folder / name

    notify("核验 V3 镜位、KKS 与场景版本")
    cfg0 = read(checked("config.json"))
    r = read(checked("result.json"))
    sc = resolve(cfg0["afd"]["config"])
    s = snapshot(cfg0["time"], cfg0["dni"])
    if (
        cfg0["scenario_id"] != sc.id
        or r["summary"]["scenario_id"] != sc.id
        or r["summary"]["experiment"] != eid
        or cfg0["input_id"] != s.signature
        or r["snapshot"] != s.signature
        or not np.array_equal(s.kks, r["kks"])
        or not np.array_equal(s.model.field.xyz, r["coords"])
        or not np.array_equal(s.sector, r["sector"])
    ):
        raise ValueError("V3 运行编号、限值或镜场几何不匹配")
    runid = identifier or new_id("V3")
    root = folder_for(runid)
    root.mkdir(exist_ok=False, parents=True)
    spec = sc.cfg
    cfg = {
        **DEFAULT,
        "time": s.start.isoformat(),
        "dni": s.dni,
        "scenario": sc.code,
        "modifier": sc.modifier,
        "mode": "single",
        "beta": spec["beta"],
        "scope": spec["scope"],
        "flow": cfg0["flows"],
        "weather": "break" if "event" in r else "clear",
        "source": spec["source"],
        "background": spec["background"],
        "csv": spec.get("csv", ""),
        "mean_kw": sc.level,
        "a": spec["thermal"]["a"],
        "b": spec["thermal"]["b"],
    }
    g = s.grids[0]
    shape = sc.shape(g.panel, (g.cell_z - s.model.rec.bottom) / s.model.rec.height)
    frames, ops = [], []
    static = r["frames"][0]
    rawfiles = {}
    if "event" in r:
        event = r["event"]
        prefix = folder if (folder / "control_library.npz").exists() else None
        if prefix is None:
            for path in (V3_ROOT / "events").glob("*/library.json"):
                if read(path)["library"] == event["library_id"]:
                    prefix = path.parent
                    break
        if prefix is None or read(prefix / "library.json")["library"] != cfg0["library"]:
            raise ValueError("V3 光学控制库不可用")
        if folder == prefix:
            checked("library.json")
            checked("control_library.npz")
        rawfiles = {k: sha(prefix / k) for k in ("library.json", "control_library.npz")}
        with (
            np.load(prefix / "control_library.npz") as options,
            np.load(checked("static.npz")) as static_arrays,
        ):
            tau = verify_library(s, sc, read(prefix / "library.json"), event, options, static_arrays)
            poses = options["poses"]
        df = pd.read_csv(checked("timeline.csv"))
        with np.load(checked("trajectory.npz")) as tr:
            if not np.allclose(tr["t"], df.time_s, atol=1.0e-9, rtol=0):
                raise ValueError("动态时钟不匹配")
            factors = tr["factor"].min(axis=1)
            temp = tr["salt"][:, 2]
            mask = tr["masks"]
            pose_ids = tr["pose_ids"]
            states = tr["state_index"]
            lookup = {v: i for i, v in enumerate(tr["number"])}
        if not np.array_equal(states, df.state_index):
            raise ValueError("动作时钟不匹配")
        centre = s.model.field.xyz[
            s.sector == r["panels"].index(event.get("cloud_panel") or event["panel"]), :2
        ].mean(axis=0)
        cloud = [*centre, 485.0, 0.9]
        trans = np.array([tau, np.ones(s.n)])
        clouds = [[cloud], [[*centre, 485.0, 0.0]]]
        model = base_scene(runid, s, sc, cfg, [0.0, 1.0], trans, clouds, shape, eid)
        model["edge"] = 70.0 / 485
        notify("用 V3 逐镜姿态独立重建动态光斑")
        for state, i in lookup.items():
            pos = poses[pose_ids[i], s.sector]
            b = beams(s, pos)
            maps = np.stack([incident(masked(b, x), g, mask[i]) for x in trans])
            model["controls"][str(i)] = control(s, pos, mask[i], "V3-" + str(state), "原归档执行状态", maps)
        from .exchange import decoded

        for row in r["frames"][1:]:
            m = row["step"]
            i = lookup[states[m]]
            q = decoded(model["controls"][str(i)]["q"]).reshape(2, -1)
            pred = q[0] + row["tau"] * (q[1] - q[0])
            if not (
                np.allclose(pred, row["q"], atol=1.0e-7, rtol=0)
                and np.array_equal(mask[i], row["mask"])
                and np.allclose(
                    np.array(row["L"], float),
                    shape * factors[m, g.panel],
                    rtol=0,
                    atol=1.0e-7,
                    equal_nan=True,
                )
            ):
                raise ValueError(f"V3 第 {m} 帧热图或实际镜单不匹配")
        for j, row in enumerate(df.itertuples()):
            idx = lookup[states[j]]
            spot = None
            if row.tight_mesh >= 0 and row.tight_cell >= 0:
                mesh = int(row.tight_mesh)
                spot = dict(
                    mesh=mesh,
                    grid="×".join(map(str, s.grids[mesh].shape[::-1])),
                    **location(s.grids[mesh], int(row.tight_cell)),
                )
            frames.append(
                dict(
                    t=row.time_s,
                    side=row.side,
                    phase=row.recovery,
                    action=idx,
                    mw=row.power_mw,
                    flow=[row.flow_a, row.flow_b],
                    temp=temp[j],
                    factor=factors[j],
                    valid=row.domain,
                    fd=row.peak_kw,
                    ratio=row.max_afd,
                    left=row.min_left,
                    raw=row.raw_left,
                    tight=spot,
                    spot_q=row.tight_q,
                    spot_l=row.tight_L,
                    peak_a=row.peak_a_c,
                    peak_b=row.peak_b_c,
                )
            )
        for move in r.get("batches", []):
            i = int(np.searchsorted(df.time_s, move["leave_s"] + 1.0e-8, side="right") - 1)
            if i >= 0:
                ops.append(
                    dict(
                        request=move["sent_s"],
                        effective=move["leave_s"],
                        ack=move.get("ack_s"),
                        delivered=move["delivered_s"],
                        before=frames[max(0, i - 1)]["action"],
                        action=frames[i]["action"],
                        label="V3",
                        reason="执行归档",
                        added=move["added"],
                        removed=move["removed"],
                        aimed=move["moved"],
                    )
                )
        summary = dict(
            title="V3 动态归档",
            mode="aps",
            energy=event["energy_mwh"],
            peak_a=event["peak_a_c"],
            peak_b=event["peak_b_c"],
            peak_fd=event["peak_kw"],
            min_left=event["min_left"],
            max_afd=event["max_afd"],
            first=event.get("first_over_s"),
            truncated=event["truncated"],
            passed=event["passed"],
            valid=not event.get("invalid_s", 0),
            reasons=event["reason"].split("|"),
            optical_s=event["over_s"],
            temperature_s=event["over_temp_s"],
            mean_online=np.dot(np.diff(df.time_s), df.online.to_numpy()[:-1])
            / (df.time_s.iloc[-1] - df.time_s.iloc[0]),
            min_online=df.online.min(),
            total_actions=event["actions"],
            commands=len(ops),
            first_constraint=event.get("tight_panel"),
            tight_s=event.get("tight_time_s"),
        )
        for name in ("timeline.csv", "mirror_actions.csv.gz", "decisions.csv"):
            if name in hashes:
                shutil.copy2(checked(name), root / name)
    else:
        model = base_scene(runid, s, sc, cfg, [0.0, 1.0], np.ones((2, s.n)), [[], []], shape, eid)
        pos = np.asarray(static["pose"])[s.sector]
        mask = np.asarray(static["mask"], bool)
        q = incident(beams(s, pos), g, mask)
        factors = sc.correction(means(static["outlet"]), static["flows"])
        if not (
            np.allclose(q, static["q"], rtol=0, atol=1.0e-7)
            and np.allclose(shape * factors[g.panel], static["L"], atol=1.0e-7, rtol=0)
        ):
            raise ValueError("静态网格与镜单不匹配")
        model["controls"]["0"] = control(s, pos, mask, "base", "V3 静态镜单", np.stack([q, q]))
        summary = dict(
            title="V3 静态归档",
            mode="aps",
            energy=None,
            peak_a=static["outlet"][0][-1],
            peak_b=static["outlet"][1][-1],
            peak_fd=max(g["q"] for g in r["grids"]),
            min_left=r["summary"]["min_left"],
            max_afd=r["summary"]["max_check"] * sc.check,
            mean_online=static["online"],
            min_online=static["online"],
            optical_s=None,
            total_actions=0,
            passed=static["passing"],
            valid=True,
            reasons=[r["summary"]["reason"]],
            commands=0,
        )
        frames = [
            dict(
                t=0,
                phase=0,
                action=0,
                side="after",
                factor=factors,
                temp=static["outlet"],
                valid=True,
                mw=static["power"],
                flow=static["flows"],
                fd=summary["peak_fd"],
                left=summary["min_left"],
                ratio=summary["max_afd"],
            )
        ]
    shutil.copy2(checked("mirrors.csv"), root / "mirrors.csv")
    write(root / "input.json", dict(source=eid, v3_checksums=hashes, library_sha256=rawfiles, cfg=cfg0))
    model["branches"]["aps"] = dict(
        id=runid, branch="aps", frames=frames, summary=summary, commands=ops, decisions=[]
    )
    model.update(
        start=frames[0]["t"],
        end=frames[-1]["t"],
        static=r["summary"],
        period=15,
        horizon=0,
        remarks="V3 原始回放 · 逐屏温度为 2,000 kg 档，动态限值与峰温为五档包络"
        if "event" in r
        else "V3 原始静态 · 按所选场景重建",
    )
    return publish(root, model, tic)
