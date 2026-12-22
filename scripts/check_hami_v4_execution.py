"""Exercise the same request lists under finite throughput, refusal, lost ACK and delay.
This offline test writes only new supplementary trials. It never rewrites an original scene.
"""

from __future__ import annotations

import argparse
import time

from cspaps.hami_v3.common import NOTE, csv_out, sha
from cspaps.hami_v4.archive import folder_for
from cspaps.hami_v4.execution import (
    load_result,
    new_id,
    prepare_scene,
    run_trial,
    save_result,
    settings,
)
from cspaps.hami_v4.refine import reviewed
from cspaps.hami_v4.resources import limit
from cspaps.hami_v4.spec import OUT, read, write

DEST = OUT / "validation" / "execution"


def require(x, msg):
    if not x:
        raise ValueError(msg)


def profiles(name):
    capacities = {
        "B": [64, 32, 16, 12, 10, 8, 7, 6, 5, 4, 3],
        "G": [64, 32, 24, 16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4],
        "combined": [8, 4, 2, 1],
        "W-guard": [4096, 3072, 2048, 1536, 1024, 768, 640, 512, 448, 384, 320, 256, 192, 128, 64],
    }
    for n in [14500, *capacities[name]]:
        yield f"w{n}", dict(capacity=n)
    if name in ("B", "G"):
        yield "gap", dict(capacity=16, spacing=2)
        yield "lag", dict(capacity=16, extra=8)
        yield "no-ack", dict(capacity=16, miss_ack=True)
        for n in [1, 5, 10, 25, 50, 100]:
            yield f"refused{n}", dict(capacity=16, refuse=n)
    if name == "combined":
        yield "no-ack", dict(capacity=4, miss_ack=True)
        yield "refused2", dict(capacity=4, refuse=2)
        yield "lag", dict(capacity=2, extra=12)


def check_full(v, ref):
    key = lambda r: (r["branch"], r["dt"], r["kg"])
    err = 0
    for a, b in zip(sorted(v["samples"], key=key), sorted(ref["records"], key=key), strict=True):
        require(key(a) == key(b), "库存或时钟")
        require((a["thermal_optical"] and not a["truncated"]) == b["passed"], "全量执行判定")
        for metric in ("peak_a", "peak_b", "min_left", "energy", "optical_s", "temperature_s"):
            err = max(err, abs(a[metric] - b[metric]))
    require(err < 1e-6, "执行复核数值不一致")
    return err


def freeze(tag, scene, entries, report):
    records = []
    result = {}
    primary = report["stats"]["aps"]
    for k, item in entries.items():
        aps = item["branches"]["aps"]
        require(item["scene_sha"] == scene.signature, "原归档不匹配")
        if k == "w14500":
            result["max_error"] = check_full(item, report)
            require(aps["passed"] == primary["passed"], "整批结果")
        if k == "no-ack":
            partner = entries["w4" if tag == "combined" else "w16"]
            require(aps["missing"] == 1 and not aps["passed"], "缺回执须保留失败")
            require(item["samples"] == partner["samples"], "回执不得改变已执行的光学或热工状态")
        if k.startswith("refused"):
            require(not aps["passed"] and aps["rejected"] >= item["params"]["refuse"], "拒动未被捕获")
        require(
            item["comparison_allowed"] == (aps["passed"] and item["branches"]["conservative"]["passed"]),
            "收益口径",
        )
        require((item["gain_mwh"] is not None) == item["comparison_allowed"], "无效热量差")
        for branch, stat in item["branches"].items():
            seq = [s for s in item["packets"] if s["branch"] == branch]
            cfg = item["params"]
            require(
                all(
                    r["submitted"] <= cfg["capacity"] and r["due"] >= r["scheduled"] + cfg["extra"]
                    for r in seq
                ),
                "时钟或批量上限",
            )
            require(all(v["due"] - u["due"] >= cfg["spacing"] for u, v in zip(seq, seq[1:])), "批次间隔")
            require(sum(r["applied"] for r in seq) == stat["moves"], "生效计数")
            records.append(
                dict(
                    name=tag,
                    case=k,
                    run=item["run"],
                    trial=item["trial"],
                    **cfg,
                    **stat,
                    gain_mwh=item["gain_mwh"] if branch == "aps" else None,
                    seal=item["seal"],
                    scene_sha=scene.signature,
                    notice=NOTE,
                )
            )
    result.update(
        run=scene.data["id"],
        scene=scene.signature,
        trials={k: item["trial"] for k, item in entries.items()},
        samples=sum(len(i["samples"]) for i in entries.values()),
    )
    dest = DEST / tag
    csv_out(dest / "results.csv", records)
    result["sha"] = sha(dest / "results.csv")
    write(dest / "checked.json", result)
    print(tag, "checked", len(records), result["samples"], result["max_error"])


def main():
    limit()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="*", default=["B", "G", "combined", "W-guard"])
    parser.add_argument("--fresh", action="store_true")
    args = parser.parse_args()
    idx = read(OUT / "showcase.json")
    if (OUT / "expanded.json").exists():
        idx.update(read(OUT / "expanded.json"))
    for name in args.cases:
        scene, parent = prepare_scene(idx[name], notify=print)
        ref = reviewed(read(folder_for(idx[name]) / "manifest.json"))
        registry = DEST / name / "index.json"
        ids = {} if args.fresh or not registry.exists() else read(registry)
        entries = {}
        for tag, opts in profiles(name):
            if tag not in ids:
                at = time.perf_counter()
                result = run_trial(parent, scene, opts)
                tr = save_result(scene, result, new_id("EXEC"), time.perf_counter() - at)
                ids[tag] = tr["trial"]
                write(registry, ids)
            entry = load_result(idx[name], scene.signature, ids[tag])
            require(settings(opts) == entry["params"], "试算配置已变化")
            entries[tag] = entry
            a = entry["branches"]["aps"]
            print(
                name,
                tag,
                entry["trial"],
                a["first_command_last"],
                a["passed"],
                a["peak"],
                a["worst_gap"],
                a["first_constraint"],
                entry["gain_mwh"],
                flush=True,
            )
        freeze(name, scene, entries, ref)


if __name__ == "__main__":
    main()
