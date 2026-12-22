"""Supplement frozen action review; never overwrite original comparisons or re-optimize.
Exercise the six demonstration cases on finer clocks and compare *both* feasible strategies.
"""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

from cspaps.hami_v3.common import NOTE, csv_out, sha
from cspaps.hami_v4.archive import folder_for
from cspaps.hami_v4.exchange import load_scene
from cspaps.hami_v4.inventory import inventories, tail_check
from cspaps.hami_v4.physics import environment, simulate
from cspaps.hami_v4.refine import TRACKS, reconstruct, reviewed
from cspaps.hami_v4.resources import ensure_capacity, limit
from cspaps.hami_v4.spec import OUT, read, write


def main():
    limit()
    keys = read(OUT / "showcase.json") | read(OUT / "expanded.json")
    root = OUT / "validation/substeps"
    root.mkdir(parents=True, exist_ok=True)
    ensure_capacity(root, 5)
    steps = [1 / 32, 1 / 64, 1 / 128]
    rows = []
    stats = {}
    for name in ("W-all", "W-guard", "G", "B", "combined", "A"):
        run = keys[name]
        scene = load_scene(folder_for(run), run)
        signed = reviewed(read(folder_for(run) / "manifest.json"))
        if not signed:
            raise ValueError("先运行正式复核")
        bank, ids = reconstruct(scene, lambda *_: None)
        cfg = bank.cfg
        assert cfg["initial"] == "steady"
        cmds = {
            mode: [(v["effective"], ids.index(v["action"])) for v in scene.data["branches"][mode]["commands"]]
            for mode in TRACKS
        }
        base = len(rows)
        for dt in steps:
            settings = dict(cfg, dt=dt)
            view = SimpleNamespace(**{**vars(bank), "cfg": settings, "sky": replace(bank.sky, cfg=settings)})
            obs = environment(view, cfg["tail"])
            for model in inventories(view):
                kg = model.cfg["inventory"]
                for mode in TRACKS:
                    sim = simulate(model, obs, 0, cfg["tail"], 0, bank.plan.temp, cmds[mode], details=False)
                    trunc, movement = tail_check(model, sim, False)
                    m = sim.summary
                    diff = m["energy"] - scene.data["branches"][mode]["summary"]["energy"]
                    if abs(diff) > 1e-7:
                        raise ArithmeticError("固定指令热量不一致")
                    rows.append(
                        dict(
                            case=name,
                            run=run,
                            branch=mode,
                            kg=kg,
                            dt=dt,
                            required=(kg == cfg["inventory"] or cfg["guard_inventory"]),
                            truncated=trunc,
                            valid=m["valid"],
                            passed=bool(m["passed"] and not trunc),
                            peak_a=m["peak_a"],
                            peak_b=m["peak_b"],
                            peak_a_s=sim.t[sim.temp[:, 0, -1].argmax()],
                            peak_b_s=sim.t[sim.temp[:, 1, -1].argmax()],
                            min_left=m["min_left"],
                            energy=m["energy"],
                            delta=diff,
                            movement=movement,
                            notice=NOTE,
                        )
                    )
                    del sim
            print(name, dt, len(rows), flush=True)
            csv_out(root / "samples.csv", rows)
        for mode in TRACKS:
            prev = next(r for r in signed["outcomes"] if r["branch"] == mode)
            items = [r for r in rows[base:] if r["branch"] == mode and r["required"]]
            ok = all(r["passed"] for r in items)
            stats[name + "." + mode] = dict(
                prior=prev["passed"],
                substeps=ok,
                eligible=ok and prev["passed"],
                checked=len(items),
                worst_c=max(max(r["peak_a"], r["peak_b"]) for r in items),
                min_left=min(r["min_left"] for r in items),
                failed=sum(not r["passed"] for r in items),
                max_heat_difference=max(abs(r["delta"]) for r in items),
            )
            print(name, mode, stats[name + "." + mode], flush=True)
        del bank, scene, view, model, obs
    write(
        root / "result.json",
        dict(
            file=sha(root / "samples.csv"),
            stats=stats,
            count=len(rows),
            steps=steps,
            notice=NOTE,
            method="固定已执行动作和时钟，仅细化泵目标采样及热工积分。所有初始方案均为既有静态稳态。",
        ),
    )


if __name__ == "__main__":
    main()
