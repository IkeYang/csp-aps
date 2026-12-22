"""Replay a wide-cloud nominal dispatch, then compare independently recomputed dispatches."""

from argparse import ArgumentParser
from pathlib import Path

from cspaps.hami_v3.common import csv_out
from cspaps.hami_v4.archive import folder_for, run
from cspaps.hami_v4.exchange import load_scene
from cspaps.hami_v4.field import prepare
from cspaps.hami_v4.inventory import replay
from cspaps.hami_v4.physics import environment, simulate
from cspaps.hami_v4.plans import solve_plan
from cspaps.hami_v4.resources import limit
from cspaps.hami_v4.spec import normalize, read, write
from cspaps.hami_v4.verify import direct


def compare(folder):
    limit()
    key = read(folder / "index.json")["scope-all-900"]
    prior = load_scene(folder_for(key), key).data
    edits = prior["branches"]["aps"]["commands"]
    events = [(e["effective"], e["action"]) for e in edits]
    records = []
    for dt in [1.0, 0.5, 0.25]:
        cfg, sc = normalize(dict(prior["cfg"], dt=dt))
        p = solve_plan(cfg, sc)
        bank = prepare(p, cfg)
        for t, a in [(0, 0), *events]:
            if prior["controls"][str(a)]["plan"] != bank.actions[a].plan:
                raise ValueError("逐镜指向和投撤清单不一致")
        obs = environment(bank, 900)
        trial = simulate(bank, obs, 0, 900, 0, p.temp, events)
        for r in replay(bank, obs, p.temp, events, False, trial):
            records.append(dict(source=key, dt=dt, **r))
        print(dt, [(r["kg"], r["passed"], r["peak_a"]) for r in records[-5:]], flush=True)
        csv_out(folder / "fixed.csv", records)
        del bank
    ids = {}
    checks = []
    for dt, guard in ((0.5, False), (0.25, False), (0.25, True)):
        label = "scope-all-" + ("guard" if guard else str(dt))
        meta = run(dict(prior["cfg"], dt=dt, guard_inventory=guard), name=label)
        s = meta["summary"]["aps"]
        print(label, meta["id"], s["passed"], s["peak_a"], s["min_online"], s["gain_mwh"], flush=True)
        ids[label] = meta["id"]
        write(folder / "margin.json", ids)
        checks.extend(direct(folder_for(meta["id"]), [0, 112, 195, 375, 900]))
        csv_out(folder / "margin_direct.csv", checks)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    compare(parser.parse_args().folder)
