"""Publish the paired E1 timing experiment as a four-branch V4 scene.

Optical fields are carried only between the weather knots actually referenced
by a frame or forecast. Identical per-mirror pose, power and width are shared
with the clear plan. The same payload drives the browser and Blender.
"""

from __future__ import annotations

import time
from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from ..hami_v3.common import NOTE, key
from .archive import base_scene, control, folder_for, new_id, publish, safe_id, tables
from .dispatch import fixed_trace, future, trace_point
from .exchange import encoded
from .execution import (
    Slice,
    changed,
    load_result,
    optical_timeline,
    prepare_scene,
    public_packets,
    queue,
)
from .field import Control
from .inventory import Window, inventories, replay, tail_check
from .paced import EMPTY, load_paced, move, patterns, retimed, validate
from .physics import environment, simulate
from .refine import STEPS, check_summary, reconstruct, save_check
from .resources import ensure_capacity
from .spec import HORIZON, OUT, PERIOD, STATUS, VERSION, write

TITLES = {"hold": "保持原计划", "conservative": "模拟保守", "fixed": "分批原时机", "aps": "分批重排"}
DETAILS = (
    "min_left",
    "peak_a",
    "peak_b",
    "peak_a_s",
    "peak_b_s",
    "valid",
    "first",
    "first_constraint",
    "energy",
    "optical_s",
    "raw_s",
    "temperature_s",
)


def require(ok, why):
    if not ok:
        raise ValueError(why)


def start_temperature(bank):
    cfg = bank.cfg
    return bank.plan.temp if cfg["initial"] == "steady" else np.asarray(cfg["initial_outlets"], float)


def window_log(bank, obs, mode, commands, events, policy, phases, ids):
    """Republish forecasts from the observations and the logged choice of this cycle only."""
    cfg = bank.cfg
    cases = inventories(bank) if cfg["guard_inventory"] else [bank]
    result = []
    initial = start_temperature(bank)
    for row in policy["decisions"]:
        started = time.perf_counter()
        now = row["issue"]
        end = now + HORIZON
        active = [e for c, e in zip(commands, events, strict=True) if c["request"] < now]
        pending = [e for e in active if e[0] > now]
        env = environment(bank, end, issue=now, observed=obs)
        w = Window(cases, obs, now, initial, active, env, end)
        keep = w.predict(pending, details=True)
        h = keep.summary
        tactic = None
        level = "invalid" if not h["valid"] else "hold" if h["passed"] else "risk"
        if h["passed"] and (h["min_left"] < cfg["warning"] or max(h["peak_a"], h["peak_b"]) >= 563):
            level = "watch"
        spot = h["first_location"] or h["worst"]
        n = 0
        why = "仅重放已发请求，未加入尚未发出的动作"
        if mode == "aps":
            n = row["considered"]
            why = row["reason"]
            require(
                w.current == row["current"]
                and len(pending) == row["pending"]
                and h["passed"] == row["hold_pass"],
                "重放的周期初态、在途动作或保持判定与重排试验不同",
            )
            t = row["selected_request"]
            if t is not None:
                stage = row["stage"]
                shifts = move(phases[stage], t)
                last = shifts[-1]
                extra = row["selected_return"]
                if extra is not None:
                    shifts += move(phases[1], extra)
                chosen = w.predict(shifts, details=True)
                score = chosen.summary
                require(
                    score["passed"]
                    and abs(score["energy"] - row["selected_energy"]) < 1e-8
                    and abs(max(score["peak_a"], score["peak_b"]) - row["selected_peak"]) < 1e-6,
                    "候选轨迹与已选时机不一致",
                )
                level = "act"
                tactic = dict(
                    when=t,
                    action=ids[last[1]],
                    effective=last[0],
                    label="return" if stage else policy["label"],
                    first_effective=shifts[0][0],
                    restore=extra,
                    forecast=future(bank, chosen, now),
                    fixed=fixed_trace(bank, chosen, spot),
                    **score,
                )
            elif row["timeout"]:
                level = "invalid"
            elif not h["passed"] and level != "invalid":
                level = "insufficient"
        states = future(bank, keep, now)
        for f in states + (tactic["forecast"] if tactic else []):
            f["action"] = ids[f["action"]]
        result.append(
            dict(
                issue=now,
                published=now,
                end=end,
                state=level,
                label=STATUS[level],
                reason=why,
                current=ids[w.current],
                inflight=bool(pending),
                considered=n,
                selected=tactic,
                hold=h,
                projection=states,
                elapsed=row["elapsed_s"] if mode == "aps" else time.perf_counter() - started,
                fixed=fixed_trace(bank, keep, spot),
                capability=None,
            )
        )
    return result


def frame_rows(bank, sim, obs, ids):
    rows = []
    for i, t in enumerate(sim.t):
        f = trace_point(bank, sim, i)
        f.update(
            action=ids[f["action"]],
            demand=obs.demand[sim.i[i]],
            delayed=obs.delayed[sim.i[i]],
            side="before" if i + 1 < len(sim.t) and t == sim.t[i + 1] else "after",
        )
        rows.append(f)
    return rows


def command_rows(bank, source, jobs, events, ids):
    commands = []
    prev = 0
    for p, (t, a) in zip(jobs, events, strict=True):
        c = source[p["command"] - 1]
        name = "改瞄" if p["aimed"] else "恢复" if p["added"] else "撤镜"
        commands.append(
            dict(
                request=p["request"],
                solve_end=c["solve_end"],
                verify_end=c["verify_end"],
                delivered=c["delivered"],
                start=p["start"],
                effective=t,
                ack=p["ack"],
                action=ids[a],
                before=prev,
                packet=p["packet"],
                group=p["command"],
                added=p["added"],
                removed=p["removed"],
                aimed=p["aimed"],
                label=f"{name} · {p['packet']}",
                reason=f"第 {p['command']} 次请求，按批次实际生效，未检查扫掠",
            )
        )
        prev = ids[a]
    return commands


def samples_for(ref, policy, mode):
    if mode == "aps":
        return policy["samples"]
    return [s for s in ref["samples"] if s["branch"] == ("aps" if mode == "fixed" else mode)]


def track(mode, source, bank, jobs, events, stat, ids, model, policy, ref, phases):
    cfg = bank.cfg
    obs = environment(bank, cfg["tail"])
    initial = start_temperature(bank)
    start = source.data["branches"]["aps" if mode in ("fixed", "aps") else mode]["commands"]
    commands = command_rows(bank, start, jobs, events, ids)
    sim = simulate(bank, obs, 0, cfg["tail"], 0, initial, events)
    review = replay(bank, obs, initial, events, stat["pending"], sim)
    truncated, motion = tail_check(bank, sim, stat["pending"])
    summary = sim.summary
    samples = samples_for(ref, policy, mode)
    original = next(s for s in samples if s["dt"] == cfg["dt"] and s["kg"] == cfg["inventory"])
    check_summary(summary, original)
    inventory_ok = all(r["passed"] for r in review)
    nominal = bool(summary["passed"] and not truncated)
    passed = bool(
        nominal
        and (inventory_ok or not cfg["guard_inventory"])
        and not (mode == "aps" and policy["timed_out"])
    )
    if truncated:
        summary["reasons"].append("truncated")
    if cfg["guard_inventory"] and not inventory_ok:
        summary["reasons"].append("inventory")
    if mode == "aps" and policy["timed_out"]:
        summary["reasons"].append("timeout")
    summary.update(
        title=TITLES[mode],
        mode=mode,
        changed=stat["unique"],
        commands=len(commands),
        total_actions=stat["moves"],
        truncated=truncated,
        tail_change_c=motion,
        inventory_passed=inventory_ok,
        nominal_passed=nominal,
        passed=passed,
        **{k: sum(r[k] for r in commands) for k in ("added", "removed", "aimed")},
    )
    if mode == "aps":
        summary["gain_mwh"] = policy["gain_mwh"]
    # The conservative schedule is fixed at source. Its for-display bank stores
    # only active weather intervals. Do not invent a forecast outside them.
    log = [] if mode == "conservative" else window_log(bank, obs, mode, commands, events, policy, phases, ids)
    model["branches"][mode] = dict(
        id=model["id"],
        branch=mode,
        summary=summary,
        commands=commands,
        decisions=log,
        inventory=review,
        frames=frame_rows(bank, sim, obs, ids),
    )
    return dict(summary=summary, inventory=review, trials=policy["candidates"] if mode == "aps" else [])


def pack_optics(bank, switches, events, actions, images):
    ids = {0: 0}
    for item, (_, a) in zip(switches, events, strict=True):
        if not a:
            continue
        ids[a] = len(actions)
        actions.append(Control("batch" + str(ids[a]), item.on, item.pose, "分批动作端点"))
        images.append(bank.images[a])
    return ids


def encode_fields(model, actions, images, bank):
    # Store only fields that the declared frames or forecast actually touch.
    knots = bank.sky.knots
    seen = {i: [len(knots), 0] for i in range(len(actions))}
    for branch in model["branches"].values():
        points = list(branch["frames"])
        for d in branch["decisions"]:
            points.extend(d["projection"])
            if d["selected"]:
                points.extend(d["selected"]["forecast"])
        indices = bank.sky.interval(np.asarray([p["phase"] for p in points]))[0]
        for j, p in zip(indices, points, strict=True):
            pair = seen[p["action"]]
            pair[0] = min(pair[0], int(j))
            pair[1] = max(pair[1], int(j) + 2)
    seen[0] = [0, len(knots)]
    need = 0
    for i, (action, (origin, q)) in enumerate(zip(actions, images, strict=True)):
        lo, hi = seen[i]
        if lo >= hi:
            continue
        require(origin <= lo and hi <= origin + len(q), "活跃时段的热图标尺不完整")
        block = q[lo - origin : hi - origin]
        need += (
            block.nbytes
            + len(action.on)
            + (0 if np.array_equal(action.pose, bank.plan.pose) else len(action.on) * 32)
        )
        if need > 180 * 2**20:
            raise MemoryError("该时钟的逐批三维热图超过 180 MiB，请增大每批镜数，原试算仍可查看")
        if i and np.array_equal(action.pose, bank.plan.pose):
            data = dict(
                plan=action.plan,
                mask_id=key(action.on),
                label=action.label,
                reason=action.reason,
                on=encoded(action.on, "u1"),
                count=int(action.on.sum()),
                shared_pose=True,
                q=encoded(block),
            )
        else:
            data = control(bank.s, action.pose, action.on, action.label, action.reason, block)
        data["q_first"] = lo
        model["controls"][str(i)] = data


def build(source, parent, ref, original, identifier, notify):
    policy = dict(original)
    commands = validate(source.data, ref)
    require(not policy["timed_out"], "存在周期超时，保留原分批试验")
    policy["label"] = commands[0]["label"]
    require(
        ref["branches"]["conservative"]["execution_ok"],
        "模拟保守分支有在途动作或未确认回执，无法生成完整四分支回放",
    )
    require(ref["branches"]["hold"]["moves"] == 0, "保持分支包含额外投撤镜")
    params = ref["params"]
    # Show the paired stock hypothesis at which the original schedule reached
    # its highest audited temperature. The same set of five inventories remains.
    cfg = dict(parent.cfg, inventory=float(policy["graph"]["kg"]))
    parent = SimpleNamespace(**{**vars(parent), "cfg": cfg, "sky": replace(parent.sky, cfg=cfg)})
    model = base_scene(
        identifier,
        parent.s,
        parent.sc,
        cfg,
        parent.sky.knots,
        parent.sky.trans,
        parent.sky.cells,
        parent.shape0,
        "V4",
    )
    model.update(
        start=0,
        end=cfg["tail"],
        static=parent.plan.meta,
        period=PERIOD,
        horizon=HORIZON,
        case=f"E1 分批 · {params['capacity']}面/{params['spacing']}s",
        remarks=f"原发令与重排均分批执行 · 显示原时机峰温对应库存 {cfg['inventory']:g} kg/屏 · 未核连续扫掠",
        pacing=dict(
            source=ref["run"],
            source_sha=source.signature,
            trial=ref["trial"],
            trial_sha=ref["seal"],
            pace=policy["pace"],
            pace_sha=policy["seal"],
            original=policy["original"],
            requests=policy["requests"],
            candidate=policy["candidate"],
            mirrors=policy["mirrors"],
            params=params,
            nominal_kg=ref["inventory"],
            display_kg=cfg["inventory"],
            notice=policy["note"],
        ),
    )
    old_changes, old_events, phases = [], [], None
    work = {}
    actions = [Control("base", parent.plan.on, parent.plan.pose, "原晴空基准")]
    images = [(0, parent.display[0])]
    for k in ("hold", "conservative", "fixed", "aps"):
        notify(TITLES[k] + " · 核对逐批光斑与两条盐路")
        which = "aps" if k == "fixed" else k
        src = retimed(source, policy["requests"]) if k == "aps" else source
        changes, jobs, stat = queue(src, which, params, EMPTY)
        matches = policy["packets"] if k == "aps" else [p for p in ref["packets"] if p["branch"] == which]
        require(
            public_packets(dict(packets=[dict(branch=which, **j) for j in jobs])) == matches,
            "逐批镜号、生效或回执与原试算不符",
        )
        require(
            len(changes) == len(jobs) and len(jobs) <= 600, "分批动作未完整生效或超过单分支显示预算 600 批"
        )
        if k == "aps":
            require(all(p.label == q.label for p, q in zip(changes, old_changes)), "重排镜单变化")
            events = [(c.second, e[1]) for c, e in zip(changes, old_events)]
        else:
            bank, events = optical_timeline(parent, changes, notify, full_knots=k == "fixed", capture=True)
            ids = pack_optics(bank, changes, events, actions, images)
        if k == "fixed":
            phases = patterns(commands, params, jobs, events)
            old_changes, old_events = changes, events
        work[k] = track(
            k, src, bank, jobs, events, stat, ids, model, policy, ref, phases if k == "aps" else None
        )
    notify("封存逐批镜单、预测与热图")
    encode_fields(model, actions, images, parent)
    context = SimpleNamespace(s=parent.s, plan=parent.plan, actions=actions)
    return model, work, context


def replay_bank(scene, parent, mode, notify):
    """Do not trust summary scalars. Recreate actual optics from the archived masks."""
    track = scene.data["branches"][mode]
    changes = []
    last = 0
    f = scene.controls
    requests = {}
    params = scene.data["pacing"]["params"]
    for c in track["commands"]:
        idx = c["action"]
        mask, pose, _ = f[idx]
        label = key(pose, mask)
        require(
            c["before"] == last and label == scene.data["controls"][str(idx)]["plan"],
            "重放时动作顺序或镜单有变化",
        )
        require(
            c["start"] >= c["request"] and c["effective"] >= c["start"] and c["ack"] >= c["effective"],
            "时钟倒置",
        )
        diff = changed(*f[last][:2], mask, pose)
        require(
            0 < len(diff) <= params["capacity"] and len(diff) == c["added"] + c["removed"] + c["aimed"],
            "逐批镜数不符",
        )
        if changes:
            require(c["effective"] - changes[-1].second >= params["spacing"], "分批时钟间隔过小")
        # A mask reveals membership, not the within-batch order. Check the
        # expected order between batches after canonicalizing simultaneous KKS.
        packets = sorted(diff.tolist(), key=scene.data["kks"].__getitem__, reverse=c["group"] == 2)
        requests.setdefault(c["request"], []).extend(packets)
        changes.append(Slice(c["effective"], mask, pose, label))
        last = idx
    if mode in ("fixed", "aps"):
        meta = scene.data["pacing"]
        slots = meta["original" if mode == "fixed" else "requests"]
        require(list(requests) == slots, "已生效的请求时刻不符")
        kks = np.asarray(scene.data["kks"])
        for j, group in enumerate(requests.values()):
            seq = kks[group].tolist()
            require(
                seq == sorted(seq, reverse=bool(j)) and len(seq) == len(set(seq)) == meta["mirrors"],
                "KKS 顺序或镜数不符",
            )
    bank, events = optical_timeline(parent, changes, notify, capture=True)
    for c, (_, a) in zip(track["commands"], events, strict=True):
        j = c["action"]
        start, field = bank.images[a]
        i = scene.data["controls"][str(j)]["q_first"]
        stored = f[j][2].reshape(-1, field.shape[-1])
        require(
            i <= start
            and start + len(field) <= i + len(stored)
            and np.allclose(field, stored[start - i : start - i + len(field)], atol=1e-7, rtol=0),
            "重放批次光斑与可视化数据不符",
        )
    return bank, events


def check_timed(scene, notify=print, *, reference=None):
    """Independent execution-clock recheck also works without the source archive."""
    parent, _ = reconstruct(scene, notify, base_only=True)
    cfg = parent.cfg
    start = start_temperature(parent)
    steps = [dt for dt in STEPS if dt <= cfg["dt"]]
    records = []
    for mode in TITLES:
        notify(TITLES[mode] + " · 重建实际镜单并逐档复核")
        branch = scene.data["branches"][mode]
        bank, events = replay_bank(scene, parent, mode, notify)
        for dt in steps:
            params = dict(cfg, dt=dt)
            view = SimpleNamespace(**{**vars(bank), "cfg": params, "sky": replace(bank.sky, cfg=params)})
            env = environment(view, cfg["tail"])
            for j, b in enumerate(inventories(view)):
                sim = simulate(b, env, 0, cfg["tail"], 0, start, events)
                state = sim.summary
                if not j and dt == cfg["dt"]:
                    check_summary(state, branch["summary"])
                    frames = branch["frames"]
                    require(np.array_equal(sim.t, [f["t"] for f in frames]), "页面时钟缺项")
                    for k, v in (
                        ("mw", sim.power),
                        ("temp", sim.temp),
                        ("flow", sim.flow),
                        ("left", sim.values[:, 2]),
                        ("ratio", sim.values[:, 1]),
                    ):
                        require(
                            np.allclose(
                                v,
                                np.asarray([f[k] for f in frames], float),
                                atol=1e-7,
                                rtol=0,
                                equal_nan=True,
                            ),
                            "画面与实际重放不符 · " + k,
                        )
                kg = b.cfg["inventory"]
                short, change = tail_check(b, sim, False)
                if reference is not None:
                    logged = next(r for r in reference[mode] if r["dt"] == dt and r["kg"] == kg)
                    check_summary(state, logged)
                    require(
                        logged["truncated"] == short and logged["thermal_optical"] == state["passed"],
                        "源试算判定与重建不一致",
                    )
                records.append(
                    dict(
                        branch=mode,
                        dt=dt,
                        kg=kg,
                        nominal=j == 0,
                        passed=bool(state["passed"] and not short),
                        truncated=short,
                        movement=change,
                        **{k: state[k] for k in DETAILS},
                    )
                )
    return save_check(scene, steps, records)


def create(run, trial, pace=None, notify=print, *, identifier=None, expected=None):
    started = time.perf_counter()
    scene, parent = prepare_scene(run, expected, notify)
    ref = load_result(run, scene.signature, trial)
    policy = load_paced(ref, pace)
    require(policy and policy["version"] == VERSION, "未找到对应的重排试验")
    identifier = safe_id(identifier or new_id("V4P"))
    root = folder_for(identifier)
    ensure_capacity(OUT, 4)
    root.mkdir(exist_ok=False, parents=True)
    try:
        model, records, context = build(scene, parent, ref, policy, identifier, notify)
        write(
            root / "input.json",
            dict(
                id=identifier,
                cfg=model["cfg"],
                pacing=model["pacing"],
                scenario=model["scenario"],
                case=model["case"],
                notice=NOTE,
            ),
        )
        tables(root, model, context, records)

        def verify(linked):
            checks = check_timed(linked, notify, reference={m: samples_for(ref, policy, m) for m in TITLES})
            require(checks["stats"]["aps"]["passed"] == policy["outcome"]["passed"], "重排总判定与来源不一致")
            for mode, branch in [("hold", "hold"), ("conservative", "conservative"), ("fixed", "aps")]:
                require(
                    checks["stats"][mode]["passed"] == ref["branches"][branch]["passed"],
                    "原分批判定与来源不一致",
                )

        result = publish(root, model, started, before_publish=verify)
        notify("三维与 Blender 共用分批事件 " + identifier)
        return result
    except Exception as exc:
        if (root / "manifest.json").is_file():
            (root / "manifest.json").replace(root / "invalid.json")
        write(root / "failure.json", dict(id=identifier, status="无法评估", reason=str(exc), notice=NOTE))
        raise
