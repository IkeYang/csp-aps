"""Receding-horizon advisory, request vs. effect, and counterfactual event branches."""

from __future__ import annotations

import time

import numpy as np

from .field import locate
from .inventory import Window, inventories, replay, tail_check
from .physics import environment, simulate
from .spec import HORIZON, PERIOD, STATUS


def planned(bank):
    if "boost" in bank.labels:
        return [(45, bank.labels.index("boost")), (150, 0)]
    return []


def effect(bank, request, action):
    # The total request-to-effect delay is an explicit simulation input.
    # The measured compute cost is logged and compared to its budget separately.
    d = bank.cfg["delay"]
    return dict(
        request=request,
        solve_end=request + d * 0.30,
        verify_end=request + d * 0.40,
        delivered=request + d * 0.5,
        start=request + d * 0.5,
        effective=request + d,
        ack=request + d + 0.2,
        action=action,
        label=bank.labels[action],
    )


def trace_point(bank, sim, i):
    v = sim.values[i]
    pos = locate(bank, sim.ids[i, 2]) if sim.ids[i, 2] >= 0 else None
    return dict(
        t=sim.t[i],
        phase=sim.phase[i],
        action=int(sim.state[i]),
        mw=sim.power[i],
        flow=sim.flow[i],
        temp=sim.temp[i],
        factor=sim.mult[i],
        valid=sim.valid[i],
        fd=v[0],
        ratio=v[1],
        left=v[2],
        raw=v[3],
        spot_q=v[4],
        spot_l=v[5],
        work_left=v[6],
        tight=pos,
    )


def future(bank, sim, issue):
    """Samples are actual model states, taken after effects if times coincide."""
    times = issue + np.array([0, 15, 30, 45, 60, 75, 90, 105, 120, 135, 150, 165, 180])
    idx = np.searchsorted(sim.t, times, side="right") - 1
    return [trace_point(bank, sim, i) for i in idx]


def fixed_trace(bank, sim, spot):
    """Keep the *same* audit cell across a prediction, including pre/post states."""
    if not spot:
        return None
    j = spot["mesh"]
    absolute = sum(len(g.panel) for g in bank.s.grids[:j]) + spot["cell"]
    k = np.searchsorted(bank.lookup, absolute)
    if k >= len(bank.lookup) or bank.lookup[k] != absolute:
        raise ArithmeticError("预测诊断网格未保留")
    ix, frac = bank.sky.interval(sim.phase)
    value = bank.q[sim.state, ix, k] * (1 - frac) + bank.q[sim.state, ix + 1, k] * frac
    limit = sim.mult[:, bank.panel[k]] * bank.shape[k]
    return dict(spot=spot, t=sim.t, fd=value, afd=limit)


def schedule(bank, mode, initial, obs):
    """Only commit the current decision. A queued command must complete before replacement."""
    cfg = bank.cfg
    delay = cfg["delay"]
    queue = []
    logs = []
    comparisons = []
    restore = False
    default = planned(bank)
    schedule_enabled = True
    hypotheses = inventories(bank) if cfg["guard_inventory"] else [bank]
    for now in range(0, cfg["tail"], PERIOD):
        started = time.perf_counter()
        inflight = [(j["effective"], j["action"]) for j in queue if j["effective"] > now]
        end = now + HORIZON
        env = environment(bank, end, issue=now, observed=obs)
        window = Window(
            hypotheses, obs, now, initial, [(j["effective"], j["action"]) for j in queue], env, end
        )
        current = window.current
        baseline = inflight + (
            [(t + delay, a) for t, a in default if t >= now]
            if schedule_enabled and mode != "conservative"
            else []
        )
        hold = window.predict(baseline, details=True)
        h = hold.summary
        level = "invalid" if not h["valid"] else "hold" if h["passed"] else "insufficient"
        if h["passed"] and (h["min_left"] < cfg["warning"] or max(h["peak_a"], h["peak_b"]) >= 563):
            level = "watch"
        status = "保持当前镜位"
        target = None
        selected = None
        capability = None
        attempt = []
        action_time = now + delay
        next_default = next((a for t, a in default if t == now), None) if schedule_enabled else None
        if mode == "hold":
            target = next_default
            if target is not None:
                status = "执行预排投撤"
            if not h["passed"]:
                status = "沿用原方案，保留预测越线记录"
        elif inflight:
            status = "在途镜单尚未生效"
        elif mode == "conservative":
            # The comparison deliberately reserves a fixed share of the allowed
            # mirrors at the cloud warning. It uses no future observed weather.
            schedule_enabled = False
            if now == 0 and cfg["weather"] != "clear" and bank.cons != 0:
                target = bank.cons
                status = "模拟保守预撤"
                restore = True
            elif restore and now >= 150:
                test = window.predict([(action_time, 0)])
                if test.summary["passed"]:
                    target = 0
                    status = "重新复核后恢复基准"
                    restore = False
        elif not window.valid:
            level = "invalid"
            status = "当前状态无有效限值"
        elif not h["passed"]:
            risk = h["first"]
            if risk is None:
                risk = now
            too_late = action_time >= risk - 1.0e-9
            # A future scheduled addition can be cancelled before it starts.
            defer = schedule_enabled and any(t >= now and a != 0 for t, a in default)
            if defer:
                keep = window.predict([])
                attempt.append((now, current, keep, "defer"))
            if not too_late:
                # The last usable release before the predicted crossing is a
                # candidate, alongside earlier actions for downstream heat.
                latest = now + max(0, int(np.floor((risk - now - delay - 1.0e-8) / PERIOD))) * PERIOD
                if schedule_enabled:
                    future_add = [t for t, a in default if t >= now and a != 0]
                    if future_add:
                        latest = min(latest, min(future_add))
                for when in sorted(set([now, latest, max(now, latest - PERIOD)])):
                    for ai, action in enumerate(bank.actions):
                        if ai == current or action.label == "boost" or action.label.startswith("reserve"):
                            continue
                        candidate = window.predict([(when + delay, ai)])
                        attempt.append((when, ai, candidate, action.label))
            feasible = [r for r in attempt if r[2].summary["passed"]]
            if feasible:

                when, ai, proposal, name = max(feasible, key=lambda row: row[2].summary["energy"])
                level = "act"
                selected = dict(
                    when=when,
                    action=ai,
                    label=name,
                    effective=(when if name == "defer" else when + delay),
                    **proposal.summary,
                    forecast=future(bank, proposal, now),
                )
                if when == now:
                    schedule_enabled = False
                    target = ai
                    status = "暂缓预排补投" if name == "defer" else bank.actions[ai].reason
                    restore = ai != 0
                else:
                    status = f"预计 {when} s 发起调整，下一周期重算"
            else:
                status = (
                    "当前动作来不及"
                    if too_late
                    else "本扇区候选无法消除风险"
                    if cfg["dispatch"] == "E1"
                    else "权限内未找到及时可行的候选"
                )
                if not h["valid"]:
                    status = "限值在预测窗口出域，未获全程有效候选"
                # Preserve actual controls on an unresolved risk. Never insert
                # a fictitious successful switch or silently relax the limit.
                if cfg["dispatch"] == "E1" and not too_late and h["valid"]:
                    full = next(
                        (
                            i
                            for i, c in enumerate(bank.actions)
                            if c.label.startswith("cut") and not c.on[bank.s.sector == 0].any()
                        ),
                        None,
                    )
                    if full is not None:
                        # A bound only. No zero-time physical motion is ever scheduled.
                        bound = window.predict([], start_action=full, details=True)
                        capability = dict(**bound.summary, label="假设立即全撤 E1 · 仅作能力检查")
                        if not capability["passed"]:
                            status = "仅调 E1 不足 · 即时全撤试算仍未通过"
                if next_default is not None:
                    schedule_enabled = False
                    status += "，停止预排补投"
        elif restore and current != 0:
            # Try full restoration first, then less withdrawal. All proposals
            # start from the executed state including the same two salt trains.
            for ai, c in enumerate(bank.actions):
                if ai == current or c.label == "boost" or bank.counts[ai] < bank.counts[current]:
                    continue
                if ai != 0 and not c.label.startswith("cut"):
                    continue
                if ai != 0 and bank.counts[ai] == bank.counts[current]:
                    continue
                candidate = window.predict([(action_time, ai)])
                attempt.append((now, ai, candidate, "return"))
            passed = [r for r in attempt if r[2].summary["passed"] and r[2].summary["energy"] >= h["energy"]]
            if passed:
                _, target, proposal, _ = max(passed, key=lambda r: r[2].summary["energy"])
                status = "回投复核通过" if target == 0 else "分批恢复 · 复核通过"
                selected = dict(
                    when=now,
                    action=target,
                    label="return",
                    effective=action_time,
                    **proposal.summary,
                    forecast=future(bank, proposal, now),
                )
                restore = target != 0
        else:
            target = next_default
            if target is not None:
                status = "按预排镜单运行"
        elapsed = time.perf_counter() - started
        if elapsed > cfg["timeout"]:
            raise TimeoutError("无法评估 · 调度求解超时，未发布候选")
        if target is not None and target != current and not inflight:
            event = effect(bank, now, target)
            event.update(before=current, reason=status)
            queue.append(event)
        for when, a, trial, name in attempt:
            comparisons.append(
                dict(
                    issue=now,
                    request=when,
                    action=a,
                    label=name,
                    plan=bank.actions[a].plan,
                    effective=when if name == "defer" else when + delay,
                    **trial.summary,
                )
            )
        focus = h["first_location"] or h["worst"]
        if mode != "aps" and level == "insufficient":
            level = "risk"
        if selected is not None:
            selected["fixed"] = fixed_trace(bank, proposal, focus)
        logs.append(
            dict(
                issue=now,
                end=end,
                state=level,
                label=STATUS[level],
                reason=status,
                current=current,
                inflight=bool(inflight),
                considered=len(attempt),
                selected=selected,
                hold=h,
                projection=future(bank, hold, now),
                elapsed=elapsed,
                published=now,
                capability=capability,
                fixed=fixed_trace(bank, hold, focus),
            )
        )
    return queue, logs, comparisons


def analyze(bank, notify=lambda msg: None, *, frozen=None):
    cfg = bank.cfg
    end = cfg["tail"]
    initial = bank.plan.temp if cfg["initial"] == "steady" else np.asarray(cfg["initial_outlets"], float)
    obs = environment(bank, end)
    # First compilation of the numerical kernels must not count as a missed decision.
    simulate(bank, obs, 0, 2, 0, initial, [])
    records = {}
    modes = [("hold", "沿用原方案"), ("conservative", "模拟保守运行"), ("aps", "预测调度")]
    if frozen is not None:
        modes.append(("fixed", "固定动作对照"))
    for mode, title in modes:
        notify("核对" + title + " · 16 屏 / 双盐路")
        if mode == "fixed":
            commands, decision, trials = [dict(c) for c in frozen], [], []
            prev, last = 0, -1.
            for cmd in commands:
                if (cmd["before"] != prev or not 0 <= cmd["action"] < len(bank.actions)
                        or not last < cmd["effective"] <= end):
                    raise ValueError("固定动作不能与本次镜单或时钟对应")
                prev, last = cmd["action"], cmd["effective"]
        else:
            commands, decision, trials = schedule(bank, mode, initial, obs)
        sim = simulate(bank, obs, 0, end, 0, initial, [(j["effective"], j["action"]) for j in commands])
        actual = [j for j in commands if j["effective"] <= end]
        pending = len(actual) != len(commands)
        changed = set()
        totals = dict(added=0, removed=0, aimed=0)
        for j in actual:
            a, b = (bank.actions[j[k]] for k in ("before", "action"))
            aim = a.on & b.on & (a.pose != b.pose).any(axis=1)
            changed.update(np.flatnonzero((a.on != b.on) | aim).tolist())
            j.update(added=int((b.on & ~a.on).sum()), removed=int((a.on & ~b.on).sum()), aimed=int(aim.sum()))
            for k in totals:
                totals[k] += j[k]
        stats = sim.summary
        truncated, movement = tail_check(bank, sim, pending)
        review = replay(bank, obs, initial, [(j["effective"], j["action"]) for j in commands], pending, sim)
        stats.update(
            inventory_passed=all(r["passed"] for r in review),
            nominal_passed=stats["passed"] and not truncated,
        )
        if cfg["guard_inventory"] and not stats["inventory_passed"]:
            stats["passed"] = False
            stats["reasons"].append("inventory")
        if truncated:
            stats["passed"] = False
            stats["reasons"].append("truncated")
        stats.update(
            title=title,
            mode=mode,
            changed=len(changed),
            commands=len(commands),
            truncated=bool(truncated),
            tail_change_c=movement,
            total_actions=sum(totals.values()),
            **totals,
        )
        records[mode] = dict(
            trace=sim, summary=stats, commands=commands, decisions=decision, trials=trials, inventory=review
        )
    a = records["aps"]["summary"]
    c = records["conservative"]["summary"]
    a["gain_mwh"] = a["energy"] - c["energy"] if a["passed"] and c["passed"] else None
    return records, obs
