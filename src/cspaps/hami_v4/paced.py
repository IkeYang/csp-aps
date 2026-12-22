"""One preselected E1 intervention and its return, with finite throughput in each prediction.

The set and order of KKS are fixed inputs to this conditional timing study. Only issue
times are reconsidered. The original controller, failed execution and its comparisons
remain immutable. These are endpoint tests, not continuous slew simulations.
"""

from __future__ import annotations

import time
from types import SimpleNamespace

import numpy as np

from ..hami_v3.common import NOTE, csv_out, sha
from .archive import new_id, safe_id
from .execution import (
    audit_track,
    finish_result,
    load_result,
    optical_timeline,
    prepare_scene,
    public_packets,
    queue,
    write_members,
)
from .inventory import Window, inventories
from .physics import environment, simulate
from .spec import HORIZON, OUT, PERIOD, VERSION, digest, read

EMPTY = np.empty(0, dtype=int)
STAGES = ("intervene", "return")
FILES = {"samples.csv", "decisions.csv", "candidates.csv", "packets.csv", "members.csv.gz", "trace.csv"}
NOTICE = "预选同一组 E1 镜，按发布的天气逐轮重选请求时刻。按批次端点复核，未验证连续扫掠。"
CLOCK_FIELDS = ("request", "solve_end", "verify_end", "delivered", "start", "effective", "ack")


def validate(data, ref):
    commands = data["branches"]["aps"]["commands"]
    cfg = data["cfg"]
    if (
        cfg["dispatch"] != "E1"
        or cfg["boost"]
        or len(commands) != 2
        or commands[-1]["action"] != 0
        or commands[0]["action"] == 0
    ):
        raise ValueError("重选时机仅用于 E1 一次调整并恢复基准的工况，不含预排增投")
    if ref["params"]["refuse"] or ref["params"]["miss_ack"]:
        raise ValueError("拒动或回执缺失时，无法确认可用于重排的镜集")
    if not ref["branches"]["aps"]["execution_ok"]:
        raise ValueError("原 APS 分批动作未完成，无法配对")
    if any(c["effective"] - c["request"] != cfg["delay"] or c["ack"] < c["effective"] for c in commands):
        raise ValueError("原事件发送与生效时钟不符")
    return commands


def retimed(scene, times):
    """A view for queue(), without mutating clocks used by the sealed replay."""
    original = scene.data["branches"]["aps"]["commands"]
    commands = []
    for c, request in zip(original, times):
        shift = request - c["request"]
        commands.append({**c, **{k: c[k] + shift for k in CLOCK_FIELDS}})
    return SimpleNamespace(
        data=dict(scene.data, branches={"aps": {"commands": commands}}), controls=scene.controls
    )


def patterns(commands, params, packets, events):
    """Find relative completion and ACK times, independent of the original request gaps."""
    phases = []
    for j, c in enumerate(commands, 1):
        ids = [a for r, (_, a) in zip(packets, events, strict=True) if r["command"] == j]
        delta = c["effective"] - c["request"] + params["extra"]
        if not ids:
            raise ValueError("原请求缺少应生效批次")
        offsets = [(delta + i * params["spacing"], a) for i, a in enumerate(ids)]
        ack = offsets[-1][0] + (c["ack"] - c["effective"])
        phases.append(dict(offsets=offsets, ack=ack))
    if phases[-1]["offsets"][-1][1] != 0:
        raise ValueError("原回投末批没有恢复基准")
    return phases


def move(phase, t):
    return [(t + offset, action) for offset, action in phase["offsets"]]


def timings(now, stop, phases, stage, spacing, first_risk):
    """All release slots whose entire command and ACK fit inside the prediction.

    Keep a single intervention (no early return scheduled) as a candidate.
    A future release suggested by a forecast is NOT committed in advance.
    """
    if stage >= len(phases):
        return
    a = phases[stage]
    for request in range(now, stop + 1, PERIOD):
        if request + a["ack"] > stop:
            break
        if first_risk is not None and request + a["offsets"][0][0] >= first_risk:
            break
        change = move(a, request)
        yield (request,), change
        if stage:
            continue
        b = phases[stage + 1]
        for restore in range(request + PERIOD, stop + 1, PERIOD):
            if restore + b["ack"] > stop:
                break
            if restore < request + a["ack"] or restore + b["offsets"][0][0] < change[-1][0] + spacing:
                continue
            yield (request, restore), change + move(b, restore)


def stats(s):
    return dict(
        passed=s["passed"],
        valid=s["valid"],
        first=s["first"],
        energy=s["energy"],
        min_left=s["min_left"],
        peak_a=s["peak_a"],
        peak_b=s["peak_b"],
    )


def rank(r):
    # No penalty coefficient. Fewer actions break exact heat ties.
    return (r["energy"], -r["commands"], r["request"] or 0)


def dispatch(bank, obs, initial, phases, spacing, notify):
    cfg = bank.cfg
    models = inventories(bank) if cfg["guard_inventory"] else [bank]
    requests = []
    events = []
    decisions = []
    alternatives = []
    ready = 0
    for now in range(0, cfg["tail"], PERIOD):
        started = time.perf_counter()
        stage = len(requests)
        end = now + HORIZON
        pending = [e for e in events if e[0] > now]
        env = environment(bank, end, issue=now, observed=obs)
        w = Window(models, obs, now, initial, events, env, end)
        h = w.predict(pending, details=True).summary
        base = dict(issue=now, stage=stage, kind="hold", request=None, restore=None, commands=0, **stats(h))
        rows = [base]
        committed = None
        timed_out = False
        if now < ready:
            reason = "等待已发批次生效及回执"
        elif not w.valid:
            reason = "当前状态出域"
        elif stage == 2:
            reason = "已完成一次调整与恢复" if h["passed"] else "一次调整后仍有风险"
        elif stage == 0 and h["passed"]:
            reason = "预测通过，保持原镜单"
        else:
            reason = "继续维持" if h["passed"] else "可用时机内未找到通过的方案"
            for slots, changes in timings(now, min(end, cfg["tail"]), phases, stage, spacing, h["first"]):
                if time.perf_counter() - started > cfg["timeout"]:
                    timed_out = True
                    break
                score = w.predict(changes).summary
                rows.append(
                    dict(
                        issue=now,
                        stage=stage,
                        kind=STAGES[stage],
                        request=slots[0],
                        restore=slots[1] if len(slots) > 1 else None,
                        commands=len(slots),
                        **stats(score),
                    )
                )
        selected = max((r for r in rows if r["passed"]), key=rank, default=None)
        elapsed = time.perf_counter() - started
        if timed_out or elapsed > cfg["timeout"]:
            reason = "本周期超时，维持已执行状态"
            selected = None
            timed_out = True
        elif selected and selected["commands"]:
            if selected["request"] == now:
                committed = STAGES[stage]
                requests.append(now)
                events.extend(move(phases[stage], now))
                ready = now + phases[stage]["ack"]
                if not stage:
                    ready = max(ready, events[-1][0] + spacing - phases[1]["offsets"][0][0])
                reason = "发起调整" if not stage else "发起恢复"
            else:
                reason = "下一发布周期再评估"
        for r in rows:
            r["selected"] = r is selected
        alternatives.extend(rows)
        decisions.append(
            dict(
                issue=now,
                end=end,
                stage=stage,
                pending=len(pending),
                current=int(w.current),
                waiting=now < ready and committed is None,
                reason=reason,
                considered=len(rows) - 1,
                feasible=sum(r["passed"] for r in rows[1:]),
                hold_pass=h["passed"],
                hold_first=h["first"],
                hold_min=h["min_left"],
                hold_peak=max(h["peak_a"], h["peak_b"]),
                selected_request=selected["request"] if selected else None,
                selected_return=selected["restore"] if selected else None,
                selected_energy=selected["energy"] if selected else None,
                selected_peak=max(selected["peak_a"], selected["peak_b"]) if selected else None,
                selected_min=selected["min_left"] if selected else None,
                issued=committed,
                elapsed_s=elapsed,
                timeout=timed_out,
            )
        )
        if len(rows) > 1 or committed:
            notify(f"{now} s · {len(rows) - 1} 个时机组合 · {reason}")
    return requests, events, decisions, alternatives


def trace(bank, obs, start, events, kg):
    """Compare two actual trajectories with the SAME model, not envelopes across inventories."""
    sample = SimpleNamespace(**{**vars(bank), "cfg": dict(bank.cfg, inventory=kg)})
    sim = simulate(sample, obs, 0, bank.cfg["tail"], 0, start, events)
    t = np.arange(0, bank.cfg["tail"] + 1)
    ids = np.searchsorted(sim.t, t, side="right") - 1
    return dict(
        t=t,
        online=bank.counts[sim.state[ids]],
        mw=sim.power[ids],
        w8=sim.temp[ids, 0, -1],
        e8=sim.temp[ids, 1, -1],
        gap=sim.values[ids, 2],
    ), sim.summary


def calculate(scene, parent, ref, notify=lambda _: None):
    commands = validate(scene.data, ref)
    cfg = parent.cfg
    params = ref["params"]
    n = len([r for r in ref["packets"] if r["branch"] == "aps"])
    if n * len(parent.sky.knots) > 3950:
        raise MemoryError("重选时机的光学网格过多，请增大每批镜数")
    switches, original, _ = queue(scene, "aps", params, EMPTY)
    if len(original) != len(switches):
        raise ValueError("原 APS 分批动作不完整")
    expected = [r for r in ref["packets"] if r["branch"] == "aps"]
    if expected != public_packets(dict(packets=[dict(branch="aps", **p) for p in original])):
        raise ValueError("原 APS 批次与镜单不符")
    bank, old_events = optical_timeline(parent, switches, notify, full_knots=True)
    phases = patterns(commands, params, original, old_events)
    obs = environment(bank, cfg["tail"])
    start = parent.plan.temp if cfg["initial"] == "steady" else np.asarray(cfg["initial_outlets"], float)
    simulate(bank, obs, 0, 2, 0, start, [])
    notify("逐轮比较同一镜组的发令时机")
    requests, events, decisions, choices = dispatch(bank, obs, start, phases, params["spacing"], notify)
    new_switches, jobs, stat = queue(retimed(scene, requests), "aps", params, EMPTY)
    if len(new_switches) != len(events) or any(
        t != s.second or (a and bank.execution_labels[a] != s.label)
        for (t, a), s in zip(events, new_switches, strict=True)
    ):
        raise ArithmeticError("预测与实际排程不符")
    for item, prior in zip(jobs, original):
        if item["members"] != prior["members"] or item["plan"] != prior["plan"]:
            raise ArithmeticError("时间重排不能改变批次或 KKS")
    notify("重排结束，固定请求与逐批生效时钟进行加密复核")
    outcome, jobs, samples = audit_track(bank, events, jobs, stat, "aps", start)
    timed_out = any(r["timeout"] for r in decisions)
    if timed_out:
        outcome.update(passed=False, reason="、".join(filter(None, [outcome["reason"], "决策超时"])))
    # Exact counterpart for the main chart. The horizon and heat totals retain their own clocks.
    kg = ref["branches"]["aps"]["peak_inventory"]
    before, one = trace(bank, obs, start, old_events, kg)
    after, two = trace(bank, obs, start, events, kg)
    if not np.allclose(
        [one["energy"], two["energy"]], [ref["branches"]["aps"]["heat"], outcome["heat"]], atol=1e-8, rtol=0
    ):
        raise ArithmeticError("已执行热量与时序图不一致")
    compare = outcome["passed"] and ref["branches"]["conservative"]["passed"]
    return dict(
        params=params,
        reference=ref["seal"],
        guard=cfg["guard_inventory"],
        inventory=cfg["inventory"],
        candidate=scene.data["controls"][str(commands[0]["action"])]["plan"],
        mirrors=sum(r["submitted"] for r in original if r["command"] == 1),
        original=[r["request"] for r in commands],
        requests=requests,
        period=PERIOD,
        horizon=HORIZON,
        note=NOTICE,
        dt=cfg["dt"],
        comparison_allowed=compare,
        gain_mwh=outcome["heat"] - ref["branches"]["conservative"]["heat"] if compare else None,
        outcome=outcome,
        decisions=decisions,
        candidates=choices,
        timed_out=timed_out,
        samples=samples,
        packets=[dict(branch="aps", **p) for p in jobs],
        graph=dict(kg=kg, before=before, after=after),
    )


def directory(run, trial):
    return OUT / "pacing" / safe_id(run) / safe_id(trial)


def save(scene, ref, result, identifier, elapsed):
    tag = dict(
        run=ref["run"],
        trial=ref["trial"],
        pace=safe_id(identifier),
        scene_sha=scene.signature,
        execution_sha=ref["seal"],
        notice=NOTE,
    )
    out = directory(ref["run"], ref["trial"]) / identifier
    out.mkdir(exist_ok=False, parents=True)
    for name in ("decisions", "candidates", "packets", "samples"):
        data = public_packets(result) if name == "packets" else result[name]
        csv_out(out / (name + ".csv"), [dict(**tag, **row) for row in data] or [dict(**tag, empty=True)])
    curves = []
    g = result["graph"]
    for key in ("before", "after"):
        series = g[key]
        for j in range(len(series["t"])):
            curves.append(
                dict(**tag, clock=key, kg=g["kg"], step=result["dt"], **{k: v[j] for k, v in series.items()})
            )
    csv_out(out / "trace.csv", curves)
    write_members(out, scene, tag, result["packets"])
    return finish_result(out, tag, result, elapsed)


def load_paced(ref, identifier=None):
    root = directory(ref["run"], ref["trial"])
    if identifier is None:
        files = sorted(root.glob("PACE-*/result.json"))
        if not files:
            return None
        identifier = files[-1].parent.name
    path = root / safe_id(identifier)
    data = read(path / "result.json")
    seal = data.pop("seal")
    if (
        data["reference"] != ref["seal"]
        or data["scene_sha"] != ref["scene_sha"]
        or data["trial"] != ref["trial"]
        or data["run"] != ref["run"]
        or data["pace"] != identifier
        or data["params"] != ref["params"]
        or data["version"] != VERSION
        or digest(data) != seal
        or set(data["files"]) != FILES
        or any(sha(path / k) != data["files"][k] for k in FILES)
    ):
        raise ValueError("重排试验与原始执行时钟或明细不匹配")
    return dict(data, seal=seal)


def evaluate(run, trial, notify=print, *, expected=None, identifier=None):
    start = time.perf_counter()
    scene, parent = prepare_scene(run, expected, notify)
    ref = load_result(run, scene.signature, trial)
    result = calculate(scene, parent, ref, notify)
    return save(scene, ref, result, identifier or new_id("PACE"), time.perf_counter() - start)
