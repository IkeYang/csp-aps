"""Recheck the two E1 aiming movements of a sealed V4 run with sampled mirror kinematics.

Only mirrors that stay in service are eligible. The command ledger and the weather
are inputs, never re-optimized. Unit normals follow a shortest arc under a quintic
progress law. Neither stow nor drive-specific acceleration limits are inferred.
"""

from __future__ import annotations

import time
from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from ..hami import beams_at
from ..hami_v3.common import NOTE, csv_out, heat, incident
from .archive import base_scene, control, folder_for, new_id, publish, safe_id, tables
from .dispatch import trace_point
from .exchange import decoded, encoded, load_scene
from .field import Control, delta_indices, project, supports
from .inventory import inventories, tail_check
from .physics import environment, simulate
from .plans import beams
from .refine import reconstruct, save_check
from .resources import ensure_capacity
from .spec import HORIZON, OUT, PERIOD, VERSION, write

STEPS = (0.25, 0.125, 0.0625, 0.03125, 0.015625)
DISPLAY = 0.03125
FINE = STEPS[-1]
TITLES = {"hold": "原方案保持", "conservative": "模拟保守", "fixed": "到位切换", "aps": "改瞄轨迹"}
LABEL = "固定原指令 · 仅改瞄镜作最短法向弧的五次平滑运动 · 停镜动作仍按端点 · 未经设备标定"
FIELDS = (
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


def require(value, message):
    if not value:
        raise ValueError(message)


def unit(x):
    size = np.linalg.norm(x, axis=-1, keepdims=True)
    require(np.all(size > 1e-10), "法向或光线退化")
    return x / size


def quintic(u):
    u = np.clip(u, 0.0, 1.0)
    return u**3 * (10 + u * (-15 + 6 * u))


def mirror_path(a, b, u):
    """Stable spherical interpolation, including a pair of nearly equal unit normals."""
    a, b = unit(a), unit(b)
    cosine = np.sum(a * b, axis=-1, keepdims=True)
    ortho = b - a * cosine
    theta = np.arctan2(np.linalg.norm(ortho, axis=-1, keepdims=True), cosine)
    require(np.all(theta < np.pi - 1e-6), "近反向法向无法唯一插值")
    k = np.asarray(quintic(u))
    scale = k * np.sinc(k * theta / np.pi) / np.sinc(theta / np.pi)
    return unit(np.cos(k * theta) * a + scale * ortho)


def intercept(xyz, n, sun, radius):
    """First forward intersection of a reflected solar ray with the cylinder, ENU."""
    dot = np.sum(n * sun, axis=-1, keepdims=True)
    require(np.all(dot > 0), "镜面背光")
    ray = 2 * n * dot - sun
    v = ray[:, :2]
    x = xyz[:, :2]
    a = np.sum(v * v, axis=1)
    h = np.sum(x * v, axis=1)
    c = np.sum(x * x, axis=1) - radius**2
    disc = h * h - a * c
    require(np.all((a > 1e-14) & (disc > 0) & (h < 0) & (c > 0)), "转动中有反射线未命中吸热器圆柱")
    t = c / (np.sqrt(disc) - h)
    point = xyz + t[:, None] * ray
    az = np.degrees(np.arctan2(point[:, 0], point[:, 1])) % 360.0
    return np.column_stack((az, point[:, 2]))


def normals(xyz, pose, sun, radius):
    rad = np.deg2rad(pose[:, 0])
    aim = np.column_stack((radius * np.sin(rad), radius * np.cos(rad), pose[:, 1]))
    return unit(unit(aim - xyz) + sun)


def eligible(scene):
    d = scene.data
    require(
        d["version"] == VERSION and d["origin"] == "V4" and not d.get("pacing") and not d.get("motion"),
        "仅支持 V4 主事件的改瞄动作",
    )
    cfg = d["cfg"]
    commands = d["branches"]["aps"]["commands"]
    require(
        cfg["dispatch"] == "E1" and not cfg["boost"] and cfg["early"] == 0 and len(commands) == 2,
        "需要一次 E1 在投改瞄和恢复，且不含预投镜或云边提前",
    )
    a, b = commands
    for c in commands:
        times = [
            c.get(key)
            for key in ("request", "solve_end", "verify_end", "delivered", "start", "effective", "ack")
        ]
        require(
            all(isinstance(t, (float, int)) and not isinstance(t, bool) and np.isfinite(t) for t in times)
            and times == sorted(times)
            and d["start"] <= times[0]
            and times[-1] <= d["end"],
            "改瞄指令的求解、复核、送达、执行与回执时间必须完整有序",
        )
    require(
        a["before"] == b["action"] == 0
        and a["action"] == b["before"] != 0
        and a["action"] in scene.controls
        and a["ack"] <= b["request"]
        and a["effective"] < b["start"],
        "命令没有构成完整的改瞄与恢复",
    )
    duration = a["effective"] - a["start"]
    require(
        0.5 <= duration <= 8
        and duration == b["effective"] - b["start"]
        and all(t % DISPLAY == 0 for c in commands for t in (c["start"], c["effective"])),
        "两次动作须等长、各为 0.5 到 8 秒，起转与到位须对齐 1/32 秒的轨迹采样",
    )
    left, p, _ = scene.controls[0]
    right, q, _ = scene.controls[a["action"]]
    selected = np.flatnonzero((p != q).any(axis=1))
    require(
        np.array_equal(left, right)
        and 0 < len(selected) <= 64
        and left[selected].all()
        and (scene.sector[selected] == 0).all()
        and all(c["aimed"] == len(selected) and not (c["added"] or c["removed"]) for c in commands),
        "只处理 1 至 64 面始终在投的 E1 镜，不推测撤镜轨迹",
    )
    return selected


def direction(t, cmds):
    leg = 0 if t < cmds[1]["start"] else 1
    cmd = cmds[leg]
    progress = np.clip((t - cmd["start"]) / (cmd["effective"] - cmd["start"]), 0, 1)
    return leg, float(1 - progress if leg else progress)


def subset_clock(bank, dt):
    # Keep the physical pump's sample-and-hold period fixed across thermal subdivisions.
    cfg = dict(
        bank.cfg,
        dt=dt,
        pump_period=bank.cfg.get("pump_period", bank.cfg["dt"]),
        pump_phase=bank.cfg.get("pump_phase", 0),
    )
    return SimpleNamespace(**{**vars(bank), "cfg": cfg, "sky": replace(bank.sky, cfg=cfg)})


def motion_bank(scene, bank, ids, members, notify, *, export=True):
    """Construct a single time-indexed field for the entire physical trajectory.

    Base and moved footprints are added at identical weather phases. All grids
    are evaluated *before* time compression. Only display maps are cropped.
    """
    s = bank.s
    plan = bank.plan
    rec = s.model.rec
    cmds = scene.data["branches"]["aps"]["commands"]
    duration = cmds[0]["effective"] - cmds[0]["start"]
    h = ids.index(cmds[0]["action"])
    target = bank.actions[h].pose
    xyz = s.model.field.xyz[members]
    n0 = normals(xyz, plan.pose[members], s.vector, rec.radius)
    n1 = normals(xyz, target[members], s.vector, rec.radius)
    theta = np.rad2deg(np.arctan2(np.linalg.norm(np.cross(n0, n1), axis=1), np.sum(n0 * n1, axis=1)))
    times = np.unique(
        np.concatenate(
            [
                bank.sky.knots,
                [0.0, bank.cfg["tail"]],
                *[np.arange(c["start"], c["effective"] + FINE / 2, FINE) for c in cmds],
            ]
        )
    )
    times = times[times <= bank.cfg["tail"]]
    grids = (*s.grids, bank.witness)
    panel = np.concatenate([g.panel for g in grids])
    shape = np.concatenate(
        [bank.sc.shape(g.panel, (g.cell_z - rec.bottom) / rec.height) for g in s.grids]
        + [bank.sc.shape(bank.witness.panel, bank.witness.u)]
    )
    size = len(s.grids[0].panel)
    estimate = len(times) * len(panel) * 8 / 2**30
    ensure_capacity(OUT, 3.0 + estimate * 1.8)
    old = beams(s, plan.pose, on=plan.on)
    on = np.flatnonzero(plan.on)
    basis = np.concatenate([*plan.q, incident(old, bank.witness, plan.on)])
    notify(f"全场光斑 · {len(members)} 面改瞄 / {len(times)} 个轨迹与天气时刻")
    base = np.stack([basis - project(old, on, 1 - light, grids) for light in bank.sky.trans])
    joint = old.visibility is not None
    if not joint:
        fixed = np.stack(
            [q - project(old, members, light, grids) for q, light in zip(base, bank.sky.trans, strict=True)]
        )
    endpoint_beam = beams(s, target, on=plan.on) if joint else None
    q = np.empty((len(times), len(panel)))
    actions = list(bank.actions)
    photos = {i: (0, bank.display[i]) for i in range(len(actions))}
    actions_at = {0.0: 0, 1.0: h}
    display = []
    records = []
    dt = DISPLAY
    max_angle = 0.0
    delta_end = 0.0
    delta_normal = 0.0
    matched = 0
    for i, t in enumerate(times):
        leg, u = direction(t, cmds)
        n = mirror_path(n0, n1, u)
        a = intercept(xyz, n, s.vector, rec.radius)
        require(
            (a[:, 1] >= rec.bottom).all() and (a[:, 1] <= rec.bottom + rec.height).all(),
            "参考运动有中心光线超出受热高度，无法用本模型评估",
        )
        delta_normal = max(delta_normal, float(np.abs(n - normals(xyz, a, s.vector, rec.radius)).max()))
        if u in (0.0, 1.0):
            endpoint = target if u else plan.pose
            delta_end = max(delta_end, float(np.abs(a - endpoint[members]).max()))
            a = endpoint[members]
        k, f = bank.sky.interval(t)
        k = int(k)
        light = bank.sky.at(t)
        if joint:
            # The fixed-background shortcut only holds for legacy unoccluded optics.
            pose = plan.pose.copy()
            pose[members] = a
            v = old if u == 0 else endpoint_beam if u == 1 else beams(s, pose, on=plan.on)
            remove, add = delta_indices(old, v, plan.on, plan.on, plan.pose, pose)
            q[i] = ((1 - f) * base[k] + f * base[k + 1]
                    - project(old, remove, light, grids) + project(v, add, light, grids))
            if bank.sc.table:
                q[i, -len(bank.witness.panel):] = incident(v, bank.witness, light * plan.on)
        else:
            v = beams_at(s.model.case, xyz, a[:, 0], a[:, 1], s.vector, s.dni)
            q[i] = ((1 - f) * fixed[k] + f * fixed[k + 1]
                    + np.concatenate([incident(v, g, light[members]) for g in grids]))
        if u in (0.0, 1.0):
            expected = (1 - f) * bank.display[actions_at[u], k] + f * bank.display[actions_at[u], k + 1]
            require(np.max(np.abs(q[i, :size] - expected)) < 1e-7, "端点热图与主事件不一致")
            matched += 1
        if any(c["start"] <= t <= c["effective"] for c in cmds):
            for j, m in enumerate(members):
                records.append(
                    dict(
                        kks=s.kks[m],
                        index=int(m),
                        leg=leg + 1,
                        second=t,
                        progress=float(quintic(u)),
                        nx=n[j, 0],
                        ny=n[j, 1],
                        nz=n[j, 2],
                        az_deg=a[j, 0],
                        z_m=a[j, 1],
                        panel=scene.data["panels"][int(a[j, 0] // 22.5)],
                        dni_w_m2=s.dni * light[j],
                        angle_deg=theta[j],
                        angular_speed_deg_s=theta[j] * 30 * u**2 * (1 - u) ** 2 / duration,
                        angular_accel_deg_s2=theta[j] * 60 * u * (1 - u) * (1 - 2 * u) / duration**2,
                    )
                )
            max_angle = max(max_angle, float(np.max(np.abs((a[:, 0] - plan.pose[members, 0] + 180) % 360 - 180))))
        if export and t % dt == 0 and u not in actions_at:
            # Each intermediate pose occurs during both the outward and return movements.
            # Keep all touched weather knots, including the endpoint after each bracket.
            when = [cmds[0]["start"] + duration * u, cmds[1]["start"] + duration * (1 - u)]
            lo, hi = bank.sky.interval(np.array(when))[0]
            photo = np.stack(
                [
                    incident(v, s.grids[0], plan.on * bank.sky.trans[j]) if joint else
                    fixed[j, :size] + incident(v, s.grids[0], bank.sky.trans[j, members])
                    for j in range(lo, hi + 2)
                ]
            )
            pose = plan.pose.copy()
            pose[members] = a
            ai = len(actions)
            actions_at[u] = ai
            actions.append(Control(f"slew{ai}", plan.on, pose, "改瞄运动采样"))
            photos[ai] = (int(lo), photo)
        if t % dt == 0 and export:
            display.append((float(t), actions_at[u]))
    require(delta_end <= 1e-7 and delta_normal <= 1e-10 and matched > 2, "反射端点无法复原")
    np.maximum(0, q, out=q)
    heatload = np.stack([heat(z[:size], s.grids[0]) for z in q])
    notify(f"三网格逐时检查 · {q.size:,} 个网格样本")
    lookup = supports(q, shape, panel, bank.sc.check, bank.sc.work)
    compact = np.ascontiguousarray(q[:, lookup])[None, :, :]
    # All powers are from the same DNI model, computed on the original 192×48 grid.
    motion = SimpleNamespace(
        **{
            **vars(bank),
            "q": compact,
            "panel": panel[lookup],
            "shape": shape[lookup],
            "lookup": lookup,
            "thermal": heatload[None, :, :],
            "counts": bank.counts[:1],
            "actions": actions,
            "times": times,
            "display_at": dict(display),
            "photos": photos,
        }
    )
    stats = dict(
        duration=duration,
        angle_max_deg=float(theta.max()),
        angle_min_deg=float(theta.min()),
        speed_max_deg_s=1.875 * float(theta.max()) / duration,
        accel_max_deg_s2=10 / np.sqrt(3) * float(theta.max()) / duration**2,
        az_travel_max_deg=max_angle,
        z_min=min(r["z_m"] for r in records),
        z_max=max(r["z_m"] for r in records),
        endpoint_error=delta_end,
        normal_error=delta_normal,
        panels=sorted(set(r["panel"] for r in records)),
        display_dt=dt,
        background_display_dt=0.25,
        fine_dt=FINE,
        grid_samples=q.size,
        knots=len(times),
        checks=matched,
    )
    return motion, stats, records


def path_environment(obs, bank):
    i = np.clip(np.searchsorted(bank.times, obs.t, side="right") - 1, 0, len(bank.times) - 2)
    u = (obs.t - bank.times[i]) / (bank.times[i + 1] - bank.times[i])
    require(np.all((u >= 0) & (u <= 1)), "运动时钟超出实况")
    return replace(obs, lo=i, frac=u)


def replay(source, notify, *, export=True):
    members = eligible(source)
    bank, ids = reconstruct(source, notify)
    motion, stats, geometry = motion_bank(source, bank, ids, members, notify, export=export)
    d = source.data
    cfg = bank.cfg
    start = bank.plan.temp if cfg["initial"] == "steady" else np.asarray(cfg["initial_outlets"], float)
    samples = []
    tracks = {}
    detail = []
    for step in STEPS:
        notify(f"保持泵刷新时钟 · {step:g} s 时步 · 4 分支 × 5 档库存")
        ordinary = subset_clock(bank, step)
        obs = environment(ordinary, cfg["tail"])
        moving = subset_clock(motion, step)
        for mode, title in TITLES.items():
            original = d["branches"]["aps" if mode == "fixed" else mode]
            commands = [
                dict(c, action=ids.index(c["action"]), before=ids.index(c["before"]))
                for c in original["commands"]
            ]
            changing = mode == "aps"
            view = moving if changing else ordinary
            env = path_environment(obs, view) if changing else obs
            events = [] if changing else [(c["effective"], c["action"]) for c in commands]
            inventory = []
            for j, sample in enumerate(inventories(view)):
                sim = simulate(sample, env, 0, cfg["tail"], 0, start, events)
                summary = sim.summary
                short, change = tail_check(sample, sim, False)
                result = dict(
                    kg=sample.cfg["inventory"],
                    nominal=j == 0,
                    passed=bool(summary["passed"] and not short),
                    truncated=short,
                    **{k: summary[k] for k in FIELDS},
                )
                samples.append(dict(branch=mode, dt=step, movement=change, **result))
                if step == FINE and j == 0 and mode in ("fixed", "aps"):
                    for index, t in enumerate(sim.t):
                        if not any(c["start"] - 1 <= t <= c["effective"] + 1 for c in commands):
                            continue
                        item = trace_point(sample, sim, index)
                        point = item["tight"] or {}
                        detail.append(
                            dict(
                                branch=mode,
                                second=t,
                                side="before"
                                if index + 1 < len(sim.t) and t == sim.t[index + 1]
                                else "after",
                                z_m=point.get("z_m"),
                                panel=point.get("panel"),
                                az_deg=point.get("az_deg"),
                                grid=point.get("grid"),
                                min_left=item["left"],
                                q_kw_m2=item["spot_q"],
                                limit_kw_m2=item["spot_l"],
                                mw=item["mw"],
                                w8_c=sim.temp[index, 0, -1],
                                e8_c=sim.temp[index, 1, -1],
                            )
                        )
                if step == DISPLAY:
                    inventory.append(dict(result, tail_change_c=change))
                    if not j:
                        main = sim
                        if changing and export:
                            # The thermal evaluator used one precomputed field indexed by time.
                            # Replay requires its actual mirror pose at each displayed step.
                            cmds = commands
                            for i, t in enumerate(main.t):
                                if t in moving.display_at:
                                    main.state[i] = moving.display_at[t]
                                elif cmds[0]["effective"] <= t < cmds[1]["start"]:
                                    main.state[i] = cmds[0]["action"]
                if step == FINE and j == 0 and mode == "fixed":
                    stats["fixed_heat"] = summary["energy"]
                if step == FINE and j == 0 and mode == "aps":
                    stats["motion_heat"] = summary["energy"]
                    stats["tight_s"] = summary["tight_s"]
                    stats["worst"] = summary["worst"]
                    stats["min_left"] = summary["min_left"]
                    stats["first"] = summary["first"]
            if step == DISPLAY:
                summary = dict(main.summary)
                peak = all(r["passed"] for r in inventory)
                nominal = inventory[0]
                metrics = original["summary"]
                summary.update(
                    title=title,
                    mode=mode,
                    commands=len(commands),
                    nominal_passed=nominal["passed"],
                    inventory_passed=peak,
                    truncated=nominal["truncated"],
                    tail_change_c=nominal["tail_change_c"],
                    passed=peak if cfg["guard_inventory"] else nominal["passed"],
                    **{k: metrics[k] for k in ("changed", "total_actions", "added", "removed", "aimed")},
                )
                tracks[mode] = dict(
                    controls=view,
                    summary=summary,
                    commands=commands,
                    sim=main,
                    env=env,
                    inventory=sorted(inventory, key=lambda x: x["kg"]),
                    trials=[],
                )
    usable = all(
        r["passed"]
        for r in samples
        if r["branch"] in ("aps", "conservative") and (r["nominal"] or cfg["guard_inventory"])
    )
    a = tracks["aps"]["summary"]
    a["gain_mwh"] = a["energy"] - tracks["conservative"]["summary"]["energy"] if usable else None
    stats.update(
        source=d["id"],
        source_sha=source.signature,
        indices=members,
        kks=[d["kks"][i] for i in members],
        steps=STEPS,
        issue=[c["request"] for c in tracks["aps"]["commands"]],
        fixed_period=cfg.get("pump_period", cfg["dt"]),
        fixed_phase=cfg.get("pump_phase", 0),
        description=LABEL,
        rotation_records=len(geometry),
    )
    return motion, tracks, stats, samples, geometry, detail


def assemble(identifier, motion, tracks, stats):
    b = motion
    cfg = dict(b.cfg, pump_period=stats["fixed_period"], pump_phase=stats["fixed_phase"])
    obj = base_scene(identifier, b.s, b.sc, cfg, b.sky.knots, b.sky.trans, b.sky.cells, b.shape0, "V4")
    obj.update(
        static=b.plan.meta,
        start=0,
        end=cfg["tail"],
        period=PERIOD,
        horizon=HORIZON,
        case=f"E1 改瞄轨迹 · {len(stats['kks'])} 面",
        remarks=LABEL,
        motion=stats,
    )
    for k, track in tracks.items():
        sim, env = track["sim"], track["env"]
        frames = []
        for i, t in enumerate(sim.t):
            # Keep the full 32 Hz sampling in both slew intervals. Replayed
            # non-moving segments use 4 Hz display, with all duplicates preserved.
            if t % 0.25 and not any(c["start"] <= t <= c["effective"] for c in tracks["aps"]["commands"]):
                continue
            r = trace_point(track["controls"], sim, i)
            r.update(
                side="before" if i + 1 < len(sim.t) and t == sim.t[i + 1] else "after",
                demand=env.demand[sim.i[i]],
                delayed=env.delayed[sim.i[i]],
            )
            frames.append(r)
        obj["branches"][k] = dict(
            id=identifier,
            branch=k,
            frames=frames,
            decisions=[],
            **{z: track[z] for z in ("summary", "inventory", "commands")},
        )
    for i, c in enumerate(b.actions):
        origin, photo = b.photos[i]
        row = dict(control(b.s, c.pose, c.on, c.label, c.reason, np.maximum(0, photo)), q_first=origin)
        if c.label.startswith("slew"):
            indices = stats["indices"]
            base = b.plan.pose.copy()
            base[indices] = c.pose[indices]
            require(
                np.array_equal(base, c.pose) and np.array_equal(c.on, b.plan.on),
                "运动补丁之外存在镜面变化",
            )
            for k, size in (("pose", 2), ("power", 1), ("sigma", 1)):
                row[k] = encoded(decoded(row[k]).reshape(-1, size)[indices])
            row["motion_patch"] = True
        obj["controls"][str(i)] = row
    return obj


def verify_display(scene, tracks, samples):
    # The same NumPy reader is used in Blender. Every displayed thermal value
    # is looked up by time and side. Reintegrate every distinct moving map.
    for name, src in tracks.items():
        trace = src["sim"]
        rows = scene.data["branches"][name]["frames"]
        require(len(rows) > 0, "缺少轨迹数据")
        t = np.array([r["t"] for r in rows])
        idx = np.searchsorted(trace.t, t, side="right") - 1
        ix = [i for i, r in enumerate(rows) if r["side"] == "before"]
        idx[ix] = np.searchsorted(trace.t, t[ix], side="left")
        require(np.array_equal(t, trace.t[idx]), "显示时钟偏离复核")
        for k, v in [
            ("mw", trace.power),
            ("temp", trace.temp),
            ("flow", trace.flow),
            ("left", trace.values[:, 2]),
            ("ratio", trace.values[:, 1]),
        ]:
            require(
                np.allclose(
                    v[idx], np.array([r[k] for r in rows], float), atol=1e-8, rtol=0, equal_nan=True
                ),
                "轨迹显示与积分结果不符 · " + k,
            )
    g = tracks["aps"]["controls"].s.grids[0]
    for r in scene.data["branches"]["aps"]["frames"]:
        if not any(c["start"] <= r["t"] <= c["effective"] for c in tracks["aps"]["commands"]):
            continue
        field = scene.at(r)
        require(abs(heat(field["fd"].ravel(), g).sum() - r["mw"]) <= 1e-7, "改瞄热图积分与时序不一致")
    return save_check(scene, list(STEPS), samples)


def recheck(scene, notify):
    p = scene.data["motion"]
    original = load_scene(folder_for(p["source"]), p["source"], p["source_sha"])
    _, tracks, stats, samples, _, _ = replay(original, notify, export=False)
    require(stats["kks"] == p["kks"], "改瞄镜组已变化")
    return verify_display(scene, tracks, samples)


def create(run, notify=print, *, identifier=None, expected=None):
    tic = time.perf_counter()
    source = load_scene(folder_for(run), run, expected)
    identifier = safe_id(identifier or new_id("V4M"))
    folder = folder_for(identifier)
    folder.mkdir(parents=True, exist_ok=False)
    try:
        motion, tracks, stats, samples, poses, detail = replay(source, notify)
        model = assemble(identifier, motion, tracks, stats)
        tag = dict(
            run_id=identifier,
            primary=run,
            source_sha=source.signature,
            scenario_id=model["scenario"]["id"],
            notice=NOTE,
        )
        write(
            folder / "input.json", dict(**tag, cfg=model["cfg"], motion=stats, scenario=model["scenario"])
        )
        csv_out(folder / "motion.csv", [dict(**tag, **r) for r in poses])
        csv_out(folder / "sweep.csv", [dict(**tag, **r) for r in detail])
        tables(folder, model, motion, tracks)
        (folder / "decisions.csv").write_text(
            "run_id,scenario_id,branch,issue_s,status,why\n", encoding="utf-8-sig"
        )
        return publish(
            folder, model, tic, before_publish=lambda scene: verify_display(scene, tracks, samples)
        )
    except Exception as exc:
        if not (folder / "manifest.json").exists():
            write(
                folder / "failure.json",
                dict(id=identifier, source=run, reason=str(exc), error=type(exc).__name__, notice=NOTE),
            )
        raise
