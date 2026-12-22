"""Cross-check the fixed-order E1 threshold without subtracting precomputed optical maps.

This is a supplementary continuous-target, piecewise-linear pump experiment in the
same *synthetic* domain. The published runs poll the delayed target on finite
time steps. No claim about real pump dynamics or turn trajectories is made here.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
from check_hami_v4_evidence import CP, ROUTES, need
from scipy.integrate import solve_ivp

from cspaps.hami_v3.common import NAMES, NOTE, csv_out, incident, key, sha
from cspaps.hami_v4.exchange import load_scene
from cspaps.hami_v4.plans import beams, static_snapshot
from cspaps.hami_v4.resources import ensure_capacity, limit
from cspaps.hami_v4.spec import OUT, normalize, read, write


def continuous_pump(knots, demands, delay, up, down, end):
    """Return breakpoints of a rate-limited follower of a delayed linear target."""
    t = np.r_[0, knots + delay, end]
    y = np.r_[demands[0], demands, demands[-1]]
    need(t[1] > 0 and np.all(np.diff(t) > 0), "泵时刻")
    x = [0.0]
    v = [y[0]]
    for a, b, p, q in zip(t, t[1:], y, y[1:]):
        length = b - a
        slope = (q - p) / length
        gap = p - v[-1]
        vel = (up if gap > 0 else -down) if abs(gap) > 1e-10 else np.clip(slope, -down, up)
        hit = gap / (vel - slope) if abs(vel - slope) > 1e-12 else -1.0
        if abs(gap) > 1e-10 and 1e-9 < hit < length - 1e-9:
            x.append(a + hit)
            v.append(p + slope * hit)
            length -= hit
            vel = np.clip(slope, -down, up)
        x.append(b)
        v.append(v[-1] + vel * length)
        if abs(v[-1] - q) < 1e-10:
            v[-1] = q
    return np.array(x), np.array(v)


def direct(scene, snap, mask, pose, start):
    # Before each cut baseline optics suffice. Keep one knot before a non-knot cut.
    first = max(0, int(np.searchsorted(scene.knots, start, side="right")) - 1)
    beam = beams(snap, pose)
    original = beam.power.copy()
    flux = []
    power = []
    bygrid = []
    q0 = None
    for i, t in enumerate(scene.knots):
        if i < first:
            continue
        beam.power[:] = original * mask * scene.unit[i]
        if q0 is not None and np.array_equal(scene.unit[i], scene.unit[i - 1]):
            maps = q0
        else:
            maps = [incident(beam, g) for g in snap.grids]
            q0 = maps
        g = snap.grids[0]
        rec = scene.data["receiver"]
        area = 2 * np.pi * rec["radius"] * rec["height"] / g.panel.size
        # Independent panel energy sums on the display grid.
        heat = np.bincount(g.panel, weights=maps[0], minlength=16) * area * 0.95 / 1000
        power.append(heat)
        flux.append(np.concatenate(maps))
        peaks = {}
        for gr, m in zip(snap.grids, maps):
            peaks[str(gr.shape[1]) + "x" + str(gr.shape[0])] = m.max()
        bygrid.append(
            dict(t=t, mirrors=int(mask.sum()), plan_id=key(pose, mask), mw=heat.sum(), **peaks, notice=NOTE)
        )
    return scene.knots[first:], np.asarray(flux), np.asarray(power), bygrid


def at(model, t, ix):
    ts = model[0]
    i = int(np.clip(np.searchsorted(ts, t, side="right") - 1, 0, len(ts) - 2))
    f = np.clip((t - ts[i]) / (ts[i + 1] - ts[i]), 0.0, 1.0)
    return model[ix][i] * (1 - f) + model[ix][i + 1] * f


def boundary(name, case, scene, snap, ctrl, pumps, paths, masses, counts, spot):
    start, end = case["from_s"], case["to_s"]
    tail = float(scene.data["cfg"]["tail"])
    ts = np.sort(np.unique(np.r_[scene.knots, pumps[0][0], pumps[1][0], start, end, tail, tail - 30]))
    flow = np.array([np.interp(ts, *p) for p in pumps]).T
    panel = np.concatenate([g.panel for g in snap.grids])
    E1 = panel == 0
    v = np.array(masses)
    # All masses solved on the same clock, but independent temperature states.
    initial = np.asarray(scene.data["static"]["steady"])
    out = []
    for n in counts:
        y = np.broadcast_to(initial, (len(v), 2, 8)).copy()
        peak = y[:, :, -1].copy()
        pt = np.zeros_like(peak)
        max_e1 = 0.0
        minleft = np.inf
        raw = np.inf
        energy = 0.0
        movement = np.inf
        for j, (a, b) in enumerate(zip(ts, ts[1:])):
            mask = n if start <= a < end else 0
            m = ctrl[mask]
            qa, qb = at(m, a, 1), at(m, b, 1)
            pa, pb = at(m, a, 2)[paths], at(m, b, 2)[paths]
            # Linear FD and E1 flow-only AFD on every subinterval. Endpoints
            # bound all cells exactly, including pre/post-switch states.
            for t, q, rate in ((a, qa, flow[j, 0]), (b, qb, flow[j + 1, 0])):
                limit = np.full(len(q), 1000.0)
                limit[E1] *= 1 - 0.1 * (1 - rate / 426.8)
                gap = 0.95 * limit - q
                if gap.min() < minleft:
                    minleft = gap.min()
                    worst = t
                    cell = np.argmin(gap)
                if t == 112:
                    fixed = q[spot]
                raw = min(raw, np.min(limit - q))
            duration = b - a
            energy += (pa.sum() + pb.sum()) * duration / 7200
            fa = flow[j, :, None]
            df = (flow[j + 1, :, None] - fa) / duration
            dp = (pb - pa) / duration

            def deriv(t, flat):
                y = flat.reshape(-1, 2, 8)
                delta = -y.copy()
                delta[:, :, 0] += 290
                delta[:, :, 1:] += y[:, :, :-1]
                return (
                    ((fa + df * (t - a)) * delta + (pa + dp * (t - a)) * 1e6 / CP) / v[:, None, None]
                ).ravel()

            # Dense output and bracketed extrema from the actual outlet derivative.
            sln = solve_ivp(
                deriv,
                (a, b),
                y.ravel(),
                method="DOP853",
                rtol=1e-11,
                atol=1e-10,
                dense_output=True,
                max_step=0.75,
            )
            need(sln.success, "独立热积分")
            y = sln.y[:, -1].reshape(-1, 2, 8)
            max_e1 = max(max_e1, sln.y[::16].max())
            if b == tail - 30:
                last = y[:, :, -1].copy()
            derivs = np.stack([deriv(t, z).reshape(-1, 2, 8)[:, :, -1] for t, z in zip(sln.t, sln.y.T)])
            for im, w in enumerate(v):
                for il in (0, 1):
                    flat = 16 * im + 8 * il + 7
                    check = [(b, y[im, il, -1])]
                    d = derivs[:, im, il]
                    for h in np.flatnonzero((d[:-1] > 0) & (d[1:] <= 0)):
                        if sln.y[flat, h] + 1 < peak[im, il]:
                            continue
                        from scipy.optimize import brentq

                        t = brentq(lambda t: deriv(t, sln.sol(t))[flat], sln.t[h], sln.t[h + 1])
                        check.append((t, sln.sol(t)[flat]))
                    when, value = max(check, key=lambda x: x[1])
                    if value > peak[im, il]:
                        peak[im, il], pt[im, il] = value, when
        movement = np.max(np.abs(y[:, :, -1] - last), axis=1)
        need(max_e1 < 565 and flow.min() >= 0.25 * 426.8 - 1e-9 and flow.max() <= 426.8 + 1e-9, "E1状态域")
        for im, w in enumerate(v):
            out.append(
                dict(
                    case=name,
                    run=case["reference"],
                    n=n,
                    kg=w,
                    start=start,
                    end=end,
                    min_left=minleft,
                    tight_s=worst,
                    worst_flat=cell,
                    fixed_fd_112=fixed,
                    raw_left=raw,
                    peak_a=peak[im, 0],
                    peak_b=peak[im, 1],
                    peak_a_s=pt[im, 0],
                    peak_b_s=pt[im, 1],
                    tail_30=movement[im],
                    energy=energy,
                    passed=(peak[im].max() <= 565 and minleft >= 0 and movement[im] <= 0.1),
                    notice=NOTE,
                )
            )
    return out


def main():
    limit()
    root = OUT / "validation/prefix"
    ensure_capacity(root, 3)
    now = time.perf_counter()
    result = read(root / "result.json")
    need(
        sha(root / "samples.csv") == result["samples"]
        and sha(root / "withdrawal-order.csv") == result["order"],
        "前缀摘要",
    )
    data = result["results"]
    scenes = {k: load_scene(OUT / "runs" / v["reference"], v["reference"]) for k, v in data.items()}
    scene = scenes["B"]
    cfg, sc = normalize(scene.data["cfg"])
    need(
        cfg["scenario"] == cfg["background"] == "S3-P0"
        and cfg["scope"] == "E1"
        and cfg["modifier"] == "flow"
        and cfg["b"] == 0.1
        and cfg["early"] == 0,
        "受限域",
    )
    snap = static_snapshot(cfg)
    masks = scene.frame("aps", 0)
    on, pose = masks["mask"], masks["pose"]
    need(
        np.array_equal(scene.unit, scenes["G"].unit) and np.array_equal(snap.kks, scene.data["kks"]),
        "相同输入",
    )
    order = pd.read_csv(root / "withdrawal-order.csv")
    samples = pd.read_csv(root / "samples.csv")
    need(len(set(order.kks)) == len(order) and (order["rank"] == np.arange(1, len(order) + 1)).all(), "KKS")
    paths = np.array([[list(NAMES).index(name) for name in path] for path in ROUTES])
    cell = scene.data["branches"]["hold"]["summary"]["first_location"]
    offset = sum(len(g.panel) for g in snap.grids[: cell["mesh"]]) + cell["cell"]
    ctrl = {0: direct(scene, snap, on, pose, 0)}
    knots, power = ctrl[0][0], ctrl[0][2]
    q = power[:, paths].sum(axis=2)
    need(np.min(q / q[0]) > 0.25 and np.max(q / q[0]) < 1 + 1e-10, "本例泵目标无需额外截断")
    pumps = [
        continuous_pump(
            knots, 426.8 * q[:, j] / q[0, j], cfg["pump_delay"], cfg["up"], cfg["down"], cfg["tail"]
        )
        for j in range(2)
    ]
    rows = []
    tests = []
    for name, case in data.items():
        nums = [case["prefix"] - 1, case["prefix"], case["reference_count"]]
        for n in nums:
            mask = on & ~np.isin(snap.kks, order.kks.values[:n])
            need((on.sum() - mask.sum()) == n and not np.any((mask != on) & (snap.sector != 0)), "在投 E1")
            if n == nums[-1]:
                actual = scenes[name].frame("aps", case["from_s"])["mask"]
                need(np.array_equal(actual, mask), "原执行镜单")
            else:
                ref = samples.loc[(samples.case == name) & (samples.prefix == n)]
                need(ref.plan_id.eq(key(pose, mask)).all() and len(ref) > 0, "边界镜单")
            ctrl[n] = direct(scene, snap, mask, pose, case["from_s"])
            print(name, n, ctrl[n][-1][-1]["mw"], flush=True)
        masses = [2000] if name == "B" else [1500, 1750, 2000, 2250, 2500]
        records = boundary(name, case, scene, snap, ctrl, pumps, paths, masses, nums, offset)
        rows.extend(records)
        for n in nums:
            subset = [r for r in records if r["n"] == n]
            item = max(subset, key=lambda r: max(r["peak_a"], r["peak_b"]))
            tests.append(
                dict(
                    case=name,
                    n=n,
                    min_left=item["min_left"],
                    peak=max(item["peak_a"], item["peak_b"]),
                    kg=item["kg"],
                    hold_112=item["fixed_fd_112"],
                    passed=all(r["passed"] for r in subset),
                    energy=item["energy"],
                )
            )
            print(tests[-1], flush=True)
    grid = [r for v in ctrl.values() for r in v[-1]]
    csv_out(root / "boundary.csv", rows)
    csv_out(root / "boundary-direct.csv", grid)
    pump_rows = [
        dict(branch=path, t=t, flow=f, notice=NOTE) for path, p in zip("AB", pumps) for t, f in zip(*p)
    ]
    csv_out(root / "boundary-pump.csv", pump_rows)
    write(
        root / "boundary.json",
        dict(
            results=tests,
            elapsed=time.perf_counter() - now,
            samples=len(rows),
            direct=len(grid),
            files={p.name: sha(p) for p in root.glob("boundary*.csv")},
            notice=NOTE,
            method="独立逐镜整圈叠加，泵延迟后连续跟随分段线性目标，区间端点逐格检查。分段 DOP853，双路出口导数找峰。与主程序离散目标互为补充。",
        ),
    )


if __name__ == "__main__":
    main()
