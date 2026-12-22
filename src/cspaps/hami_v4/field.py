"""Linear mirror optics at weather knots. Operator choices share the same frozen response library."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
from numba import njit

from ..hami_v3.capacity import footprints
from ..hami_v3.common import heat, incident, key, location, means, subset
from .plans import beams
from .resources import ensure_capacity, workers
from .sky import make_sky
from .spec import OUT


@njit(cache=True, nogil=True)
def supports(q, shape, panels, check, work=0.938):
    """Dominance over the full interpolation × derating rectangle of each panel.

    An excluded cell is dominated by one cell at every corner, hence at all
    intermediate times. Entirely dark fields only require the lowest
    applicable AFD and deterministic witnesses for the FD / ratio ties.
    """
    nk, ng = q.shape
    keep = np.zeros(ng, np.bool_)
    if not np.any(q):
        first = np.full(16, -1)
        positive = np.full(16, -1)
        lowest = np.full(16, -1)
        for k in range(ng):
            p = panels[k]
            if first[p] < 0:
                first[p] = k
            if shape[k] > 0 and positive[p] < 0:
                positive[p] = k
            if lowest[p] < 0 or shape[k] < shape[lowest[p]]:
                lowest[p] = k
        for p in range(16):
            if first[p] >= 0:
                keep[first[p]] = True
                keep[lowest[p]] = True
            if positive[p] >= 0:
                keep[positive[p]] = True
        return np.flatnonzero(keep)
    for j in range(nk - 1):
        for mode in range(5):
            maxima = np.full((4, 16), -np.inf)
            ix = np.full((4, 16), -1)
            n = 2 if mode < 2 else 4
            a = check if mode == 2 else work if mode == 4 else 1.0
            for k in range(ng):
                p = panels[k]
                if mode == 1 and shape[k] <= 0:
                    continue
                for c in range(n):
                    value = q[j + c % 2, k]
                    if mode == 1:
                        value /= shape[k]
                    if c >= 2:
                        value -= a * shape[k]
                    if value > maxima[c, p]:
                        maxima[c, p] = value
                        ix[c, p] = k
            for k in range(ng):
                if keep[k] or (mode == 1 and shape[k] <= 0):
                    continue
                p = panels[k]
                dominated = False
                for c in range(n):
                    m = ix[c, p]
                    if m < 0:
                        continue
                    if m == k:
                        keep[k] = True
                        break
                    if mode == 1:
                        dominated = (
                            q[j, m] / shape[m] > q[j, k] / shape[k]
                            and q[j + 1, m] / shape[m] > q[j + 1, k] / shape[k]
                        )
                    else:
                        shift = max(0.0, a * (shape[m] - shape[k])) if mode >= 2 else 0.0
                        dominated = (
                            q[j, m] - q[j, k] > shift + 1.0e-10
                            and q[j + 1, m] - q[j + 1, k] > shift + 1.0e-10
                        )
                    if dominated:
                        break
                if not dominated:
                    keep[k] = True
    return np.flatnonzero(keep)


@dataclass
class Control:
    label: str
    on: np.ndarray
    pose: np.ndarray
    reason: str

    @property
    def plan(self):
        return key(self.pose, self.on)


def candidates(plan, cfg):
    s = plan.s
    e1 = (s.sector == 0) & s.available
    group = (
        e1
        if cfg["dispatch"] == "E1"
        else np.isin(s.sector, [0, 1, 15])
        if cfg["dispatch"] == "near"
        else s.available.copy()
    )
    initial = plan.on
    pose = plan.pose
    data = [Control("base", initial.copy(), pose.copy(), "沿用晴空镜单")]
    spare = np.flatnonzero(e1 & ~initial)
    if cfg["boost"] and len(spare):
        on = initial.copy()
        on[spare] = True
        data.append(Control("boost", on, pose.copy(), "预排云下补投 E1"))
    g = s.grids[2]
    base = beams(s, pose, on=initial)
    own = np.flatnonzero(g.panel == 0)
    L = plan.sc.grid(g, s.model.rec, means(plan.temp), plan.flows)
    k = own[np.argmin(plan.sc.check * L[own] - plan.q[2][own])]
    contribution = footprints(base, g.points[[k]], g.normals[[k]])[:, 0]
    # Spread the remainder in KKS-stable priority order among all permitted
    # sectors. First remove the influential mirrors contributing to that spot.
    members = np.flatnonzero(group & initial)
    if not len(members):
        return data, 0
    ranking = np.argsort((s.model.field.ids[members].astype(np.uint64) * 2654435761) % (2**32))
    head = members[np.argsort(-contribution[members], kind="stable")[: min(40, len(members))]]
    order = np.r_[head, members[ranking][~np.isin(members[ranking], head)]]
    conservative = max(1, int(round(len(order) * cfg["reserve"])))
    if cfg["reserve"] == 0:
        conservative = 0
    levels = [0, 5, 15, 32, 64, 125, 250, 425, 650, 900, len(order)]
    if cfg["dispatch"] != "E1":
        levels += [round(len(order) * f) for f in (0.1, 0.2, 0.4)]
    # Keep the comparison policy independent of the APS search space. Adding
    # a reference ratio must not introduce a new optimizer action or change
    # the summation order for subsequent cuts.
    levels = sorted(set(i for i in levels if 0 < i <= len(order)))
    lookup = {0: 0}
    for size in levels:
        if not size:
            continue
        on = initial.copy()
        on[order[:size]] = False
        lookup[size] = len(data)
        data.append(Control("cut" + str(size), on, pose.copy(), "按热点贡献及固定次序选择性撤镜"))
    if cfg["mode"] == "dual":
        eligible = np.flatnonzero(e1 & initial)
        # The two fixed candidate heights are the base target and the opposite
        # end used by the static refinement. No new aim-point search is run.
        if len(eligible):
            heights, counts = np.unique(pose[eligible, 1], return_counts=True)
            main = heights[counts.argmax()]
            alternate = heights[heights != main][0] if len(heights) > 1 else (206.0 if main <= 200 else 194.0)
            chosen = eligible[pose[eligible, 1] == main]
            chosen = chosen[np.argsort(-contribution[chosen], kind="stable")]
            for size, drop in ((12, 0), (44, 0), (30, 15), (60, 125)):
                if len(chosen) < size or drop >= len(order):
                    continue
                on = initial.copy()
                on[order[:drop]] = False
                selected = chosen[on[chosen]][:size]
                if not len(selected):
                    continue
                alt = pose.copy()
                alt[selected, 1] = alternate
                data.append(
                    Control(
                        ("joint" if drop else "aim") + str(size),
                        on,
                        alt,
                        "两点间改瞄并选择性撤镜" if drop else "两点间改瞄",
                    )
                )
    if conservative not in lookup:
        on = initial.copy()
        on[order[:conservative]] = False
        lookup[conservative] = len(data)
        data.append(Control("reserve" + str(conservative), on, pose.copy(), "仅供模拟保守方案使用"))
    for c in data:
        if (
            np.any(c.on & ~s.available)
            or np.any(c.on[~group] != initial[~group])
            or np.any((pose != c.pose)[~e1])
        ):
            raise ValueError("调节动作超出权限")
    return data, lookup[conservative]


def project(b, idx, scale, grids):
    """Only nonzero optical contributions require evaluation."""
    idx = np.asarray(idx)
    take = idx[scale[idx] != 0]
    if not len(take):
        return np.zeros(sum(len(g.panel) for g in grids))
    part = subset(b, take)
    part.power *= scale[take]
    return np.concatenate([incident(part, g) for g in grids])


def delta_indices(before, after, old_on, new_on, old_pose, new_pose):
    """Include unmoved peers whose power changes when a blocker moves."""
    changed = np.any(old_pose != new_pose, axis=1) | (before.power != after.power)
    return np.flatnonzero(old_on & (~new_on | changed)), np.flatnonzero(new_on & (~old_on | changed))


def audit_points(plan, actions):
    """Shared, zero-area spatial support across all weather knots and actions."""
    from ..hami_v3.witness import points
    from ..receiver import surface_point

    rec = plan.s.model.rec
    targets = np.unique(np.concatenate([a.pose[a.on] for a in actions]), axis=0)
    return points(rec, plan.sc, aims=surface_point(rec, *targets.T),
                  grids=plan.s.grids, fields=plan.q)


def prepare(plan, cfg, notify=lambda msg: None, *, fixed=None):
    s = plan.s
    sc = plan.sc
    sky = make_sky(s, cfg)
    actions, conservative = candidates(plan, cfg) if fixed is None else (fixed, 0)
    size = len(s.grids[0].panel)
    rec = s.model.rec
    shapes = [sc.shape(g.panel, (g.cell_z - rec.bottom) / rec.height) for g in s.grids]
    audit = audit_points(plan, actions)
    grids = (*s.grids, audit)
    shape = np.concatenate([*shapes, sc.shape(audit.panel, audit.u)])
    panel = np.concatenate([g.panel for g in grids])
    be = beams(s, plan.pose, on=plan.on)
    full = np.concatenate([*plan.q, incident(be, audit, plan.on)])
    online = np.flatnonzero(plan.on)
    nk = len(sky.knots)
    estimate = (nk * len(full) * 8 * (5 + len(actions)) + len(s.kks) * nk * 8) / 2**30
    ensure_capacity(OUT, estimate + 2.0)
    notify("逐镜计算云影与三级网格")

    def shadow(light):
        return full - project(be, online, 1 - light, grids)

    with ThreadPoolExecutor(workers()) as pool:
        q = np.maximum(0, np.array(list(pool.map(shadow, sky.trans))))
        previous = plan.on
        last = q
        near = []
        controls = []
        for a, c in enumerate(actions):
            # Nearby cuts are nested. Only the newly withdrawn mirrors require a new pass.
            if a == 0:
                field = q
            elif getattr(s.model, "review", None) and c.on.any():
                # Pose changes also change blockers. Recompute the joint
                # scene, then project all affected mirrors (including peers).
                end = beams(s, c.pose, on=c.on)
                remove, add = delta_indices(be, end, plan.on, c.on, plan.pose, c.pose)
                def difference(light):
                    return project(end, add, light, grids)-project(be, remove, light, grids)
                field = np.maximum(0, q+np.array(list(pool.map(difference,sky.trans))))
                if sc.table:
                    # A sub-ulp subtraction residue must never decide zero
                    # capacity. Re-form those positions from positive beams.
                    off = sum(len(g.panel) for g in s.grids)
                    for n, light in enumerate(sky.trans):
                        field[n,off:] = incident(end,audit,light*c.on)
            elif not c.on.any():
                # Subtracting the entire field leaves rounding noise in empty
                # cells. An empty mask has exactly zero incident power.
                field = np.zeros_like(q)
                if c.label.startswith("cut"):
                    previous, last = c.on, field
            else:
                is_cut = c.label.startswith("cut")
                start = previous if is_cut else plan.on
                prior = last if is_cut else q
                changed = (c.pose != plan.pose).any(axis=1)
                remove = np.flatnonzero(start & (~c.on | changed))
                add = np.flatnonzero(c.on & (~start | changed))
                end = beams(s, c.pose) if changed.any() else be
                subtraction = project(be, remove, np.ones(s.n), grids)
                addition = project(end, add, np.ones(s.n), grids)

                def delta(light):
                    return (
                        addition
                        - subtraction
                        + project(be, remove, 1 - light, grids)
                        - project(end, add, 1 - light, grids)
                    )

                field = np.maximum(0, prior + np.array(list(pool.map(delta, sky.trans))))
                if is_cut:
                    previous, last = c.on, field
            heat_knots = np.array([heat(v[:size], s.grids[0]) for v in field])
            payload = (field[:, :size].copy(), heat_knots)
            controls.append(payload)
            # Keep raw cumulative arrays transient. Repeated clear knots share
            # identical rays but are distinct points on the forecast clock.
            near.append((pool.submit(supports, field, shape, panel, sc.check, sc.work), field))
            if a % 4 == 0:
                notify(f"复核调度候选 {a + 1} / {len(actions)}")
        valid = np.unique(np.concatenate([f.result() for f, field in near]))
        compact = np.stack([field[:, valid] for f, field in near])
    bank = SimpleNamespace(
        plan=plan,
        s=s,
        sc=sc,
        cfg=cfg,
        sky=sky,
        actions=actions,
        cons=conservative,
        panel=panel[valid],
        shape=shape[valid],
        lookup=valid,
        witness=audit,
        shape0=shapes[0],
        q=compact,
        display=np.stack([a[0] for a in controls]),
        thermal=np.stack([a[1] for a in controls]),
        counts=np.array([c.on.sum() for c in actions]),
        labels=[c.label for c in actions],
    )
    return bank


def locate(bank, index):
    i = int(bank.lookup[index])
    for j, g in enumerate(bank.s.grids):
        if i < len(g.panel):
            return dict(grid="×".join(map(str, g.shape[::-1])), mesh=j, **location(g, i))
        i -= len(g.panel)
    if hasattr(bank, "witness") and i < len(bank.witness.panel):
        return dict(grid="独立检查点", mesh=len(bank.s.grids), **location(bank.witness, i))
    raise IndexError(index)
