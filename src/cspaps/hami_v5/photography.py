"""Projection and framing in ENU. This module never alters a survey position."""

from __future__ import annotations

import math
from collections import defaultdict

import numpy as np

from .assets import RADIUS, ground, normalized

ASPECT = 16 / 9
VERSION = "hami-camera/2"


def axis(az, radius, elevation):
    a = math.radians(az)
    return np.array([radius * math.sin(a), radius * math.cos(a), elevation])


def basis(eye, target):
    forward = normalized(np.asarray(target) - eye)
    right = np.cross(forward, [0.0, 0.0, 1.0])
    if np.linalg.norm(right) < 1e-8:
        right = np.array([1.0, 0.0, 0.0])
    right = normalized(right)
    return right, np.cross(right, forward), forward


def project(row, locations, aspect=ASPECT):
    """Normalized coordinates (top-left origin), signed depth and pixels per metre / height."""
    eye = np.asarray(row["eye"])
    x, y, f = basis(eye, row["target"])
    delta = np.asarray(locations) - eye
    z = delta @ f
    scale = 0.5 / math.tan(math.radians(row["fov"]) * 0.5) / np.maximum(z, 0.001)
    return 0.5 + delta @ x * scale / aspect, 0.5 - delta @ y * scale, z, scale


def extent(xyz, sun, top):
    # Include the tower extrema. A low sun can cast its shadow beyond the field;
    # frame it as long as it remains inside the signed terrain grid.
    points = [[0, 0, 0], [0, 0, top]]
    sun = np.asarray(sun)
    if sun[2] > 0.02:
        toe = -sun[:2] * top / sun[2]
        if abs(toe).max() < 1590:
            points.append([*toe, 0])
    return np.vstack([xyz, points])


def aerial(points, u, aspect=ASPECT, inset=0.074):
    """Fit the entire survey into a perspective frustum, with non-central tower.

    Each projected axis supplies intervals for the camera centre at depth D.
    Solve both interval intersections analytically. Then center the remaining
    freedom. Five metres of physical padding cover the perimeter mirrors.
    """
    fov = 43.0
    pitch = math.radians(51 + 5 * u)
    backward = axis(25 + 12 * u, math.cos(pitch), math.sin(pitch))
    right, up, _ = basis(backward, np.zeros(3))
    toward = points @ backward
    target = np.zeros(3)
    factor = math.tan(math.radians(fov / 2)) * (1 - 2 * inset)
    radius = 0.0
    for normal, k in ((right, factor * aspect), (up, factor)):
        a = points @ normal
        hi = float((a + k * toward).max())
        lo = float((a - k * toward).min())
        radius = max(radius, (hi - lo + 2 * (RADIUS + 0.9)) / (2 * k) + RADIUS + 0.9)
        target += (hi + lo) / 2 * normal
    center = 0.5 * (toward.max() + toward.min())
    return target + backward * radius, target + backward * center, fov


def tower_frame(eye, top, padding=0.15):
    """Both the crown and plinth get headroom in low and orbital shots."""
    r = np.linalg.norm(eye[:2])
    high = math.atan2(top - eye[2], r - 12.0)
    low = math.atan2(-eye[2], r - 19.0)
    mid = (high + low) * 0.5
    target = [0.0, 0.0, eye[2] + r * math.tan(mid)]
    return eye, target, max(34.0, math.degrees(high - low) / (1 - 2 * padding))


def target_location(rec, panel_map, grid, cell):
    nz, na = grid
    az = (cell % na + 0.5) * 360 / na
    z = rec["bottom"] + (cell // na + 0.5) * rec["height"] / nz
    return dict(panel=panel_map[int(az / 22.5)], cell=cell, grid=f"{na}×{nz}", az_deg=az, z_m=z)


def anchor(scene, frame, selected_cell=None):
    data = scene.data
    if selected_cell is None and frame["record"].get("tight"):
        return frame["record"]["tight"]
    if selected_cell is None:
        margin = frame["margin"].ravel()
        if not np.isfinite(margin).any():
            return None
        selected_cell = int(np.nanargmin(margin))
    return target_location(data["receiver"], data["panels"], data["grid"], selected_cell)


def camera(camera, u, scene, frame, focus, region, aim=None, aspect=ASPECT):
    """Vertical field of view, in degrees. Ease the lens, never the source clock."""
    a = u * u * (3 - 2 * u)
    rec = scene.data["receiver"]
    mid = rec["bottom"] + 0.5 * rec["height"]
    top = mid + 0.5 * rec["height"] + 17.5
    sun = scene.sun_for(frame["record"]["action"]) if hasattr(scene, "sun_for") else scene.sun
    if camera == "1":
        return aerial(extent(scene.xyz, sun, top), a, aspect)
    if camera == "2":
        pos = axis(17 - 4 * a, 424 - 149 * a, 0.0)
        pos[2] = ground(region, pos) + 12.6 + 1.6 * a
        return tower_frame(pos, top, 0.147)
    if camera == "3":
        return tower_frame(axis(42 - 67 * a, 456 - 110 * a, 120 + 56 * a), top, 0.113)
    if camera == "4":
        start = scene.xyz[focus]
        target = frame["aims"][focus] if frame["mask"][focus] else np.array([0.0, 0.0, mid])
        radial = normalized(np.r_[start[:2], 0.0])
        aside = np.cross(radial, [0.0, 0.0, 1.0])
        # Do not place the eye inside the selected mirror, a tower platform,
        # or on the beam. A lateral offset makes the incident direction visible.
        origin = start + radial * 14 + aside * 6 + [0, 0, 7.8]
        end = target + radial * 26 + aside * 7 + [0, 0, 1.2]
        return origin * (1 - a) + end * a, target, 52.0 - 15 * a
    if camera == "5":
        return axis(48 - 53 * a, 44 - 4 * a, mid + 4.0 + 6.0 * a), [0.0, 0.0, mid + 0.4], 45.0
    if camera == "6":
        # Aim at the DNI deficit centroid. This also covers virtual recordings
        # and empty/split cloud footprints without following an invented volume.
        weight = np.maximum(0.0, 1.0 - np.asarray(frame["tau"]))
        xy = (
            np.average(scene.xyz[:, :2], axis=0, weights=weight)
            if weight.sum() > 0.001
            else np.mean(scene.xyz[:, :2], axis=0)
        )
        centre = np.array([*xy, ground(region, xy)])
        return centre + axis(98 + 34 * a, 845 - 200 * a, 670 - 107 * a), centre, 56.0
    if camera == "7":
        pt = scene.xyz[focus]
        # Travel past the real chosen row. The eye stays in the space between
        # its pivot and neighbouring pivots, never a hard-coded block of IDs.
        n = (aim or {}).get("referenceNormal", frame["normals"][focus])
        origin = axis(154 - 69 * a, 15.2 - 3.4 * a, 7.3 - 1.6 * a) + pt
        if aim is not None and aim.get("face"):
            return mechanical_view(scene.xyz, focus, n, aim["face"], region)
        origin[2] = max(origin[2], float(ground(region, origin)) + 10.5)
        return origin, pt + [0, 0, -0.55], 44.0
    if camera == "8":
        p = (aim or {}).get("cell")
        if p is None:
            return axis(10, 32, mid), [0.0, 0.0, mid], 43.0
        az = p["az_deg"]
        center = axis(az, rec["radius"], p["z_m"])
        return center + axis(az - 8 + 16 * a, 24.0 - 7 * a, 3.0 - 4 * a), center, 40.0
    return None


def mechanical_view(xyz, i, normal, face, terrain):
    """Choose an unobstructed line of sight to the requested face.

    The initial desired pose can intersect a neighbouring row. Test a fan
    of physical camera positions, then shorten the radius if still necessary.
    """
    p = xyz[i]
    n = np.asarray(normal)
    u = normalized(np.cross(n, [0.0, 0.0, 1.0])) if np.linalg.norm(n[:2]) > 1e-6 else np.array([1.0, 0.0, 0.0])
    d = {
        "front": 12 * n + 3.8 * u,
        "back": -8.6 * n + 11.7 * u,
        "side": 13 * u + 3.5 * n,
        "bottom": 11 * u - 4 * np.cross(n, u),
    }[face]
    center = p + [0, 0, -0.55]
    peers = xyz[np.linalg.norm(xyz - p, axis=1) < 25] - p
    peers = peers[np.linalg.norm(peers, axis=1) > 0.0001]
    peers = np.vstack([peers, peers - [0, 0, 3.8]])
    for mag in (1.0, 0.88, 0.75, 0.6, 0.48, 0.385, 0.354):
        for turn in (0, 10, -10, 20, -20, 30, -30, 43, -43):
            t = math.radians(turn)
            a, b = math.cos(t), math.sin(t)
            q = np.array([a * d[0] - b * d[1], b * d[0] + a * d[1], d[2]]) * mag
            if face == "bottom":
                q[2] = -2.9
            q[2] = max(q[2], float(ground(terrain, p + q)) - p[2] + 1.2)
            dist = np.linalg.norm(q)
            if dist < 4.8:
                continue
            ratio = np.clip(peers @ q / (dist * dist), 0, 1)
            if np.linalg.norm(peers - ratio[:, None] * q, axis=1).min(initial=100.0) < 4.79:
                continue
            return p + q, center, min(105.0, max(46.0, math.degrees(2 * math.asin(4.79 / max(dist, 5.0))) + 8))
    raise ValueError(f"转心索引 {i} 的 {face} 机位被邻镜遮挡，请改选观察面或保存手动机位")


def visible_detail(scene, rows, width, maximum=80):
    """Preload the union over a shot. Transitions cannot pop between levels."""
    n = len(scene.xyz)
    size = np.zeros(n)
    focus = {r["focus"] for r in rows}
    for r in rows:
        x, y, z, scale = project(r, scene.xyz)
        radius = scale * RADIUS
        seen = (
            (z > 0.2)
            & (x >= -radius / ASPECT)
            & (x <= 1 + radius / ASPECT)
            & (y >= -1.6 * radius)
            & (y <= 1 + 1.6 * radius)
        )
        size[seen] = np.maximum(size[seen], radius[seen] * width / ASPECT)
    choices = np.argsort(-size, kind="stable")
    # Keep a bounded, fixed set for each job. Selected rows are always full.
    levels = np.zeros(n, np.uint8)
    levels[choices[size[choices] >= 15.0][:900]] = 1
    levels[choices[size[choices] >= 52.0][:maximum]] = 2
    levels[list(focus)] = 2
    return levels


def review_path(scene, rows, region):
    """Sample every frame, including both sides of each cut; no timing changes."""
    shots = defaultdict(list)
    for r in rows:
        eye = np.asarray(r["eye"])
        if not np.isfinite([*eye, *r["target"], r["fov"]]).all():
            raise ValueError("相机参数非有限值")
        altitude = float(eye[2] - ground(region, eye))
        radial = np.linalg.norm(eye[:2])
        distance = float(np.sqrt(((scene.xyz - eye) ** 2).sum(axis=1).min()))
        tower = radial < (14.0 if eye[2] < 170 else 10.6) and 0 <= eye[2] < 225.5
        row = dict(
            frame=r["frame"],
            altitude=altitude,
            nearestPivot=distance,
            intersection=bool(tower or altitude < 0.35 or distance < RADIUS + 0.14),
        )
        if r["camera"] in ("1", "2", "3"):
            points = scene.xyz if r["camera"] == "1" else np.zeros((0, 3))
            top = scene.data["receiver"]["bottom"] + scene.data["receiver"]["height"] + 17.5
            x, y, z, q = project(r, np.vstack([points, [0, 0, 0], [0, 0, top]]))
            rad = np.full(len(x), RADIUS + 0.1)
            rad[-2:] = [19.0, 9.0]
            row["inset"] = float(
                min((np.minimum(x, 1.0 - x) - rad * q / ASPECT).min(), (np.minimum(y, 1.0 - y) - rad * q).min())
            )
            row["depth"] = float(z.min())
        shots[r["camera"]].append(row)
    result = {}
    for name, g in shots.items():
        result[name] = dict(
            count=len(g),
            minHeight=min(v["altitude"] for v in g),
            nearestPivot=min(v["nearestPivot"] for v in g),
            collisions=[v["frame"] for v in g if v["intersection"]],
            inset=min((v["inset"] for v in g if "inset" in v), default=None),
            minDepth=min((v["depth"] for v in g if "depth" in v), default=None),
        )
    return result


def samples(rows):
    if not rows:
        raise ValueError("没有可供抽样的影片帧")
    by_shot = defaultdict(list)
    chosen = defaultdict(set)
    chosen[0].add("起点")
    chosen[len(rows) - 1].add("终点")
    for j, r in enumerate(rows):
        by_shot[r["shot"]].append(j)
    for seq in by_shot.values():
        first = seq[0]
        chosen[seq[(len(seq) - 1) // 2]].add("镜段")
        if rows[first]["camera"] in ("2", "5", "6", "7", "8"):
            chosen[first].add("近景或云影起始")
            chosen[seq[-1]].add("近景或云影结束")
    # Identify effective changes by identity AND activation count. A recording
    # can use distinct controls every second even with an unchanged plan.
    for i in range(1, len(rows)):
        a, b = rows[i - 1 : i + 1]
        if a["plan"] != b["plan"] or a["online"] != b["online"]:
            chosen[i - 1].add("动作前")
            chosen[i].add("动作后")
    for k in ("fd", "mw"):
        ix = [i for i, r in enumerate(rows) if r.get(k) is not None and np.isfinite(r[k])]
        if ix:
            chosen[max(ix, key=lambda i: rows[i][k])].add("峰值")
            chosen[min(ix, key=lambda i: rows[i][k])].add("低值")
    return [
        dict(rows[i], frame=j + 1, probeSourceFrame=i + 1, reason="、".join(sorted(chosen[i])))
        for j, i in enumerate(sorted(chosen))
    ]


def response_arrays(scene, action):
    """Expand only a single immutable optical state, including sparse actions."""
    import base64

    if hasattr(scene, "fields"):
        return scene.fields["power"][action], scene.fields["sigma"][action]
    controls = scene.data["controls"]
    control = controls[str(action)]

    def get(key):
        if control.get("shared_pose"):
            return np.frombuffer(base64.b64decode(controls["0"][key]), "<f8")
        buf = np.frombuffer(base64.b64decode(control[key]), "<f8")
        if control.get("motion_patch"):
            full = np.frombuffer(base64.b64decode(controls["0"][key]), "<f8").copy()
            full[scene.data["motion"]["indices"]] = buf
            return full
        return buf

    return get("power"), get("sigma")


def ray_indices(scene, frame, row, policy, power=None):
    """Select real sources. Each reflected ray still targets its own aim point."""
    count = int(policy["count"])
    if not (policy["incident"] or policy["reflected"]):
        return set()
    a = row["action"]
    sun = scene.sun_for(a) if hasattr(scene, "sun_for") else scene.sun
    if sun[2] <= 0:
        return set()
    watts, sigma = response_arrays(scene, a) if power is None else power
    ok = scene.available & frame["mask"] & (frame["dni"] > 0) & (watts > 0)
    # Mirror identities, not positions, determine repeatable sample order.
    pick = set()
    if policy["selected"] and ok[row["focus"]]:
        pick.add(int(row["focus"]))
    target = row.get("anchor")
    if target and policy["contributors"]:
        endpoint = axis(target["az_deg"], scene.data["receiver"]["radius"], target["z_m"])
        normal = axis(target["az_deg"], 1.0, 0.0)
        d = normalized(frame["aims"] - scene.xyz)
        delta = endpoint - frame["aims"]
        r2 = (delta * delta).sum(axis=1) - (delta * d).sum(axis=1) ** 2
        inv = 0.5 / np.maximum(sigma, 1.0e-10) ** 2
        q = np.where(
            ok,
            watts
            * frame["tau"]
            * np.maximum(0, -d @ normal)
            * inv
            * np.exp(-np.maximum(r2, 0.0) * inv)
            / (1000 * math.pi),
            0.0,
        )
        pick.update(int(i) for i in np.argsort(-q, kind="stable")[:12] if q[i] > 0)
    if count:
        ids = np.asarray(scene.data["ids"], np.uint64)
        code = ((ids ^ np.uint64(0x9E3779B9)) * np.uint64(2654435761)) & np.uint64(0xFFFFFFFF)
        if pick:
            ok[list(pick)] = False
        valid = np.flatnonzero(ok)
        pick.update(map(int, valid[np.argsort(code[valid], kind="stable")[:count]]))
    return pick
