"""One authoritative map between event states, video frames and editable Blender keyframes."""

from __future__ import annotations

import math

import numpy as np

from .exchange import decoded


def eye_target(camera):
    a, b = camera["yaw"], camera["pitch"]
    v = np.array([math.sin(a) * math.cos(b), math.cos(a) * math.cos(b), math.sin(b)])
    target = np.array(camera["to"])
    return target + v * camera["radius"], target, camera["fov"]


def interpolate(a, b, u):
    return np.asarray(a) * (1 - u) + np.asarray(b) * u


def point(a, r, z):
    return np.array([r * np.sin(np.deg2rad(a)), r * np.cos(np.deg2rad(a)), z])


class MotionWitness:
    """Reproject every illuminated beam onto one physical cell for both cameras."""

    def __init__(self, scene):
        self.scene = scene
        s = scene.data
        b = s["branches"]["aps"]
        frame = scene.frame("aps", b["summary"]["tight_s"])["record"]
        self.spot = frame["tight"]
        self.group = s["motion"]["indices"]
        self.cache = {}
        self.base = None
        if self.spot:
            p = self.spot
            self.which = s["panels"].index(p["panel"])
            factor = frame["factor"][self.which]
            if factor and frame["spot_l"] is not None:
                self.base = frame["spot_l"] / factor
            self.xyz = point(p["az_deg"], s["receiver"]["radius"], p["z_m"])
            self.normal = point(p["az_deg"], 1.0, 0.0)

    def beam(self, action, key):
        c = self.scene.data["controls"][str(action)]
        v = decoded(c[key])
        if not c.get("motion_patch"):
            return v
        base = decoded(self.scene.data["controls"]["0"][key]).copy()
        base[self.group] = v
        return base

    def read(self, frame, mirror):
        scene = self.scene
        r = frame["record"]
        a = r["action"]
        data = dict(
            center_z=float(frame["pose"][mirror, 1]),
            center_az=float(frame["pose"][mirror, 0]),
            center_xyz=frame["aims"][mirror].tolist(),
            mirror_normal=frame["normals"][mirror].tolist(),
        )
        if not self.spot:
            return data
        if a not in self.cache:
            d = frame["aims"] - scene.xyz
            d /= np.linalg.norm(d, axis=1)[:, None]
            delta = self.xyz - frame["aims"]
            r2 = np.einsum("ij,ij->i", delta, delta) - np.einsum("ij,ij->i", delta, d) ** 2
            cos = np.maximum(0.0, -np.einsum("ij,j->i", d, self.normal))
            inv = 0.5 / self.beam(a, "sigma") ** 2
            self.cache[a] = (
                frame["mask"]
                * self.beam(a, "power")
                * cos
                * np.exp(-np.maximum(0, r2) * inv)
                * inv
                / (1000.0 * np.pi)
            )
        values = self.cache[a] * frame["tau"]
        q = float(values.sum())
        scale = r["factor"][self.which]
        afd = self.base * scale if scale is not None and self.base is not None else None
        p = self.spot
        if r["tight"] == p and r["spot_q"] is not None and abs(q - r["spot_q"]) > 1e-6:
            raise ValueError("影片逐镜叠加与最紧网格入射不符")
        data.update(
            cell_id=p["cell"],
            cell_grid=p["grid"],
            cell_panel=p["panel"],
            cell_az=p["az_deg"],
            cell_z=p["z_m"],
            cell_fd=q,
            cell_group=float(values[self.group].sum()),
            cell_afd=afd,
            cell_margin=None if afd is None else scene.data["check"] * afd - q,
        )
        return data


def shot(camera, u, scene, record, mirror=None, presentation=None):
    """Camera optics use vertical field of view, in degrees."""
    a = (u * u * (3 - 2 * u)) * 0.65 + u * 0.35
    target = np.array([0.0, 0.0, 200.0])
    if presentation == "v5":
        from ..hami_v5.photography import camera as pose

        if hasattr(scene, "at"):
            result = pose(camera, u, scene, scene.at(record), mirror,
                          decoded(scene.data["terrain"], "<f4"))
            if result is not None:
                return result

    if camera == "1":
        return point(145 + 32 * a, 1470 - 500 * a, 1890 - 250 * a) + [0, 240, 0], [0, 275, 0], 53.0
    if camera == "2":
        pos = interpolate([-109, -412, 21.5], [-71, -233, 21.2], a)
        return pos, [0.0, -27.0, 34.0 + 59 * a], 55.0 - 4 * a
    if camera == "3":
        return point(360 * a + 115, 390 - 90 * np.sin(a * np.pi), 165 + 100 * a), [0, 0, 124], 44.0
    if camera == "4":
        start = scene.xyz[mirror] if mirror is not None else np.array([98.0, 620.0, -7.0])
        return interpolate(start + [27, 37, 26], target + [22, 46, 2], a), target, 45.0 - 11 * a
    if camera == "5":
        return point(57 - 76 * a, 43 - 8 * a, 193 + 14 * a), target, 36.0
    if camera == "6":
        coords = scene.data["clouds"]
        k = np.searchsorted(scene.knots, record["phase"], side="right") - 1
        k = max(0, min(len(coords) - 2, k))
        left, right = coords[k], coords[k + 1]
        u = np.clip((record["phase"] - scene.knots[k]) /
                    (scene.knots[k + 1] - scene.knots[k]), 0.0, 1.0)
        if left and right:
            # Weather catalogs can create or remove a cloud between knots.
            # Keep the camera target finite when a footprint has no matching
            # cloud at the neighbouring state.
            xy = interpolate(left[0][:2], right[0][:2], u)
        elif left:
            xy = left[0][:2]
        elif right:
            xy = right[0][:2]
        else:
            xy = [140.0, 670.0]
        aim = np.array([*xy, 205.0 - 115 * a])
        return aim + point(98 + 34 * a, 1150 - 280 * a, 515 - 232 * a), aim, 48.0
    if camera == "7":
        pt = scene.xyz[mirror] if mirror is not None else np.array([85, 239, -0.8])
        return pt + point(163 - 51 * a, 46.0 - 17 * a, 13 + 6 * a), pt + [0, 0, 2.1], 38.0
    if camera == "8":
        return (
            point(-11 + 50 * a, 28.0 + 8 * np.sin(a * np.pi), 201.0 - 4 * a),
            point(11.25, 4, 199.0),
            44.0,
        )
    raise ValueError("未知机位")


def frames(scene, cfg):
    n = int(cfg["fps"] * cfg["duration"])
    data = scene.data
    mode = cfg["branch"]
    focus = scene.xyz - [85, 239, -0.8]
    initial = data["branches"][mode]["frames"][0]["action"]
    eligible = (scene.sector == 0) & scene.controls[initial][0]
    for v in data["branches"][mode]["commands"]:
        if v["action"] not in scene.controls:
            continue
        c, p = scene.controls[v["action"]][:2]
        changed = eligible & ((~c) | (p != scene.controls[initial][1]).any(axis=1))
        if changed.any():
            eligible = changed
            break
    if not eligible.any():
        eligible = scene.controls[initial][0]
    mirror = int(np.argmin(np.where(eligible, np.linalg.norm(focus, axis=1), np.inf)))
    main = []
    extra = []
    style = cfg["style"]
    story = style == "story"
    # Keep the issued and effective instants in the close-up, even if a different
    # inventory or pump setting shifts the command away from the nominal example.
    commands = data["branches"][mode]["commands"]
    keytimes = [0, 5, 10, 22, 32, 35, 39, 43, 47, 50, 54, 60]
    samples = [0, 5, 12, 52, 70, 75, 82, 86, 111, 125, 158, data["end"]]
    if story and commands and "request" in commands[0] and data["end"] > 158:
        first = commands[0]
        request = float(first["request"])
        effect = float(first["effective"])
        risk = data["branches"]["hold"]["summary"].get("first_optical")
        focus_t = float(risk) if risk is not None else effect + 26
        focus_t = max(effect + 3, focus_t)
        recovery = max(focus_t + 8, commands[-1]["effective"])
        start = min(request, 70)
        samples = [
            0,
            min(5, 0.12 * start),
            min(12, 0.25 * start),
            min(52, 0.78 * start),
            start,
            request,
            max(request, effect - 1),
            effect + min(3, (focus_t - effect) * 0.33),
            focus_t,
            min(focus_t + 14, recovery - 2),
            recovery,
            data["end"],
        ]
        samples = np.clip(np.maximum.accumulate(samples), data["start"], data["end"])
    elif data["end"] <= 158:
        samples = np.linspace(data["start"], data["end"], len(keytimes))
    timed = story and bool(data.get("pacing"))
    motion = story and bool(data.get("motion"))
    if motion:
        witness = MotionWitness(scene)
        mirror = data["motion"]["indices"][0]
        first, last = commands
        risk = data["branches"]["aps"]["summary"]["tight_s"]
        # Never cross a sample boundary by interpolation in the comparison hold.
        # Split a continuous return stroke and hold its smallest margin if it occurs there.
        lo, hi = last["start"], last["effective"]
        pin = risk if lo <= risk <= hi else (lo + hi) * 0.5
        keytimes = [0, 5, 10, 16, 22, 25, 28, 32, 34, 35, 36, 41, 44, 46, 48, 50, 54, 60]
        samples = np.maximum.accumulate(
            [
                data["start"],
                first["request"] * 0.10,
                first["request"] * 0.26,
                first["request"] * 0.65,
                first["request"],
                first["start"],
                0.5 * (first["start"] + first["effective"]),
                first["effective"],
                0.5 * (first["effective"] + last["request"]),
                last["request"],
                lo,
                (lo + pin) / 2,
                pin,
                pin,
                hi,
                min(data["end"], hi + 1),
                min(data["end"], hi + 12),
                data["end"],
            ]
        )
    if timed:
        fixed = data["branches"]["fixed"]
        origin = fixed["commands"][0]
        changed = commands[0] if commands else origin
        first = min(origin["request"], changed["request"])
        early = min(origin["effective"], changed["effective"])
        finish = max(v["effective"] for v in fixed["commands"] if v["group"] == 1)
        summary = fixed["summary"]
        peak = summary["peak_a_s"] if summary["peak_a"] >= summary["peak_b"] else summary["peak_b_s"]
        end = max(peak + 3, finish + 4, max((v["effective"] for v in commands), default=0))
        keytimes = [0, 5, 10, 16, 22, 28, 32, 35, 37, 40, 43, 45, 47, 48, 49, 50, 54, 60]
        samples = np.clip(
            np.maximum.accumulate(
                [
                    0,
                    min(6, 0.2 * first),
                    min(12, 0.42 * first),
                    min(31, 0.58 * first),
                    0.78 * first,
                    first - 6,
                    first - 2,
                    first,
                    early - 1,
                    early + 4,
                    origin["effective"] + 5,
                    min(finish, peak - 5),
                    peak - 3,
                    peak,
                    peak + 0.25,
                    peak + 3,
                    end + 5,
                    data["end"],
                ]
            ),
            0,
            data["end"],
        )
    current = cfg.get("presentation") == "v5"
    if current:
        from ..hami_v5 import photography as photo

        surface = decoded(data["terrain"], "<f4")
        selected = cfg.get("focusId")
        if selected is not None:
            mirror = [str(x) for x in data["ids"]].index(str(selected))
        elif not eligible.any():
            # A dark recording has no valid focus. A mechanical view may still
            # select a real, present mirror, but it never becomes a light source.
            mirror = int(np.argmin(np.linalg.norm(scene.xyz, axis=1)))
        regions = {}
        focus_power = {}
        if selected is None:
            start_frame = scene.frame(mode, cfg["start"])
            start_action = start_frame["record"]["action"]
            watts = photo.response_arrays(scene, start_action)[0]
            lit = start_frame["mask"] & scene.available & (start_frame["dni"] > 0) & (watts > 0)
            if lit.any() and not lit[mirror]:
                mirror = int(np.argmin(np.where(lit, np.linalg.norm(focus, axis=1), np.inf)))
    for i in range(n):
        pos = i / max(n - 1, 1)
        if story:
            t = pos * 60
            seconds = float(np.interp(t, keytimes, samples))
            cuts = [0, 5, 10, 16, 22, 28, 35, 43, 50, 54, 60]
            j = int(np.clip(np.searchsorted(cuts, t, side="right") - 1, 0, len(cuts) - 2))
            u = (t - cuts[j]) / (cuts[j + 1] - cuts[j])
            camera = ["2", "4", "1", "6", "5", "8", "7", "5", "7", "1"][j]
            if j == 1 and data["cfg"].get("guard_inventory"):
                camera = "3"
        else:
            seconds = min(data["end"], cfg["start"] + pos * cfg["duration"] * cfg["speed"])
            j = min(len(cfg["cameras"]) - 1, int(pos * len(cfg["cameras"])))
            u = pos * len(cfg["cameras"]) - j
            camera = cfg["cameras"][j]
        main_frame = scene.frame(mode, seconds)
        r = main_frame["record"]
        if style == "path":
            path = cfg["path"]
            j = min(len(path) - 2, int(pos * (len(path) - 1)))
            u = pos * (len(path) - 1) - j
            u = u * u * (3 - 2 * u)
            c1, c2 = path[j], path[j + 1]
            yaw = c2["yaw"] - c1["yaw"]
            cam = {k: interpolate(c1[k], c2[k], u) for k in ("to", "radius", "pitch", "fov")}
            cam["yaw"] = c1["yaw"] + u * np.arctan2(np.sin(yaw), np.cos(yaw))
            if current:
                cam["radius"] = math.exp((1-u)*math.log(c1["radius"])+u*math.log(c2["radius"]))
            position, to, fov = eye_target(cam)
            camera = "P" + str(j + 1)
            if current and j not in regions:
                regions[j] = dict(cell=photo.anchor(scene,main_frame,cfg.get("receiverCell")))
        else:
            if motion and 4 <= j <= 7:
                camera = "7" if j == 4 else "5"
            result = None
            if current:
                if j not in regions:
                    regions[j] = dict(cell=photo.anchor(scene,main_frame,cfg.get("receiverCell")),
                                      face=cfg.get("face"),referenceNormal=main_frame["normals"][mirror])
                result = photo.camera(camera, u, scene, main_frame, mirror, surface, regions[j],
                                      cfg.get("aspect",photo.ASPECT))
            position, to, fov = result if result is not None else shot(camera, u, scene, r, mirror)
            if motion and j == 4:
                p = scene.xyz[mirror]
                position = p + point(197 - u * 60, 26 - 9 * u, 10 - 4 * u)
                to, fov = p + [0, 0, 0.85], 40.0
            if motion and 5 <= j <= 7:
                u = (t - 35) / 15 if j >= 6 else u
                position = point(22 - u * 19 if j >= 6 else 41 - 19 * u, 42.5, 201.0)
                to, fov = point(11.25, 6.9, 200.7), 45.0
            if story and j == 1 and camera == "3":
                position = point(110 + 103 * u, 294 - 97 * u, 127 + 84 * u)
                to = [0, 0, 133 + 43 * u]
                fov = 49 - 18 * u
            if story and j == 2:
                position = point(142 + 27 * u, 910, 1030 - 145 * u) + [0, 144, 0]
                to = [0, 290, 0]
            if story and j == 8:
                position = scene.xyz[mirror] + point(93 - 42 * u, 34 + 70 * u, 10 + 34 * u)
            if story and j == 9:
                position = point(159 + 23 * u, 1050 + 580 * u, 620 + 550 * u) + [0, 100, 0]
                to = [0, 245, 40]
                fov = 47.0

        def row(branch, record, seq):
            result = dict(
                frame=seq,
                video_frame=i + 1,
                video_s=i / cfg["fps"],
                run_id=data["id"],
                sha=scene.signature,
                branch=branch,
                sim_s=record["t"],
                requested_s=seconds,
                camera=camera,
                shot=j,
                eye=list(position),
                target=list(to),
                fov=float(fov),
                action=record["action"],
                plan=data["controls"][str(record["action"])]["plan"],
                phase=record["phase"],
                online=data["controls"][str(record["action"])]["count"],
                mw=record["mw"],
                fd=record["fd"],
                margin=record["left"],
                a=record["temp"][0][-1],
                b=record["temp"][1][-1],
                valid=record["valid"],
                focus=mirror,
            )
            if current:
                act = record["action"]
                if act not in focus_power:
                    focus_power[act] = float(photo.response_arrays(scene, act)[0][mirror])
                hit = bool(scene.available[mirror] and main_frame["mask"][mirror]
                           and main_frame["dni"][mirror] > 0 and focus_power[act] > 0)
                region = regions.get(j) or {}
                result.update(focus_id=str(data["ids"][mirror]), focus_on=bool(main_frame["mask"][mirror]),
                              focus_lit=hit, focus_dni=float(main_frame["dni"][mirror]),
                              focus_xyz=scene.xyz[mirror].tolist(),
                              focus_aim=main_frame["aims"][mirror].tolist() if hit else None,
                              anchor=region.get("cell"), face=cfg.get("face"), cameraModel=photo.VERSION)
            if cfg.get("recording"):
                result.update(sample_seq=record["seq"], sample_id=record["scene"], sample_utc=record["sampledAt"],
                              sample_beijing=record["simAt"], session=record["session"], sim_absolute=record["simSecond"])
            return result

        entry = row(mode, r, i + 1)
        if motion:
            entry.update(witness.read(main_frame, mirror))
        if story and 35 <= t < 50:
            other = "fixed" if timed or motion else "hold"
            other_frame = scene.frame(other, seconds)
            hold = other_frame["record"]
            entry["reference"] = n + len(extra) + 1
            reference = row(other, hold, entry["reference"])
            if motion:
                reference.update(witness.read(other_frame, mirror))
            extra.append(reference)
        main.append(entry)
    return main + extra
