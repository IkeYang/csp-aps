"""Blender-only builders shared by the V4 film tool and V5 console.

Use the same mechanical templates as the browser. The reflectance mesh retains
one five-sided face and one stable row per assigned heliostat. At close range
this is the actual gasket substrate under the inset glazing, not a second mirror.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import bpy
import numpy as np
from build_hami_blender_scene import alloy, color_linear, obj, unit
from hami_v4.exchange import decoded
from hami_v5 import assets, photography


def world(points, evaluated):
    mat = np.array(evaluated.matrix_world, float)
    return points @ mat[:3, :3].T + mat[:3, 3]


def states_on_object(ob, states, rows, function, initial):
    """Sampled rigid positions. Only actual changes get a new constant key."""
    assignment = {states[0]: None}
    previous = initial
    slot = None
    for state in states[1:]:
        pts = function(state)
        if not np.allclose(pts, previous, atol=1.0e-7, rtol=0.0):
            if np.allclose(pts, initial, atol=1.0e-7, rtol=0.0):
                slot = None
            else:
                if ob.data.shape_keys is None:
                    ob.shape_key_add(name="基准", from_mix=False)
                slot = ob.shape_key_add(name="动作 " + str(state), from_mix=False)
                slot.data.foreach_set("co", np.ascontiguousarray(pts, dtype=np.float32).ravel())
            previous = pts
        assignment[state] = slot
    for shape in {x for x in assignment.values() if x is not None}:
        last = None
        for t, row in enumerate(rows, 1):
            active = assignment[row["action"]] == shape
            if active != last:
                shape.value = float(active)
                shape.keyframe_insert("value", frame=t)
                last = active


def hardware_object(coll, name, local, coords, indices, ids, level, materials, uv):
    """Bulk RNA transfers keep the full field within the bounded render RAM."""
    n = len(coords.reshape(-1, 3))
    count = n // 3
    data = bpy.data.meshes.new(name)
    data.vertices.add(n)
    data.vertices.foreach_set("co", np.ascontiguousarray(coords, dtype=np.float32).ravel())
    data.loops.add(n)
    data.loops.foreach_set("vertex_index", np.arange(n, dtype=np.int32))
    data.polygons.add(count)
    data.polygons.foreach_set("loop_start", np.arange(0, n, 3, dtype=np.int32))
    data.update(calc_edges=True)
    for m in materials:
        data.materials.append(m)
    kinds = np.tile(local[::3, 4].astype(np.int32), len(indices))
    data.polygons.foreach_set("material_index", kinds)
    for label, values in (("row_index", indices), ("mirror_id", ids[indices])):
        attribute = data.attributes.new(name=label, type="INT", domain="FACE")
        attribute.data.foreach_set("value", np.repeat(values.astype(np.int32), len(local) // 3))
    if level == 2:
        layer = data.uv_layers.new(name="APS")
        layer.data.foreach_set("uv", np.repeat(uv.astype(np.float32), len(local), axis=0).ravel())
    ob = obj(coll, name, data)
    ob["aps_detail"] = int(level)
    ob["instance_count"] = len(indices)
    ob["vertices_per_instance"] = len(local)
    return ob


def assembly(sc, coll, scene, rows, geometry, width, materials, coords):
    terrain = decoded(scene.data["terrain"], "<f4")
    heights = assets.ground(terrain, scene.xyz)
    levels = photography.visible_detail(scene, rows, width)
    states = sorted(geometry)
    ids = np.asarray(scene.data["ids"], np.int32)
    sc["aps_location_sha"] = assets.location_digest(scene.data["ids"], scene.xyz)
    sc["aps_asset_sha"] = assets.manifest()["assetSha"]
    sc["aps_detail_counts"] = np.bincount(levels, minlength=3).tolist()
    sc["aps_grade_range"] = [float((scene.xyz[:, 2] - heights).min()), float((scene.xyz[:, 2] - heights).max())]
    bpy.data.texts.new("共享资产 · ENU").write(json.dumps(assets.manifest(), ensure_ascii=False, indent=2))
    names = ("固定基础及立柱", "轴座与边框", "法兰、驱动、背架与 10+1 分片")
    for level in range(3):
        assigned = np.flatnonzero(levels == level)
        local = assets.hardware(level)
        # One chunk is independent from every other chunk. Animated support
        # and glazing use exactly the same normal as the full survey surface.
        size = max(1, 170000 // len(local))
        for start in range(0, len(assigned), size):
            take = assigned[start : start + size]

            def vertices(state):
                return assets.transform(local, scene.xyz[take], geometry[state][0][take], heights[take])

            data = vertices(states[0])
            ob = hardware_object(
                coll, f"{names[level]} · {start + 1}", local, data, take, ids, level, materials, coords[take]
            )
            if level > 0:
                states_on_object(ob, states, rows, vertices, data)
    return levels


def palette(glass):
    result = [glass]
    for name, color, metallic, roughness in assets.MATERIALS[1:]:
        rgb = np.array(list(bytes.fromhex(color))) / 255.0
        result.append(alloy(name, tuple(color_linear(rgb)), metallic, roughness, 0.0))
    return result


def detail_check(sc, scene, graph, frame, first):
    """Evaluate the same objects the beauty pass actually sees, not proxy CSVs."""
    seen = np.zeros(len(scene.xyz), np.uint8)
    levels = np.zeros(len(scene.xyz), np.uint8)
    err = 0.0
    heights = assets.ground(decoded(scene.data["terrain"], "<f4"), scene.xyz)
    for ob in (o for o in sc.objects if "aps_detail" in o):
        assert not ob.hide_render and not ob.hide_viewport
        evaluated = ob.evaluated_get(graph)
        level = int(ob["aps_detail"])
        n = ob["instance_count"]
        nv = ob["vertices_per_instance"]
        attr = evaluated.data.attributes["row_index"].data
        ids = evaluated.data.attributes["mirror_id"].data
        indices = np.array([attr[i * nv // 3].value for i in range(n)])
        assert np.all(indices >= 0) and np.all(indices < len(scene.xyz))
        if first:
            assert all(ids[i * nv // 3].value == int(scene.data["ids"][j]) for i, j in enumerate(indices))
        np.add.at(seen, indices, 1)
        levels[indices] = level
        if not first and not level:
            continue
        coords = np.empty((n, nv, 3), np.float32)
        evaluated.data.vertices.foreach_get("co", coords.ravel())
        local = assets.hardware(level)
        # Level zero's cylindrical pedestal is fixed. Near and mid levels
        # include every moving connection, corners and visible glass sheets.
        selected = np.flatnonzero(local[:, 3] != assets.YAW) if level == 0 else np.arange(nv)
        if not first and level > 0:
            samples = np.unique(np.linspace(0, nv - 1, min(nv, 140)).astype(int))
            selected = np.union1d(samples, np.flatnonzero(local[:, 4] == 0))
        reference = assets.transform(
            local[selected], scene.xyz[indices], frame["normals"][indices], heights[indices]
        )
        actual = world(coords[:, selected], evaluated)
        err = max(err, float(np.abs(actual - reference).max()))
    if not np.all(seen == 1) or err > 1.0e-4:
        raise ArithmeticError(f"可见机械件身份、接地或刚体变换不符 {err}")
    return err, levels


def checked_positions(sc, scene, blocks, graph, frame, levels, file):
    """Restore ENU from evaluated face geometry and actual object transforms."""
    rows = {}
    normal_error = 0.0
    location_error = 0.0
    for block in blocks:
        ob = block.evaluated_get(graph)
        assert not ob.hide_render and not ob.hide_viewport
        n = ob["count"]
        idx = np.empty(n, np.int32)
        ids = np.empty(n, np.int32)
        ob.data.attributes["row_index"].data.foreach_get("value", idx)
        ob.data.attributes["mirror_id"].data.foreach_get("value", ids)
        vertices = np.empty((n, 5, 3), np.float32)
        ob.data.vertices.foreach_get("co", vertices.ravel())
        loops = np.empty(n * 5, np.int32)
        ob.data.loops.foreach_get("vertex_index", loops)
        v = world(vertices.reshape(-1, 3)[loops].reshape(n, 5, 3), ob)
        center = v.mean(axis=1)
        normals = unit(np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]))
        normal_error = max(normal_error, float(np.abs(normals - frame["normals"][idx]).max()))
        location_error = max(location_error, float(np.abs(center - scene.xyz[idx]).max()))
        assert np.max(np.abs(np.linalg.norm(v - center[:, None], axis=-1) - assets.RADIUS)) < 1.6e-4
        for j, i in enumerate(idx):
            assert int(scene.data["ids"][i]) == ids[j] and i not in rows
            assert scene.data["panels"][scene.sector[i]] == block["aps_panel"]
            assert (ob.data.polygons[j].material_index == 1) == (levels[i] == 2)
            rows[i] = [
                ids[j],
                *center[j],
                i,
                scene.data["kks"][i],
                block["aps_panel"],
                int(scene.available[i]),
                int(frame["mask"][i]),
                int(levels[i]),
                *normals[j],
            ]
    if len(rows) != len(scene.xyz) or location_error > 1.0e-4 or normal_error > 1.0e-4:
        raise ValueError(f"重开场景转心或法线偏差 {location_error} / {normal_error}")
    if file is not None:
        with Path(file).open("w", encoding="utf-8", newline="") as o:
            writer = csv.writer(o)
            writer.writerow(
                ("id", "x", "y", "z", "row", "kks", "panel", "available", "on", "lod", "nx", "ny", "nz")
            )
            writer.writerows(rows[k] for k in sorted(rows))
    return location_error, normal_error
