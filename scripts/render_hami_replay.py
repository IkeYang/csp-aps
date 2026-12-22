#!/usr/bin/env python3
"""Reopen a self-contained Hami APS scene, validate its poses, render both cameras."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import bpy
import numpy as np

from build_hami_blender_scene import DEFAULT_OUTPUT, DEFAULT_RUN, DEFAULT_LAYOUT, Replay, select_camera


def verify(scene, data):
    mirrors = [o for o in scene.objects if "aps_panel" in o]
    assert len(mirrors) == 16 and sum(o["count"] for o in mirrors) == len(data.xyz)
    assert scene.frame_end == data.frames and len([img for img in bpy.data.images if img.packed_file]) >= 2
    selected = data.names[data.selected]
    sample = next(o for o in mirrors if o["aps_panel"] == selected)
    ids = sample.data.attributes["mirror_id"].data
    k = int(np.flatnonzero(data.ids == ids[0].value)[0])
    for step, row in enumerate(data.rows):
        scene.frame_set(step+1)
        halo = bpy.data.objects["动态瞄准点 · 靶环"]
        target = data.aims[step, data.selected]
        np.testing.assert_allclose(halo.location[2], target[2], atol=2.e-5)
        assert abs(np.linalg.norm(np.array(halo.location)-target)-.08) < 1.e-5
        panel = bpy.data.objects[f"受热面 · {selected}"]
        np.testing.assert_allclose(panel["mass_flow_kg_s"], float(row[f'flow_{panel["path"].lower()}_kg_s']), rtol=1.e-6)
        for ob in scene.objects:
            if "mirror_id" in ob:
                j = int(np.flatnonzero(data.ids == ob["mirror_id"])[0])
                assert ob.hide_render != data.on[step, j]
                np.testing.assert_allclose(ob.data.splines[0].points[1].co[:3], target, atol=2.e-5)
        evaluated = sample.evaluated_get(bpy.context.evaluated_depsgraph_get())
        normal = np.array(evaluated.data.polygons[0].normal)
        reflected = 2 * np.dot(data.suns[step], normal) * normal - data.suns[step]
        prop = target-data.xyz[k]
        # Blender stores the pivot and each corner as float32, in metres.
        np.testing.assert_allclose(reflected, prop/np.linalg.norm(prop), atol=8.e-5)
    print("Verified", data.scenario, data.frames, "steps for", selected, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenario", choices=["moving", "sudden"])
    parser.add_argument("--input", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--layout", type=Path, default=DEFAULT_LAYOUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--frames", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=12)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    data = Replay(args.input, args.layout, args.scenario)
    bpy.ops.wm.open_mainfile(filepath=str((args.output / f"Hami-APS-{args.scenario}.blend").resolve()))
    sc = bpy.context.scene
    verify(sc, data)
    if args.check_only:
        return
    target = args.frames / args.scenario
    target.mkdir(parents=True, exist_ok=True)
    sc.cycles.samples = args.samples
    sc.render.resolution_x = args.width
    sc.render.resolution_y = round(args.width*9/16)
    sc.render.use_persistent_data = True
    for view in ("receiver", "field"):
        select_camera(sc, view)
        for group in ("07   全景标注", "08   受热面标注"):
            bpy.data.collections[group].hide_render = True
        for i in range(1, sc.frame_end+1):
            sc.frame_set(i)
            sc.render.filepath = str((target / f"{view}-{i:03d}.png").resolve())
            bpy.ops.render.render(write_still=True)
    with np.load(args.input / "replay.npz") as replay:
        (target / "render.json").write_text(json.dumps(dict(scenario=data.scenario,
            count=data.frames, digest=str(replay["digest"]))), encoding="utf-8")


if __name__ == "__main__":
    main()
