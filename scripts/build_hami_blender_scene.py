#!/usr/bin/env python3
"""Build an editable Blender 4.5 Hami APS scene from a verified solver run.

One Blender frame per simulation snapshot. Flux, cloud transmission, mirror
activation, sun position and the actual beam destinations use the same clock.
No plugins, external textures or Python drivers are needed after saving.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

import bpy
from mathutils import Vector
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
# The Blender interpreter only needs the standalone, NumPy-based file reader.
sys.path.insert(0, str(ROOT / "src" / "cspaps"))
from hami_files import checked_arrays, read_table  # noqa: E402

DEFAULT_LAYOUT = ROOT / "cases" / "hami_phase1" / "layout.csv"
DEFAULT_RUN = ROOT / "results" / "hami_aps"
DEFAULT_OUTPUT = ROOT / "results" / "hami_3d"
DEG = math.pi / 180.
PALETTE = np.array([[24, 38, 65], [23, 73, 132], [26, 166, 178], [119, 222, 195],
                    [255, 219, 113], [250, 114, 63], [244, 66, 70]], dtype=float) / 255.


def unit(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-15)


def polar(az, radius, z):
    return (radius * math.sin(az * DEG), radius * math.cos(az * DEG), z)


def color_linear(c):
    c = np.clip(c, 0., 1.)
    return np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)


def emission(name, rgb, strength=1):
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = (*rgb, 1)
    mat.use_nodes = True
    tree = mat.node_tree
    tree.nodes.clear()
    e = tree.nodes.new("ShaderNodeEmission")
    e.inputs["Color"].default_value = (*rgb, 1)
    e.inputs["Strength"].default_value = strength
    out = tree.nodes.new("ShaderNodeOutputMaterial")
    out.location = (220, 0)
    tree.links.new(e.outputs["Emission"], out.inputs["Surface"])
    return mat


def alloy(name, color, metal=.4, rough=.42, backlight=.08):
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = (*color, 1)
    mat.use_nodes = True
    b = mat.node_tree.nodes.get("Principled BSDF")
    b.inputs["Base Color"].default_value = (*color, 1)
    b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metal
    b.inputs["Emission Color"].default_value = (*color, 1)
    b.inputs["Emission Strength"].default_value = backlight
    return mat


def atlas(name, rgb, nearest=False):
    """Pack N rasters into one image, advance UV by one raster at every frame."""
    n, h, w, _ = rgb.shape
    rgba = np.ones((n, h, w, 4), np.float32)
    rgba[:, :, :, :3] = color_linear(rgb)
    image = bpy.data.images.new(name, width=w, height=n*h, float_buffer=True, alpha=False)
    image.colorspace_settings.name = "Non-Color"
    image.pixels.foreach_set(rgba.ravel())
    image.update()
    image.pack()
    mat = emission(name, (.35, .7, .8))
    tree = mat.node_tree
    sampler = tree.nodes.new("ShaderNodeTexImage")
    sampler.image = image
    sampler.interpolation = "Closest" if nearest else "Linear"
    sampler.location = (-360, 0)
    coords = tree.nodes.new("ShaderNodeTexCoord")
    coords.location = (-900, 0)
    offset = tree.nodes.new("ShaderNodeVectorMath")
    offset.operation = "ADD"
    offset.location = (-640, 0)
    tree.links.new(coords.outputs["UV"], offset.inputs[0])
    tree.links.new(offset.outputs[0], sampler.inputs["Vector"])
    tree.links.new(sampler.outputs["Color"], tree.nodes.get("Emission").inputs["Color"])
    for frame in range(n):
        offset.inputs[1].default_value[1] = frame / n
        offset.inputs[1].keyframe_insert("default_value", index=1, frame=frame+1)
    return mat


def collection(scene, title):
    coll = bpy.data.collections.new(title)
    scene.collection.children.link(coll)
    return coll


def obj(coll, name, data, material=None):
    ob = bpy.data.objects.new(name, data)
    coll.objects.link(ob)
    if material:
        data.materials.append(material)
    return ob


def mesh(coll, name, vertices, faces, material, uv=None):
    data = bpy.data.meshes.new(name)
    data.from_pydata(vertices, [], faces)
    data.update()
    if uv is not None:
        layer = data.uv_layers.new(name="APS")
        layer.data.foreach_set("uv", np.asarray(uv, dtype=np.float32).ravel())
    return obj(coll, name, data, material)


def cylinder(coll, name, r, z0, z1, material, top=None, sides=64):
    vertices = [polar(k*360/sides, radius, z) for z, radius in ((z0, r), (z1, top or r)) for k in range(sides)]
    faces = []
    for i in range(sides):
        j = (i + 1) % sides
        faces.append((i, i+sides, j+sides, j))
    faces.extend([tuple(range(sides)), tuple(reversed(range(sides, 2*sides)))])
    ob = mesh(coll, name, vertices, faces, material)
    for p in ob.data.polygons[:sides]:
        p.use_smooth = True
    return ob


def tube(coll, name, points, width, mat, loop=False):
    curve = bpy.data.curves.new(name, "CURVE")
    curve.dimensions = "3D"
    curve.bevel_depth = width
    curve.bevel_resolution = 1
    curve.resolution_u = 1
    line = curve.splines.new("POLY")
    line.points.add(len(points)-1)
    line.points.foreach_set("co", np.column_stack((points, np.ones(len(points)))).astype(np.float32).ravel())
    line.use_cyclic_u = loop
    return obj(coll, name, curve, mat)


def ring(coll, name, r, z, width, mat):
    return tube(coll, name, [polar(a, r, z) for a in np.arange(0, 360, 2)], width, mat, True)


def key_visibility(ob, enabled):
    last = None
    for i, show in enumerate(enabled):
        if last != bool(show):
            ob.hide_render = ob.hide_viewport = not bool(show)
            ob.keyframe_insert("hide_render", frame=i+1)
            ob.keyframe_insert("hide_viewport", frame=i+1)
            last = bool(show)


def look_at(ob, position, target):
    ob.location = position
    ob.rotation_euler = (Vector(target)-Vector(position)).to_track_quat("-Z", "Y").to_euler()


class Replay:
    def __init__(self, folder, layout, scenario):
        self.meta = meta = json.loads((folder / "case.json").read_text(encoding="utf-8"))
        self.names = meta["panels"]
        if list(meta["center"][:2]) != [0, 0]:
            raise ValueError("Blender 以塔基为局部原点")
        self.scenario = scenario
        field = read_table(layout)
        self.ids = np.array([int(r["id"]) for r in field])
        self.xyz = np.array([[float(r[k]) for k in "xyz"] for r in field])
        maps, masks, self.sectors = checked_arrays(folder, meta, layout, self.ids, dynamic=True)
        all_rows = read_table(folder / "dynamic.csv")
        indices = [i for i, row in enumerate(all_rows) if row["scenario"] == scenario]
        self.rows = [all_rows[i] for i in indices]
        self.frames = len(indices)
        self.q = maps[indices, 1].reshape(self.frames, *meta["grid"]) / 1000
        self.on = np.unpackbits(masks[indices, 1], axis=1, count=len(self.ids)).astype(bool)
        self.r = meta["diameter"]/2
        self.z = meta["center"][2]
        self.selected = self.names.index(self.rows[0]["panel"])
        self.reference = np.array([polar(float(r["azimuth_deg"]), self.r, float(r["z_m"]))
                                   for r in read_table(folder / "static.csv")])
        self.aims = np.tile(self.reference, (self.frames, 1, 1))
        self.suns = np.zeros((self.frames, 3))
        self.tau = np.ones((self.frames, len(field)))
        for i, row in enumerate(self.rows):
            self.aims[i, self.selected] = polar(float(row["azimuth_deg"]), self.r, float(row["z_m"]))
            el = float(row["sun_el_deg"])*DEG
            self.suns[i] = polar(float(row["sun_az_deg"]), math.cos(el), math.sin(el))
            if row["cloud_active"] == "True":
                d = np.linalg.norm(self.xyz[:, :2]-[float(row["cloud_x"]), float(row["cloud_y"])], axis=1)
                t = np.clip((float(row["cloud_radius"])-d)/float(row["cloud_edge"])+.5, 0, 1)
                self.tau[i] = 1-(1-float(row["cloud_transmittance"]))*t*t*(3-2*t)
            if not np.isclose(self.tau[i, self.sectors == self.selected].mean(), float(row["transmittance"])):
                raise ValueError("云影与面板数据不同步")
            if np.count_nonzero(~self.on[i]) != int(row["dynamic_defocused_mirrors"]):
                raise ValueError("投入镜状态不同步")
        self.temperatures = [r for r in read_table(folder / "dynamic_series_temperatures.csv")
                             if r["scenario"] == scenario and r["operating_state"] == "dynamic"]


def mirror_vertices(xyz, target, sun):
    """Equal-area 48.5 m² pentagons. Normal bisects sun and target unit vectors."""
    n = unit(unit(target - xyz) + sun)
    u = unit(np.cross(n, np.array([0., 0., 1.])))
    v = np.cross(n, u)
    r = math.sqrt(2*48.5/(5*math.sin(math.tau/5)))
    angle = (np.arange(5)*72 + 18) * DEG
    return xyz[:, None, :] + r*(np.cos(angle)[None, :, None]*u[:, None, :] +
                                np.sin(angle)[None, :, None]*v[:, None, :])


def add_mirrors(scene, sim):
    coll = collection(scene, "02   镜场   /   16 个独立扇区")
    n = len(sim.ids)
    width = 256
    height = math.ceil(n/width)
    image = np.zeros((sim.frames, height*width, 3), np.float32)
    shade = (.70 + (sim.ids*53 % 109)/360.)[..., None]
    base = shade * [.68, .85, 1.]
    base[sim.sectors == sim.selected] = shade[sim.sectors == sim.selected] * [.34, 1., .85]
    image[:, :n] = base[None, :, :]*(.24+.76*sim.tau[..., None])
    image[:, :n][~sim.on] = [.22, .29, .355]
    mat = atlas("投入与云影 · 逐镜索引", image.reshape(sim.frames, height, width, 3), nearest=True)
    for p, name in enumerate(sim.names):
        ix = np.flatnonzero(sim.sectors == p)
        xyz = sim.xyz[ix]
        uv = np.column_stack([(ix % width+.5)/width, (ix//width+.5)/(height*sim.frames)])
        poses = mirror_vertices(xyz, sim.aims[0, p], sim.suns[0])
        ob = mesh(coll, f"{name} · {len(ix):,} 面", poses.reshape(-1, 3).tolist(),
                  np.arange(len(ix)*5).reshape(-1, 5).tolist(), mat, np.repeat(uv, 5, axis=0))
        ob.data.attributes.new(name="mirror_id", type="INT", domain="FACE").data.foreach_set(
            "value", sim.ids[ix].astype(np.int32))
        ob["aps_panel"] = name
        ob["count"] = len(ix)
        ob["active_sector"] = p == sim.selected
        ob.shape_key_add(name="Basis", from_mix=False)
        keys = ob.data.shape_keys
        keys.use_relative = False
        for frame in range(1, sim.frames):
            key = ob.shape_key_add(name=sim.rows[frame]["local_time"][11:19], from_mix=False)
            verts = mirror_vertices(xyz, sim.aims[frame, p], sim.suns[frame])
            key.data.foreach_set("co", verts.astype(np.float32).ravel())
            key.interpolation = "KEY_LINEAR"
        keys.key_blocks[0].interpolation = "KEY_LINEAR"
        keys.eval_time = 0
        keys.keyframe_insert("eval_time", frame=1)
        keys.eval_time = keys.key_blocks[-1].frame
        keys.keyframe_insert("eval_time", frame=sim.frames)
def add_site(scene, sim, steel, cyan, amber):
    coll = collection(scene, "01   场区与太阳")
    floor = emission("场区 · 藏青", (.0045, .0125, .023))
    grid = emission("方位与距离", (.019, .064, .094))
    fine = emission("场区格网", (.008, .024, .039))
    deck = alloy("塔基钢环", (.12, .19, .26))
    z = min(-33., sim.xyz[:, 2].min()-6.)
    mesh(coll, "镜场投影基面", [(-5000,-5000,z), (5000,-5000,z), (5000,5000,z), (-5000,5000,z)],
         [(0,1,2,3)], floor)
    for k in range(-2000, 2600, 100):
        tube(coll, f"X {k}", [(k, -2500, z+.3), (k, 2900, z+.3)], .32, fine)
        tube(coll, f"Y {k}", [(-2500, k, z+.3), (2500, k, z+.3)], .32, fine)
    for r in range(250, 1751, 250):
        ring(coll, f"{r} m", r, z+.5, .45, grid)
    for k in range(16):
        a = sim.meta["panel_zero"] + k*22.5
        tube(coll, f"方位 {a}°", [polar(a, 115, z+1), polar(a, 1460, z+1)], .38, grid)
    s = sim.selected
    start = sim.meta["panel_zero"] + s*22.5
    radius = np.linalg.norm(sim.xyz[sim.sectors == s, :2], axis=1).max()+15
    outline = [polar(a, radius, z+2) for a in np.linspace(start, start+22.5, 45)]
    outline += [polar(a, 120, z+2) for a in np.linspace(start+22.5, start, 12)]
    tube(coll, "调度扇区边界", outline, .92, cyan, True)
    for r, low, high in [(74,z, z+5), (53, z+5, z+9), (30,z+9,-.1), (20,-.1,2)]:
        cylinder(coll, f"塔基 {r}", r, low, high, deck)
        ring(coll, "塔基定位", r, high, .65, grid if r != 30 else cyan)
    # Panel-end height to pivot, shown above the separate reference grid.
    vertices, faces = [], []
    for x, y, pivot in sim.xyz:
        n = len(vertices)
        vertices.extend([(x-.29,y,pivot-4.62), (x+.29,y,pivot-4.62), (x+.29,y,pivot), (x-.29,y,pivot)])
        faces.append((n, n+1, n+2, n+3))
    mesh(coll, "立柱 · 高度示意", vertices, faces, steel)
    sun = obj(coll, "太阳 · 逐帧位置", bpy.data.lights.new("DNI", "SUN"))
    sun.data.angle = .53*DEG
    sun.data.color = (1., .91, .77)
    for i, sv in enumerate(sim.suns):
        look_at(sun, sv*3000, (0, 0, 0))
        sun.keyframe_insert("rotation_euler", frame=i+1)
        sun.data.energy = float(sim.rows[i]["sky_dni_w_m2"]) / 360
        sun.data.keyframe_insert("energy", frame=i+1)
    for pos, power, size, color in (((-500, -240, 680), 4e6, 550, (.52, .8, 1.)),
                                    ((380, 440, 300), 3e6, 450, (1., .85, .69))):
        lamp = obj(coll, "塔身补光", bpy.data.lights.new("柔光", "AREA"))
        lamp.data.energy, lamp.data.size, lamp.data.color = power, size, color
        look_at(lamp, pos, (0, 0, 180))
    shadow = collection(scene, "06   合成云影   /   地面足迹")
    violet = emission("云影半径", (.38, .27, .95), 1.6)
    edge = emission("半影宽度", (.09, .055, .21))
    radius = float(sim.rows[0]["cloud_radius"])
    edge_r = float(sim.rows[0]["cloud_edge"])/2.
    for r, mat in [(radius, violet), (radius+edge_r, edge), (radius-edge_r, edge)]:
        c = ring(shadow, f"云影 {r} m", r, .0, 1.15 if r == radius else .65, mat)
        for i, row in enumerate(sim.rows):
            c.location = (float(row["cloud_x"]), float(row["cloud_y"]), 2.)
            c.keyframe_insert("location", frame=i+1)
        key_visibility(c, [r["cloud_active"] == "True" for r in sim.rows])


def add_receiver(scene, sim, steel, cyan, amber):
    coll = collection(scene, "03   吸热器   /   逐帧入射能流")
    carbon = alloy("塔筒 · 消光钢", (.062, .101, .135), .35, .44, .17)
    white = emission("靶环 · 白", (.89, .98, 1.), 2.6)
    hot = emission("塔顶 · 辉光", (1., .45, .05), 3.2)
    z0 = sim.z-sim.meta["height"]/2
    z1 = sim.z+sim.meta["height"]/2
    r = sim.r
    cylinder(coll, "塔筒", 12.5, 0, z0-3.6, steel, 9.7)
    for ri, low, high, mat in [(10.8, z0-4.1, z0-3.8, carbon), (12., z0-3.8, z0-3.5, steel),
                               (9.6, z0-3.5, z0-1.6, carbon), (10.6, z0-1.6, z0-1.32, steel),
                               (8.1, z0-1.32, z0-.4, carbon), (7.8, z0-.4, z0-.03, steel),
                               (7.35, z1, z1+.35, steel), (7.8, z1+.35, z1+.75, carbon),
                               (7.9, z1+.75, z1+.9, steel), (7.1, z1+.9, z1+1.1, carbon)]:
        cylinder(coll, "环形平台", ri, low, high, mat)
    for h in [z1+.78, z0-.44]:
        ring(coll, "边环", r+.78, h, .045, hot)
    for angle in range(0, 360, 15):
        tube(coll, "支承肋", [polar(angle, 9.52, z0-3.5), polar(angle, 10.4, z0-1.55)], .08, steel)
        tube(coll, "栏杆", [polar(angle, 10.52, z0-1.32), polar(angle, 10.52, z0-.5)], .037, carbon)
    ring(coll, "上扶手", 10.52, z0-.5, .052, carbon)
    layer = np.clip(sim.q / sim.meta["incident_afd_kw_m2"], 0, 1)*(len(PALETTE)-1)
    idx = np.minimum(layer.astype(int), len(PALETTE)-2)
    rgb = PALETTE[idx] + (layer-idx)[..., None]*(PALETTE[idx+1]-PALETTE[idx])
    # Duplicate the outer rows to prevent blending into the next frame.
    flux = atlas("吸热面 · 入射能流密度", np.pad(rgb, ((0,0), (1,1), (0,0), (0,0)), mode="edge"))
    n_z = sim.meta["grid"][0]
    low = 1/(n_z+2)/sim.frames
    high = (n_z+1)/(n_z+2)/sim.frames
    for p, panel in enumerate(sim.names):
        a = sim.meta["panel_zero"] + 22.5*p
        vertices, faces, uv = [], [], []
        for k in range(49):
            col = a+22.5*k/48
            vertices += [polar(col, r, z0), polar(col, r, z1)]
            if k:
                u = col/360
                prev = (col-22.5/48)/360
                faces.append((2*k-2, 2*k-1, 2*k+1, 2*k))
                uv.extend([(prev, low), (prev, high), (u, high), (u, low)])
        ob = mesh(coll, f"受热面 · {panel}", vertices, faces, flux, uv)
        readings = [row for row in sim.temperatures if row["panel"] == panel]
        ob["path"] = readings[0]["branch"]
        ob["order"] = int(readings[0]["order"])
        for t, row in enumerate(readings):
            for name in ["salt_inlet_c", "salt_outlet_c", "heat_mw", "mass_flow_kg_s"]:
                ob[name] = float(row[name])
                ob.keyframe_insert(data_path=f'["{name}"]', frame=t+1)
        tube(coll, f"屏缝 · {panel}", [polar(a, r, z0), polar(a, r, z1)], .027, carbon)
        for b in np.linspace(a, a+22.5, 17)[1:-1]:
            tube(coll, "示意竖纹 · 非管数", [polar(b, r-.014, z0), polar(b, r-.014, z1)], .015, carbon)
        ring_pts = [polar(b, r+.06, z0+.08) for b in np.linspace(a+.1, a+22.4, 24)]
        tube(coll, f"盐路色带 · {panel}", ring_pts, .095, cyan if panel in sim.meta["paths"]["A"] else amber)

    pipes = collection(scene, "04   两路八屏串联   /   连接示意")
    for j, (branch, route) in enumerate(sim.meta["paths"].items()):
        pts = []
        for panel in route:
            p = sim.names.index(panel)
            a = sim.meta["panel_zero"] + (p+.5)*22.5
            pts.append(polar(a, r-.48, z1+1.36+j*.26))
        ob = tube(pipes, branch+"  "+" → ".join(route), pts, .11, [cyan, amber][j])
        ob["说明"] = "交叉串联关系示意，非配管尺寸"
    targets = collection(scene, "05   静态基准与动态光束")
    for p, name in enumerate(sim.names):
        a = math.degrees(math.atan2(*sim.reference[p,:2]))
        pts = [polar(a+.17/r/DEG*math.cos(t), r+.035, sim.reference[p,2]+.17*math.sin(t))
               for t in np.linspace(0, math.tau, 48, endpoint=False)]
        tube(targets, f"静态点 · {name}", pts, .034, amber if p == sim.selected else white, True)
    guide = [(math.cos(t)*.43, 0, math.sin(t)*.43) for t in np.linspace(0, math.tau, 64, endpoint=False)]
    halo = tube(targets, "动态瞄准点 · 靶环", guide, .04, white, True)
    for d in [-1, 1]:
        for a in [0, 2]:
            line = np.zeros((2, 3))
            line[:, a] = d*np.array([.25, .64])
            tick = tube(targets, "靶标", line, .029, white)
            tick.parent = halo
    for i, row in enumerate(sim.rows):
        az = float(row["azimuth_deg"])
        halo.location = polar(az, r+.08, float(row["z_m"]))
        halo.rotation_euler[2] = -az*DEG
        halo.keyframe_insert("location", frame=i+1)
        halo.keyframe_insert("rotation_euler", frame=i+1)
    beam = emission("定日镜 · 反射光束", (.15, .92, .69), 3.3)
    ix = np.flatnonzero(sim.sectors == sim.selected)
    pick = np.random.default_rng(98).choice(ix, min(38, len(ix)), replace=False)
    for k in pick:
        ob = tube(targets, f"反射光束 · #{sim.ids[k]}", [sim.xyz[k], sim.aims[0,sim.selected]], .55, beam)
        # Keep the optical axis exact while tapering the illustrative volume to a point.
        ob.data.splines[0].points[1].radius = .002
        ob["mirror_id"] = int(sim.ids[k])
        for i, target in enumerate(sim.aims[:, sim.selected]):
            ob.data.splines[0].points[1].co = (*target, 1.)
            ob.data.keyframe_insert("splines[0].points[1].co", frame=i+1)
        key_visibility(ob, sim.on[:, k])
    return halo
def make_camera(coll, name, position, target, size):
    camera = obj(coll, name, bpy.data.cameras.new(name))
    look_at(camera, position, target)
    camera.data.type = "ORTHO"
    camera.data.ortho_scale = size
    camera.data.clip_start = .1
    camera.data.clip_end = 18000.
    return camera


def camera_ui(scene, camera, sim, close=False):
    group = collection(scene, "08   受热面标注" if close else "07   全景标注")
    width = camera.data.ortho_scale
    white = emission("标题 · 冷白", (.86, .92, .99))
    green = emission("标签 · 薄荷", (.12, .94, .76))
    secondary = emission("注释 · 冰蓝", (.44, .65, .82))

    def text(body, x, y, size, mat, visible_at=None, align="LEFT"):
        curve = bpy.data.curves.new("HUD", "FONT")
        curve.body, curve.size, curve.align_x = body, size*width, align
        ob = obj(group, body, curve, mat)
        ob.parent = camera
        ob.location = (x*width, y*width, -20.)
        ob.visible_shadow = False
        ob.visible_diffuse = False
        ob.visible_glossy = False
        if visible_at is not None:
            key_visibility(ob, np.arange(sim.frames) == visible_at)

    text("H A M I    /    A P S", -.466, .225, .026, white)
    text("RECEIVER     02" if close else "HELIOSTAT FIELD     01", -.465, .203, .0145, green)
    text("SYNTHETIC CLOUD   /   "+("MOVING SHADOW" if sim.scenario == "moving" else "SUDDEN CLEARING"),
         .46, .232, .013, secondary, align="RIGHT")
    text("IDEAL AIM    /    SIMULATION" if close else "IDEAL AIM     /     INCIDENT AFD     /     SIMULATION",
         -.464, -.247, .012, secondary)
    for i, row in enumerate(sim.rows):
        a = float(row["azimuth_deg"])
        h = float(row["z_m"])
        text(row["local_time"][11:19]+"    UTC+8", .46, .201, .021, white, i, align="RIGHT")
        text(f"{row['panel']}    {a:.2f} deg   /   {h:.2f} m", .46, -.244, .0155, green, i, align="RIGHT")
        if close:
            text(f"{float(row['dynamic_mw']):.2f} MWth", -.464, .078, .022, white, i)
            text(f"{100*float(row['dynamic_fine_afd_ratio']):.2f} % AFD", -.464, .047, .018, green, i)
            text(f"A     {float(row['dynamic_path_a_outlet_c']):.1f} C", -.464, -.031, .018, white, i)
            text(f"B     {float(row['dynamic_path_b_outlet_c']):.1f} C", -.464, -.062, .018, white, i)
            text(f"{100*float(row['transmittance']):.1f} %", .46, .042, .025, white, i, align="RIGHT")
        else:
            text(f"{len(sim.ids)-int(row['dynamic_defocused_mirrors']):,}   /   {len(sim.ids):,}   ON",
                 -.464, -.221, .017, white, i)
    if close:
        text("ABSORBED POWER", -.464, .11, .012, secondary)
        text("OUTLET SALT", -.464, -.004, .012, secondary)
        text(sim.names[sim.selected]+"    TRANSMITTANCE", .46, .077, .012, secondary, align="RIGHT")
        text("A   "+ "  >  ".join(sim.meta["paths"]["A"]), -.464, -.13, .010, green)
        text("B   "+ "  >  ".join(sim.meta["paths"]["B"]), -.464, -.152, .010, secondary)


def build(sim, out, *, preview_width=0, samples=8):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.preferences.filepaths.save_version = 0
    sc = bpy.context.scene
    sc.name = "哈密一期 APS · "+("移动云影" if sim.scenario == "moving" else "突发云散")
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.cycles.samples = samples
    sc.cycles.max_bounces = 1
    sc.cycles.use_denoising = False
    sc.cycles.use_adaptive_sampling = False
    sc.render.threads_mode = "FIXED"
    sc.render.threads = 16
    sc.render.resolution_x, sc.render.resolution_y = 1920, 1080
    sc.render.resolution_percentage = 100
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_mode = "RGB"
    sc.render.fps = 4
    sc.frame_start, sc.frame_end = 1, sim.frames
    sc.world = bpy.data.worlds.new("场区环境")
    sc.world.use_nodes = True
    sc.world.node_tree.nodes.get("Background").inputs[0].default_value = (.013, .035, .067, 1.)
    sc.view_settings.view_transform = "Standard"
    sc["assumptions"] = "仿真 · 合成云影 · 理想瞄准 · AFD 试算 · 投入镜中心射线命中"
    sc["time_step_s"] = sim.meta["dt_s"]
    sc["controlled"] = sim.names[sim.selected]
    steel = alloy("塔体 · 铝灰", (.39, .5, .59), .5, .31, .23)
    cyan = emission("A 路 · 青", (.06, .91, .74), 1.5)
    amber = emission("B 路 · 金", (1., .42, .075), 1.45)
    add_site(sc, sim, steel, cyan, amber)
    add_mirrors(sc, sim)
    add_receiver(sc, sim, steel, cyan, amber)
    cameras = collection(sc, "00   相机   /   场区与管屏")
    field = make_camera(cameras, "01 · 全镜场", (2120, -3310, 2590), (0, 332, 22), 2320.)
    close_pos = polar(sim.meta["panel_zero"]+(sim.selected+.5)*22.5, 115, sim.z+15.)
    close = make_camera(cameras, "02 · 吸热器", close_pos, (0, 0, sim.z), 43.)
    close.data.clip_end = 148.
    # HUD items are camera-local. Keep them out of the field camera by using a
    # separate render collection for each lens when exporting.
    camera_ui(sc, field, sim)
    camera_ui(sc, close, sim, close=True)
    sc.camera = field
    sc["field_camera"] = field.name
    sc["receiver_camera"] = close.name
    select_camera(sc, "field")
    for i, row in enumerate(sim.rows):
        if i == 0 or i%8 == 0 or row["cloud_active"] != sim.rows[i-1]["cloud_active"]:
            sc.timeline_markers.new(row["local_time"][11:19], frame=i+1)
    for action in bpy.data.actions:
        for fc in action.fcurves:
            for pt in fc.keyframe_points:
                pt.interpolation = "CONSTANT" if "hide_" in fc.data_path else "LINEAR"
    notes = bpy.data.texts.new("APS · 使用说明")
    notes.write("第 1 帧为起始时刻。每帧间隔 15 秒，按 4 fps 播放等效 60 倍速。选中相机后 Ctrl+数字键盘 0 切换镜头。\n"
                "近景输出时打开 08 标注集合的渲染开关，全景输出时关闭。\n"
                "渲染模式查看逐帧入射热流与云影。镜场颜色编码逐镜投入及透过率，灰色散焦镜的停泊姿态未建模。\n"
                "盐路为拓扑示意。管屏自定义属性记录该帧的吸收功率、流量与温度，竖纹仅示意管束。"
                "镜位及中心射线按仿真几何，立柱、平台及塔体外观为示意。\n"
                + json.dumps(sim.meta, indent=2, ensure_ascii=False))
    for area in bpy.context.screen.areas if bpy.context.screen else []:
        if area.type == "VIEW_3D":
            space = area.spaces.active
            space.overlay.show_overlays = False
            space.clip_end = 18000.
            space.region_3d.view_perspective = "CAMERA"
            space.shading.type = "MATERIAL"
    out.mkdir(parents=True, exist_ok=True)
    sc.render.filepath = f"//frames/{sim.scenario}-"
    sc.frame_set(24 if sim.scenario == "moving" else 20)
    path = out / f"Hami-APS-{sim.scenario}.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(path.resolve()), compress=True)
    print(f"Saved {path}   {len(sim.ids)} mirrors   {sim.frames} frames", flush=True)
    if preview_width:
        sc.render.resolution_x = preview_width
        sc.render.resolution_y = round(preview_width*9/16)
        for name, camera in (("field", field), ("receiver", close)):
            select_camera(sc, name)
            sc.render.filepath = str((out / f"{sim.scenario}-{name}.png").resolve())
            bpy.ops.render.render(write_still=True)


def select_camera(scene, view):
    scene.camera = bpy.data.objects[scene[view + "_camera"]]
    bpy.data.collections["08   受热面标注"].hide_render = view == "field"
    bpy.data.collections["07   全景标注"].hide_render = view == "receiver"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenario", choices=["moving", "sudden"], default="moving", nargs="?")
    parser.add_argument("--input", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--layout", type=Path, default=DEFAULT_LAYOUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--no-render", action="store_true")
    args = parser.parse_args(sys.argv[sys.argv.index("--")+1:] if "--" in sys.argv else None)
    run = Replay(args.input, args.layout, args.scenario)
    build(run, args.output, preview_width=0 if args.no_render else args.width, samples=args.samples)


if __name__ == "__main__":
    main()
