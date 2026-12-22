#!/usr/bin/env python3
"""Build a self-contained, GPU-renderable Blender 4.5 film from one signed scene.

The isolated Blender interpreter needs bpy and NumPy only. No dashboard state,
system packages from the solver, external assets or Python drivers are used.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "cspaps"))
from build_hami_blender_scene import (
    alloy,
    collection,
    color_linear,
    cylinder,
    emission,
    look_at,
    mesh,
    obj,
    polar,
    ring,
    tube,
    unit,
)
from hami_v4.exchange import decoded, load_scene
from hami_v4.resources import ensure_capacity, limit
from hami_v5.replay import read_capture
from hami_v5 import assets, photography
import hami_blender_assembly as fittings

TAU = math.tau


def vertices(ids, normal, xyz):
    a = normal[ids].copy()
    u = np.cross(a, [0.0, 0.0, 1.0])
    u[np.linalg.norm(u, axis=1) < 1.0e-6] = [1.0, 0.0, 0.0]
    u = unit(u)
    v = np.cross(a, u)
    r = assets.RADIUS
    angle = np.radians(np.arange(5) * 72 + 18)
    return xyz[ids, None, :] + r * (
        np.cos(angle)[None, :, None] * u[:, None, :] + np.sin(angle)[None, :, None] * v[:, None, :]
    )


def norm(scene, action):
    mask, pose = scene.controls[action][:2]
    a = np.radians(pose[:, 0])
    R = scene.data["receiver"]["radius"]
    aims = np.column_stack([np.sin(a) * R, np.cos(a) * R, pose[:, 1]])
    solar = scene.sun_for(action) if hasattr(scene, "sun_for") else scene.sun
    normals = unit(solar + unit(aims - scene.xyz))
    normals[~mask] = [0.0, 0.0, 1.0]
    return normals, aims


def key_socket(socket, entries, vector=False):
    prev = None
    for i, value in enumerate(entries, 1):
        if value == prev:
            continue
        socket.default_value = value
        if vector:
            for j in (0, 1):
                socket.keyframe_insert("default_value", frame=i, index=j)
        else:
            socket.keyframe_insert("default_value", frame=i)
        prev = value


def packed(name, rgb):
    h, w, _ = rgb.shape
    im = bpy.data.images.new(name, width=w, height=h, float_buffer=True, alpha=False)
    im.colorspace_settings.name = "Non-Color"
    rgba = np.ones((h, w, 4), np.float32)
    rgba[:, :, :3] = rgb
    im.pixels.foreach_set(rgba.ravel())
    im.update()
    im.pack()
    return im


class Tiles:
    """Pack one tile per distinct optical state. UV origin is bottom left."""

    def __init__(self, width, height, length):
        self.x = math.ceil(math.sqrt(length * height / width))
        self.y = math.ceil(length / self.x)
        self.w = width
        self.h = height
        self.image = np.zeros((self.y * height, self.x * width, 3), np.float32)
        if max(self.image.shape) > 16384:
            raise ValueError("贴图尺寸超出预留范围")

    def put(self, i, v):
        x = i % self.x * self.w
        y = i // self.x * self.h
        self.image[y : y + self.h, x : x + self.w, :] = v

    def connect(self, tree, indices, name, nearest=True):
        image = packed(name, self.image)
        tex = tree.nodes.new("ShaderNodeTexImage")
        tex.image = image
        tex.interpolation = "Closest" if nearest else "Linear"
        tex.location = (-390, 150)
        uv = tree.nodes.new("ShaderNodeTexCoord")
        uv.location = (-1050, 150)
        vector = tree.nodes.new("ShaderNodeVectorMath")
        vector.operation = "MULTIPLY_ADD"
        vector.location = (-700, 150)
        vector.inputs[1].default_value = (1 / self.x, 1 / self.y, 1.0)
        key_socket(
            vector.inputs[2],
            [(int(i % self.x) / self.x, int(i // self.x) / self.y, 0.0) for i in indices],
            True,
        )
        tree.links.new(uv.outputs["UV"], vector.inputs[0])
        tree.links.new(vector.outputs[0], tex.inputs["Vector"])
        return tex.outputs[0]


def sky(sc, scene, synthetic_ridges=True, live_rows=None):
    # Synthetic panorama. Geometry and direct lighting use the signed sun vector.
    sc.world = bpy.data.worlds.new("哈密 · 合成天空与地平线")
    sc.world.use_nodes = True
    tree = sc.world.node_tree
    bg = tree.nodes.get("Background")
    env = tree.nodes.new("ShaderNodeTexEnvironment")
    env.location = (-400, 0)
    w, h = 2048, 1024
    rng = np.random.default_rng(16)
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    az = x * TAU / w
    el = (y / h - 0.5) * math.pi
    up = np.sin(el)
    high = np.array([0.135, 0.289, 0.521])
    horizon = np.array([0.92, 0.903, 0.897])
    rgb = high + (horizon - high) * (1 - np.clip(up, 0, 1)[..., None]) ** 3.8
    cloud = np.zeros_like(up)
    for k in range(7):
        a, b = 24 * 2**k, 12 * 2**k
        noise = rng.random((b + 1, a), dtype=np.float32)
        xx = x * a / w
        yy = y * b / h
        u, v = xx.astype(int), yy.astype(int)
        f, g = xx - u, yy - v
        f = f * f * (3 - 2 * f)
        g = g * g * (3 - 2 * g)
        q = (u + 1) % a
        z = (noise[v, u] * (1 - f) + noise[v, q] * f) * (1 - g) + (
            noise[v + 1, u] * (1 - f) + noise[v + 1, q] * f
        ) * g
        cloud += (z - 0.5) * (0.57**k)
    # Whispy layers live above the site and reflect from the mirrors.
    strength = np.clip((cloud - 0.045) * 2.1, 0.0, 1.0) * np.clip(up * 7, 0.0, 1.0) * 0.52
    rgb += strength[..., None] * (np.array([1.45, 1.45, 1.44]) - rgb)
    glow = np.maximum(
        0, (np.cos(az) * -scene.sun[0] + np.sin(az) * scene.sun[1]) * np.cos(el) + up * scene.sun[2]
    )
    rgb += (0.16 * glow**6 + 2.6 * glow**230)[..., None] * [1.0, 0.817, 0.62]
    floor = np.clip(-up * 6.5, 0.0, 1.0)[..., None]
    rgb = np.where(
        (up < 0)[..., None], horizon * (1.0 - floor) + np.array([0.32, 0.259, 0.18]) * floor, rgb
    )
    env.image = packed("天幕 · 程序化环境映射", rgb)
    tree.links.new(env.outputs[0], bg.inputs[0])
    bg.inputs[1].default_value = 1.04 if sc.get("aps_presentation") == "v5" else .90
    coll = collection(sc, "01  /  天光与远山")
    sun = obj(coll, "太阳 · 采样几何" if live_rows else "太阳 · 冻结事件几何", bpy.data.lights.new("太阳", "SUN"))
    sun.data.energy = 4.3 * scene.data["cfg"]["dni"] / 800.0
    sun.data.color = (1.0, 0.886, 0.735)
    sun.data.angle = 0.0105
    if sc.get("aps_presentation") == "v5":
        sun.visible_glossy = False
    look_at(sun, scene.sun * 5000, (0, 0, 0))
    if live_rows:
        last = None
        for i, row in enumerate(live_rows, 1):
            action = row["action"]
            if action == last:
                continue
            last = action
            look_at(sun, scene.sun_for(action) * 5000, (0, 0, 0))
            sun.data.energy = 4.3 * scene.dni_for(action) / 800.0
            sun.keyframe_insert("location", frame=i)
            sun.keyframe_insert("rotation_euler", frame=i)
            sun.data.keyframe_insert("energy", frame=i)
    sc.world.cycles.sampling_method = "AUTOMATIC" if sc.get("aps_presentation") == "v5" else "NONE"
    if not synthetic_ridges:
        return
    for m in range(4):
        # Bands of ridged noise with atmospheric perspective baked in their colour.
        count = 870
        a = np.arange(count) * TAU / count
        crest = sum(np.sin(a * (3 * 2**j + 1) + rng.uniform(0, 7)) * 135 / (1.59**j) for j in range(7))
        crest = (170 + crest * 0.69) * (1 + m * 0.78)
        vs = []
        fs = []
        for j in range(8):
            r = 3800 + 1990 * m + 240 * j + 165 * np.sin(a * 7 + m) + 35 * rng.random(count)
            z = crest * np.sin(0.4 * j) ** 1.9 - 49 + 12 * np.cos(39 * a + j) + rng.random(count) * 16
            vs.extend(np.c_[r * np.sin(a), r * np.cos(a), z])
            if j:
                for k in range(count):
                    b = (j - 1) * count + k
                    c = (j - 1) * count + (k + 1) % count
                    fs.extend([(b, c, c + count), (b, c + count, b + count)])
        material = alloy(
            "山脊 " + str(m), tuple(np.array([0.136, 0.129, 0.124]) * (1.0 - m * 0.09)), 0.0, 1.0, 0.0
        )
        b = material.node_tree.nodes.get("Principled BSDF")
        b.inputs["Emission Color"].default_value = (
            0.24 + m * 0.18,
            0.26 + m * 0.18,
            0.31 + m * 0.18,
            1.0,
        )
        b.inputs["Emission Strength"].default_value = 0.74
        mesh(coll, "远山 " + str(m), vs, fs, material)


def cloud_volume(sc, scene, rows):
    """Cloud height is illustrative. The exact DNI texture already accounts for attenuation."""
    count = max(map(len, scene.data["clouds"]))
    if not count:
        return
    coll = collection(sc, "06  /  云体示意 · 按地面云影反投")
    for cell in range(count):
        m = bpy.data.materials.new("云团示意 " + str(cell + 1))
        m.use_nodes = True
        tree = m.node_tree
        tree.nodes.clear()
        link = tree.links.new

        def node(kind, x, y):
            n = tree.nodes.new("ShaderNode" + kind)
            n.location = (x, y)
            return n

        tex = node("TexCoord", -1050, 0)
        noise = node("TexNoise", -805, 0)
        for key, value in [("Scale", 3.9), ("Detail", 5.5), ("Roughness", 0.62), ("Distortion", 0.32)]:
            noise.inputs[key].default_value = value
        link(tex.outputs["Generated"], noise.inputs["Vector"])
        dist = node("VectorMath", -800, 240)
        dist.operation = "DISTANCE"
        link(tex.outputs["Generated"], dist.inputs[0])
        dist.inputs[1].default_value = (0.5, 0.5, 0.5)
        edge = node("Math", -560, 250)
        edge.operation = "MULTIPLY_ADD"
        link(dist.outputs["Value"], edge.inputs[0])
        edge.inputs[1].default_value = 0.54
        edge.inputs[2].default_value = 0.347
        base = node("Math", -310, 80)
        base.operation = "SUBTRACT"
        base.use_clamp = True
        link(noise.outputs["Fac"], base.inputs[0])
        link(edge.outputs[0], base.inputs[1])
        density = node("Math", -80, 80)
        density.operation = "MULTIPLY"
        link(base.outputs[0], density.inputs[0])
        # Scatter in a real finite volume. The calibrated light field is
        # applied only through the archived mirror and ground textures.
        volume = node("VolumePrincipled", 145, 70)
        volume.inputs["Color"].default_value = (0.93, 0.963, 1.0, 1.0)
        volume.inputs["Anisotropy"].default_value = 0.24
        link(density.outputs[0], volume.inputs["Density"])
        height_coord = node("SeparateXYZ", -780, -400)
        link(tex.outputs["Generated"], height_coord.inputs[0])
        sky_light = node("Math", -460, -410)
        sky_light.operation = "MULTIPLY_ADD"
        link(height_coord.outputs["Z"], sky_light.inputs[0])
        sky_light.inputs[1].default_value = 1.85
        sky_light.inputs[2].default_value = 0.06
        emission_strength = node("Math", -80, -180)
        emission_strength.operation = "MULTIPLY"
        link(density.outputs[0], emission_strength.inputs[0])
        link(sky_light.outputs[0], emission_strength.inputs[1])
        link(emission_strength.outputs[0], volume.inputs["Emission Strength"])
        volume.inputs["Emission Color"].default_value = (0.89, 0.944, 1.0, 1.0)
        out = node("OutputMaterial", 470, 80)
        link(volume.outputs["Volume"], out.inputs["Volume"])
        points = [(x, y, z) for z in (-1, 1) for x, y in [(-1, -1), (1, -1), (1, 1), (-1, 1)]]
        faces = [(3, 2, 1, 0), (4, 5, 6, 7)] + [
            (i, (i + 1) % 4, 4 + (i + 1) % 4, i + 4) for i in range(4)
        ]
        ob = mesh(coll, "云影反投 · " + str(cell + 1), points, faces, m)
        ob["assumption"] = "按地面投影定位，云高与形态为示意，不重复施加云影"
        ob.visible_shadow = False
        ob.visible_diffuse = False
        ob.visible_glossy = False
        values = []
        prev = None
        height = 515.0 + 56 * cell
        for ix, r in enumerate(rows, 1):
            if "weatherStates" in scene.data:
                cells = scene.data["clouds"][r["action"]]
                x, y, radius, strength = cells[cell] if len(cells) > cell else (0., 0., 1., 0.)
                solar = scene.sun_for(r["action"])
            else:
                t = r["phase"]
                a = int(np.clip(np.searchsorted(scene.knots, t, side="right") - 1, 0, len(scene.knots) - 2))
                f = np.clip((t - scene.knots[a]) / (scene.knots[a + 1] - scene.knots[a]), 0, 1)
                u, v = scene.data["clouds"][a : a + 2]
                x, y, radius, strength = np.asarray(u[cell]) * (1 - f) + np.asarray(v[cell]) * f
                solar = scene.sun
            values.append(float(0.101 * strength))
            hidden = bool(strength < 0.0001)
            if prev is None or hidden != prev:
                ob.hide_render = hidden
                ob.hide_viewport = hidden
                ob.keyframe_insert("hide_render", frame=ix)
                ob.keyframe_insert("hide_viewport", frame=ix)
            prev = hidden
            if not hidden:
                ob.location = (x, y, 0) + solar * (height / max(0.01, solar[2]))
                ob.scale = (1.11 * radius, 1.13 * radius, min(153.0, radius * 0.29))
                ob.keyframe_insert("location", frame=ix)
                ob.keyframe_insert("scale", frame=ix)
        key_socket(density.inputs[1], values)


def dem_surface(coll, config, field, ground):
    step, ext = config["stepM"], config["extentM"]
    z = decoded(config["heights"], "<f4").reshape(config["shape"])
    axis = np.arange(-ext, ext + 1, step, dtype=float)
    X, Y = np.meshgrid(axis, axis)
    verts = np.c_[X.ravel(), Y.ravel(), z.ravel()]
    n = len(axis)
    # The instrumented site keeps its engineering elevations. This separate
    # material and mesh only provide a display horizon beyond the field.
    inner = 3200
    keep = (np.abs(X[:-1,:-1] + step/2) >= inner) | (np.abs(Y[:-1,:-1] + step/2) >= inner)
    i = np.arange(n*n).reshape(n,n)[:-1,:-1][keep]
    faces = np.stack([i,i+1,i+n+1,i+n],axis=1)
    def uv_for(values):
        return (np.clip((values + 5600) / 11200, 0, 1) * 255 + .5) / 256

    ob = mesh(coll, "Copernicus DEM · 相对塔基的展示地形", verts.tolist(), faces.tolist(),
              ground, uv_for(verts[faces, :2]))
    ob.data.polygons.foreach_set("use_smooth", np.ones(len(faces), dtype=bool))
    ob["data_source"] = config["source"]
    ob["credits"] = config["license"]

    # Close the distant edge of the documented DEM under atmospheric haze.
    # These outer vertices are decorative and are never used for elevations.
    edge = np.r_[np.arange(n), np.arange(1, n)*n + n-1,
                 (n-1)*n + np.arange(n-2, -1, -1), np.arange(n-2, 0, -1)*n]
    ring = verts[edge]
    strips = [ring]
    for r, drop in ((1.75, 260.), (2.7, 650.)):
        strips.append(np.c_[ring[:, :2] * r, np.full(len(edge), -drop)])
    skirt = np.vstack(strips)
    ix = np.arange(len(edge))
    end = (ix + 1) % len(edge)
    f = np.vstack([np.c_[p + end, p + ix, p + ix + len(edge), p + end + len(edge)] for p in (0, len(edge))])
    mesh(coll, "地平线雾化边界 · 展示", skirt.tolist(), f.tolist(), ground, uv_for(skirt[f, :2]))

    def seam(X, Y, k, j, dist):
        ix = (X + ext) / step
        iy = (Y + ext) / step
        a, b = ix.astype(int), iy.astype(int)
        u, v = ix-a, iy-b
        sampled = ((z[b,a]*(1-u)+z[b,a+1]*u)*(1-v)+(z[b+1,a]*(1-u)+z[b+1,a+1]*u)*v)
        blend = np.clip((dist-1600.)/1450.,0,1)
        blend = blend**2*(3-2*blend)
        return field[j,k]*(1-blend)+sampled*blend

    return seam


def surface(sc, scene, rows, keys, indices, dem=None):
    coll = collection(sc, "02  /  地形与合成云影")
    elev = decoded(scene.data["terrain"], "<f4").reshape(129, 129)
    # Ground attenuation follows the same pair of neighbouring cloud footprints
    # and phase interpolation as the mirror-centre DNI.
    w = 256
    a = np.linspace(-5600, 5600, w)
    x, y = np.meshgrid(a, a)
    tiles = Tiles(w, w, len(keys))

    def shade(cells):
        tau = np.ones_like(x)
        for cx, cy, r, d in cells:
            u = np.clip((1 - np.hypot(x - cx, y - cy) / r) / scene.data.get("edge", 0.32), 0, 1)
            tau *= 1.0 - d * u * u * (3.0 - 2.0 * u)
        return tau

    recorded = scene.data.get("weatherStates")
    shadows = None if recorded else [shade(cells) for cells in scene.data["clouds"]]
    for i, (action, t) in enumerate(keys):
        if recorded:
            (a, b), u = recorded[action]
            trans = shade(a) * (1 - u) + shade(b) * u
        else:
            j = int(np.clip(np.searchsorted(scene.knots, t, side="right") - 1, 0, len(scene.knots) - 2))
            u = np.clip((t - scene.knots[j]) / (scene.knots[j + 1] - scene.knots[j]), 0.0, 1.0)
            trans = shadows[j] * (1 - u) + shadows[j + 1] * u
        tiles.put(i, (0.287 + 0.713 * trans[..., None]) * [0.414, 0.315, 0.211])
    mat = alloy("戈壁 / 云影透射率", (0.42, 0.27, 0.15), 0.0, 1.0, 0.0)
    tree = mat.node_tree
    col = tiles.connect(tree, indices, "逐时刻地表衰减", nearest=False)
    noise = tree.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 96
    noise.inputs["Detail"].default_value = 7
    noise.inputs["Roughness"].default_value = 0.68
    noise.location = (-530, -260)
    mix = tree.nodes.new("ShaderNodeMixRGB")
    mix.blend_type = "MULTIPLY"
    mix.inputs[0].default_value = 0.69
    mix.location = (-75, 140)
    tree.links.new(col, mix.inputs[1])
    tree.links.new(noise.outputs["Fac"], mix.inputs[2])
    bsdf = tree.nodes.get("Principled BSDF")
    tree.links.new(mix.outputs[0], bsdf.inputs["Base Color"])
    if dem is not None:
        coords = tree.nodes.new("ShaderNodeNewGeometry")
        tree.links.new(coords.outputs["Position"], noise.inputs["Vector"])
        noise.inputs["Scale"].default_value = .024
        noise.inputs["Detail"].default_value = 6
        broad = tree.nodes.new("ShaderNodeTexNoise")
        broad.inputs["Scale"].default_value = .0045
        broad.inputs["Detail"].default_value = 2.5
        tree.links.new(coords.outputs["Position"], broad.inputs["Vector"])
        grain = tree.nodes.new("ShaderNodeMixRGB")
        grain.inputs[0].default_value = .61
        tree.links.new(broad.outputs["Fac"], grain.inputs[1])
        tree.links.new(noise.outputs["Fac"], grain.inputs[2])
        stone = tree.nodes.new("ShaderNodeTexNoise")
        stone.inputs["Scale"].default_value = 13.
        stone.inputs["Detail"].default_value = 3.
        tree.links.new(coords.outputs["Position"], stone.inputs["Vector"])
        detail = tree.nodes.new("ShaderNodeMixRGB")
        detail.blend_type = "OVERLAY"
        detail.inputs[0].default_value = .83
        tree.links.new(grain.outputs[0],detail.inputs[1])
        tree.links.new(stone.outputs["Fac"],detail.inputs[2])
        # Object-space grain stays fixed during motion. Sun, cloud factor and
        # the unlit engineering overlays remain independent of this material.
        grit=tree.nodes.new("ShaderNodeValToRGB")
        grit.color_ramp.elements[0].position=.23
        grit.color_ramp.elements[0].color=(.29,.27,.25,1)
        grit.color_ramp.elements[1].position=.76
        grit.color_ramp.elements[1].color=(.92,.94,.97,1)
        mid=grit.color_ramp.elements.new(.47)
        mid.color=(.54,.53,.51,1)
        tree.links.new(detail.outputs[0],grit.inputs["Fac"])
        tree.links.new(grit.outputs["Color"],mix.inputs[2])
        bump=tree.nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value=.44
        bump.inputs["Distance"].default_value=.028
        tree.links.new(stone.outputs["Fac"],bump.inputs["Height"])
        tree.links.new(bump.outputs["Normal"],bsdf.inputs["Normal"])
        camera = tree.nodes.new("ShaderNodeCameraData")
        haze = tree.nodes.new("ShaderNodeMapRange")
        haze.interpolation_type = "SMOOTHERSTEP"
        haze.inputs["From Min"].default_value = 4400
        haze.inputs["From Max"].default_value = 42500
        haze.inputs["To Max"].default_value = .89
        tree.links.new(camera.outputs["View Distance"], haze.inputs["Value"])
        out = tree.nodes.get("Material Output")
        fog = tree.nodes.new("ShaderNodeEmission")
        fog.inputs["Color"].default_value = (.52,.63,.73,1.)
        fog.inputs["Strength"].default_value = .88
        atmo = tree.nodes.new("ShaderNodeMixShader")
        tree.links.new(haze.outputs["Result"], atmo.inputs[0])
        tree.links.new(bsdf.outputs[0], atmo.inputs[1])
        tree.links.new(fog.outputs[0], atmo.inputs[2])
        tree.links.new(atmo.outputs[0], out.inputs["Surface"])
    blend_dem = dem_surface(coll, dem, elev, mat) if dem is not None else None
    outer = np.arange(-3200, 3201, 400) if dem is not None else np.linspace(-5600, 5600, 81)
    coords = np.r_[outer[outer < -1600], np.linspace(-1600, 1600, 129), outer[outer > 1600]]
    X, Y = np.meshgrid(coords, coords)
    dist = np.maximum(np.abs(X), np.abs(Y))
    k = np.clip(np.rint((X + 1600) / 25).astype(int), 0, 128)
    j = np.clip(np.rint((Y + 1600) / 25).astype(int), 0, 128)
    fade = np.clip((dist - 1600) / 900.0, 0.0, 1.0)
    Z = (blend_dem(X,Y,k,j,dist) if blend_dem else
         elev[j, k] * (1 - fade) + fade * (-8.0 + 6 * np.sin(X / 310) + 3 * np.cos(Y / 260)))
    V = np.c_[X.ravel(), Y.ravel(), Z.ravel()]
    stride = len(coords)
    idx = np.arange(len(V)).reshape(stride, stride)[:-1, :-1].ravel()
    faces = np.vstack([np.column_stack([idx,idx+1,idx+stride+1]),
                       np.column_stack([idx,idx+stride+1,idx+stride])])
    uv = ((V[faces, :2] + 5600) / 11200 * (w - 1) + 0.5) / w
    mesh(coll, "基于镜面支点高程的地形", V.tolist(), faces.tolist(), mat, uv)
    if dem is None:
        sand = alloy("戈壁 · 远景", (0.33, 0.241, 0.166), 0.0, 1.0, 0.0)
        mesh(
            coll,
            "广域地面",
            [(-16000, -16000, -36), (16000, -16000, -36), (16000, 16000, -36), (-16000, 16000, -36)],
            [(0, 1, 2, 3)],
            sand,
        )
    pad = alloy("混凝土地坪", (0.32, 0.33, 0.32), 0.0, 0.9)
    pad_radius = assets.tower_envelope()["basePad"]
    cylinder(coll, "塔基坪 · 示意", pad_radius, -3, 0.46, pad, sides=100)
    for r in (19.8, pad_radius - .25):
        ring(coll, "场坪边界", r, 0.51, 0.21, pad)
    for a in range(0, 360, 45):
        tube(coll, "地坪接缝", [polar(a, 15, 0.47), polar(a, pad_radius - .25, 0.47)], 0.043, pad)


def field(sc, scene, rows, keys, indices, geometry):
    coll = collection(sc, "03  /  16 扇区 · 逐镜法向")
    n = len(scene.xyz)
    w = 256
    h = math.ceil(n / w)
    tiles = Tiles(w, h, len(keys))
    lookup = {}
    for v in rows:
        lookup[(v["action"], v["phase"])] = v
    for ix, key in enumerate(keys):
        row = lookup[key]
        f = scene.frame(row["branch"], row["sim_s"])
        strength = f["tau"][:, None]
        tint = np.zeros((w * h, 3), np.float32)
        tint[:n] = np.array([.723, .777, .793]) * (.36 + .64 * strength)
        tint[:n][~f["mask"]] *= .83
        tiles.put(ix, tint.reshape(h, w, 3))
    mat = alloy("镜面 / 逐镜照度与投撤", (0.55, 0.65, 0.79), 0.94, 0.072, 0.0)
    tree = mat.node_tree
    col = tiles.connect(tree, indices, "逐镜透过率 · 停投分开编码")
    p = tree.nodes.get("Principled BSDF")
    tree.links.new(col, p.inputs["Base Color"])
    p.inputs["Emission Strength"].default_value = 0.
    # The opaque backplate keeps mirrors visible when viewed from behind.
    side = tree.nodes.new("ShaderNodeNewGeometry")
    side.location = (-650, -330)
    back = tree.nodes.new("ShaderNodeBsdfPrincipled")
    back.inputs["Base Color"].default_value = (0.135, 0.175, 0.19, 1.0)
    back.inputs["Metallic"].default_value = 0.65
    back.inputs["Roughness"].default_value = 0.38
    back.inputs["Emission Color"].default_value = (0.094, 0.135, 0.18, 1.0)
    back.inputs["Emission Strength"].default_value = 0.
    back.location = (0, -280)
    mix = tree.nodes.new("ShaderNodeMixShader")
    mix.location = (350, 120)
    tree.links.new(side.outputs["Backfacing"], mix.inputs[0])
    tree.links.new(p.outputs[0], mix.inputs[1])
    tree.links.new(back.outputs[0], mix.inputs[2])
    tree.links.new(mix.outputs[0], tree.nodes.get("Material Output").inputs["Surface"])
    materials = fittings.palette(mat)
    index = np.arange(n)
    uv_all = np.column_stack(((index%w+.5)/w,(index//w+.5)/h))
    levels = fittings.assembly(sc,coll,scene,rows,geometry,sc.render.resolution_x,materials,uv_all)
    states = sorted(set(r["action"] for r in rows))
    for j, panel in enumerate(scene.data["panels"]):
        take = np.flatnonzero(scene.sector == j)
        first = states[0]
        verts = vertices(take, geometry[first][0], scene.xyz)
        uv = np.column_stack(((take % w + 0.5) / w, (take // w + 0.5) / h))
        obj3d = mesh(
            coll,
            "定日镜 · " + panel,
            verts.reshape(-1, 3).tolist(),
            np.arange(len(take) * 5).reshape(-1, 5).tolist(),
            mat,
            np.repeat(uv, 5, axis=0),
        )
        obj3d["aps_panel"] = panel
        obj3d["count"] = len(take)
        obj3d.data.attributes.new(name="row_index", type="INT", domain="FACE").data.foreach_set(
            "value", take.astype(np.int32)
        )
        obj3d.data.attributes.new(name="mirror_id", type="INT", domain="FACE").data.foreach_set(
            "value", np.array(scene.data["ids"], np.int32)[take]
        )
        obj3d.data.materials.append(materials[5])
        obj3d.data.polygons.foreach_set("material_index",(levels[take]==2).astype(np.int32))
        fittings.states_on_object(obj3d,states,rows,lambda a: vertices(take,geometry[a][0],scene.xyz),verts)


def tower(sc, scene, rows, keys, indices):
    coll = collection(sc, "04  /  塔体与吸热器")
    rec = scene.data["receiver"]
    low = rec["bottom"]
    high = low + rec["height"]
    R = rec["radius"]
    carbon = alloy("耐候钢", (0.064, 0.091, 0.119), 0.48, 0.33)
    steel = alloy("平台钢梁", (0.231, 0.293, 0.341), 0.58, 0.338)
    rail = alloy("镀锌扶栏", (0.64, 0.64, 0.61), 0.31, 0.37, 0.)
    warm = alloy("示意防护栏", (0.78, 0.363, 0.042), 0.27, 0.36, 0.)
    wrap = alloy("集箱保温包覆", (.561,.593,.596), .61, .289, 0.)
    white = alloy("混凝土塔壁", (0.62, 0.64, 0.612), 0.02, 0.68)
    grey = alloy("检修平台", (0.38, 0.41, 0.42), 0.28, 0.65)
    stripe = alloy("警示橙", (0.88, 0.16, 0.023), 0.21, 0.38)
    light = emission("航标", (0.98, 0.082, 0.021), 3.7)
    assembly = assets.tower_envelope()
    materials = {"grey": grey, "white": white, "steel": steel, "carbon": carbon}
    extra = max(.08, .5 * (assets.manifest()["receiver"]["structureHeightM"] - rec["height"]))
    for offset, group in ((0., "shaft"), (high, "crown")):
        for r, z, t, name, r2 in assembly[group]:
            cylinder(coll, "塔组 · " + str(z + offset), r, z + offset, t + offset, materials[name], r2, 96)
    cylinder(coll, "集箱下支座", 8.91, 189.5, low - extra, steel, R + .52, 96)
    cylinder(coll, "集箱上支座", R + .52, high + extra, high + 2.55, steel, 8.44, 96)
    for j in range(1, 32):
        z = 5 + (167.5 - 5) * j / 32.0
        ring(coll, "施工接缝", 13.605 + (7.54 - 13.6) * j / 32.0, z, 0.029, grey)
    for a in range(0, 360, 45):
        tube(coll, "塔身立缝", [polar(a, 13.61, 5), polar(a, 7.55, 167.5)], 0.033, grey)
    for a in (63, 65, 68, 71, 247, 249, 252, 255):
        tube(
            coll,
            "竖向设施 · 示意",
            [polar(a, 13.92, 5), polar(a, 7.9, 167), polar(a, 8.7, 177), polar(a, 10.24, 184.5)],
            0.15,
            steel,
        )
    levels = assembly["platforms"] + [[high + z, r] for z, r in assembly["upperPlatforms"]]
    for z, r in levels:
        cylinder(coll, "检修平台", r, z, z + 0.28, steel, sides=96)
        ring(coll, "平台端部", r, z + 0.26, 0.068, rail)
        for h in (0.64, 1.31):
            ring(coll, "环形栏杆", r - 0.05, z + h, 0.037, warm)
        for a in range(0, 360, 10):
            tube(
                coll,
                "栏杆立柱",
                [polar(a, r - 0.04, z + 0.22), polar(a, r - 0.04, z + 1.33)],
                0.036,
                warm,
            )
            tube(coll, "斜撑", [polar(a, r - 1.32, z - 1.23), polar(a, r - 0.16, z)], 0.057, steel)
    for a in np.arange(0, 360, 11.25):
        tube(coll, "端部构架", [polar(a, 10.01, 184.8), polar(a + 5, 9.11, 189.35)], 0.083, rail)
        tube(coll, "端部构架", [polar(a, 8.32, high + 2.71), polar(a + 5, 7.6, high + 7.0)], 0.084, steel)
        tube(coll, "保温分区", [polar(a, 8.25, high + 2.82), polar(a, 7.55, high + 7.0)], 0.051, grey)
        # Ribbed skirts and bracing terminate at the header, outside the hot surface.
        tube(coll, "下支座肋板", [polar(a, 9.01, 189.68), polar(a, R+.61, low-extra)], .074, rail)
        tube(coll, "上支座肋板", [polar(a, R+.60, high+extra), polar(a, 8.53, high+2.44)], .074, rail)
    for a in range(0, 360, 90):
        for j in range(5):
            tube(
                coll,
                "避雷塔",
                [polar(a, 8.5, high + 2.7 + j * 2.85), polar(a, 8.5, high + 2.7 + (j + 1) * 2.85)],
                0.095,
                rail if j % 2 == 0 else stripe,
            )
        tube(coll, "示意航标", [polar(a, 8.5, high + 16.9), polar(a, 8.5, high + 17.33)], 0.146, light)
    # The design envelope is 18.690 m, the active height only 15.69 m.
    # Housings and contact details are illustrative, never countable tubes.
    for z,sign in ((low,-1),(high,1)):
        lo,hi=sorted([z,z+sign*extra])
        cylinder(coll,"集箱保温 · 结构段",R+.39,lo,hi,wrap,sides=128)
        for k in (0.,.28,.92):
            ring(coll,"集箱紧固箍",R+.405,z+sign*(.063+k*extra),.047,steel)
        for k in range(16):
            a=k*22.5
            tube(coll,"包覆接缝 · 示意",[polar(a,R+.404,lo),polar(a,R+.404,hi)],.024,carbon)
            tube(coll,"端口支承 · 示意",[polar(a+11.25,R+.18,z+sign*.16),
                 polar(a+11.25,R+.44,z+sign*.51),polar(a+11.25,R+.72,z+sign*1.04),
                 polar(a+11.25,R+.72,z+sign*1.47)],.103,steel)
            tube(coll,"管夹 · 示意",[polar(a+11.25,R+.72,z+sign*1.16),
                                      polar(a+11.25,R+.72,z+sign*1.26)],.142,rail)
    # The 16 UV strips follow north-clockwise screen order. Heights increase
    # upward; no image reader with a top-left origin is involved.
    nz, na = scene.data["grid"]
    tiles = Tiles(na, nz, len(keys))
    lookup = {(v["action"], v["phase"]): v for v in rows}
    palette=json.loads((ROOT/"src/cspaps/data/twin5/scales.json").read_text())
    lut=np.asarray(palette["ramps"]["fd"])
    lo,hi=palette["scales"]["fd"]
    for i, k in enumerate(keys):
        row = lookup[k]
        fd = scene.frame(row["branch"], row["sim_s"])["fd"]
        colors = (
            np.stack([np.interp((fd-lo)/(hi-lo), lut[:, 0], lut[:, j]) for j in (1, 2, 3)], axis=2) / 255.0
        )
        tiles.put(i, color_linear(colors))
    mat = emission(f"入射 FD / {lo}–{hi} kW·m⁻² · 只供编辑预览", (0.54, 0.31, 0.06), 1.)
    tree = mat.node_tree
    col = tiles.connect(tree, indices, "16 屏 FD · 北起顺时针，底部起算")
    tree.links.new(col, tree.nodes.get("Emission").inputs[0])
    # Preserve the editable nearest-cell data atlas, but the V5 beauty render
    # uses physical graphite. Quantitative colour is applied after tone mapping.
    if sc.get("aps_presentation") == "v5":
        mat = alloy("受热面 · 石墨管排示意",(.028,.039,.047),.16,.532,0.)
        tree=mat.node_tree
        coords=tree.nodes.new("ShaderNodeTexCoord")
        size=tree.nodes.new("ShaderNodeVectorMath")
        size.operation="MULTIPLY"
        size.inputs[1].default_value=(17.,17.,.019)
        tree.links.new(coords.outputs["Object"],size.inputs[0])
        grain=tree.nodes.new("ShaderNodeTexNoise")
        grain.inputs["Scale"].default_value=1.
        grain.inputs["Detail"].default_value=1.3
        tree.links.new(size.outputs[0],grain.inputs[0])
        tint=tree.nodes.new("ShaderNodeMixRGB")
        tint.inputs[1].default_value=(.018,.025,.033,1.)
        tint.inputs[2].default_value=(.072,.084,.099,1.)
        tree.links.new(grain.outputs["Fac"],tint.inputs[0])
        graphite=tree.nodes.get("Principled BSDF")
        tree.links.new(tint.outputs[0],graphite.inputs["Base Color"])
        relief=tree.nodes.new("ShaderNodeBump")
        relief.inputs["Distance"].default_value=.009
        relief.inputs["Strength"].default_value=.29
        tree.links.new(grain.outputs["Fac"],relief.inputs["Height"])
        tree.links.new(relief.outputs[0],graphite.inputs["Normal"])
    records = [scene.frame(r["branch"], r["sim_s"])["record"] for r in rows]
    for j, p in enumerate(scene.data["panels"]):
        a = j * 22.5
        v = []
        faces = []
        uv = []
        for i in range(49):
            b = a + 22.5 * i / 48
            v.extend([polar(b, R, low), polar(b, R, high)])
            if i:
                faces.append((2 * i - 2, 2 * i - 1, 2 * i + 1, 2 * i))
                u = b / 360
                u0 = (b - 22.5 / 48) / 360
                uv.extend([(u0, 0.00001), (u0, 0.99999), (u, 0.99999), (u, 0.00001)])
        ob = mesh(coll, "受热面 · " + p, v, faces, mat, uv)
        path = "A" if p in scene.data["paths"]["A"] else "B"
        route = scene.data["paths"][path]
        position = route.index(p)
        branch = int(path == "B")
        ob["path"] = path
        ob["order"] = position + 1
        tube(coll, "屏缝 · " + p, [polar(a, R + 0.043, low), polar(a, R + 0.043, high)], 0.061, carbon)
        ob.pass_index=1
        ob["presentation"]="受热段 15.69 m · 结构另计 · 管排示意，管数和方向待核"
        last = None
        for t, r in enumerate(records, 1):
            temp = r["temp"][branch]
            fields = dict(
                inlet_C=temp[position - 1] if position else 290.0,
                outlet_C=temp[position],
                flow_kg_s=r["flow"][branch],
                factor=r["factor"][j] if r["factor"][j] is not None else -1.0,
            )
            if last == fields:
                continue
            for key, val in fields.items():
                ob[key] = float(val)
                ob.keyframe_insert(data_path='["' + key + '"]', frame=t)
            last = fields


def rays(sc, scene, rows, geometry, config):
    """Sampled incident and reflected centre lines, independent of camera name."""
    coll=collection(sc,"05  /  光路与隐式校验")
    v5=config.get("presentation")=="v5"
    policy=config.get("rays") or dict(incident=False,reflected=not v5,count=0 if v5 else 54,
                                      selected=True,contributors=False,opacity=.48)
    sc["aps_rays"]=json.dumps(policy)
    movers=set(scene.data.get("motion",{}).get("indices",[]))
    sources=movers|{r["focus"] for r in rows}
    trace=[]
    cache={}
    for row in rows:
        key=(row["action"],row["phase"],(row.get("anchor") or {}).get("cell"),row["focus"])
        if key not in cache:
            f=scene.frame(row["branch"],row["sim_s"])
            picked=photography.ray_indices(scene,f,row,policy)
            cache[key]=(picked,f["tau"])
        take,tau=cache[key]
        sources.update(take)
        trace.append((take,tau))
    for k in sorted(sources):
        focus=k==rows[0]["focus"] or k in movers
        for direction in ("reflected","incident"):
            if direction=="incident" and not policy[direction] and not focus:
                continue
            reflected=direction=="reflected"
            ident=str(scene.data["ids"][k])
            title=("反射 · " if reflected else "入射 · ")+ident
            color=(.265,.874,.868) if reflected else (1.,.684,.293)
            m=emission(title,color,1.32)
            tree=m.node_tree
            light=tree.nodes.get("Emission")
            trans=tree.nodes.new("ShaderNodeBsdfTransparent")
            mix=tree.nodes.new("ShaderNodeMixShader")
            mix.inputs[0].default_value=policy["opacity"]*(1 if focus else .45)
            tree.links.new(trans.outputs[0],mix.inputs[1])
            tree.links.new(light.outputs[0],mix.inputs[2])
            tree.links.new(mix.outputs[0],tree.nodes.get("Material Output").inputs["Surface"])
            key_socket(light.inputs["Strength"],[float(tau[k])*1.63 for _,tau in trace])

            def ends(action):
                if reflected:
                    return [scene.xyz[k],geometry[action][1][k]]
                sun=scene.sun_for(action) if hasattr(scene,"sun_for") else scene.sun
                return [scene.xyz[k]+sun*180.,scene.xyz[k]]

            ob=tube(coll,title,ends(rows[0]["action"]),.025 if focus else .016,m)
            ob.visible_shadow=False
            ob.visible_glossy=False
            ob.visible_diffuse=False
            ob["ray_kind"]=direction
            ob["mirror_id"]=ident
            ob["row_index"]=int(k)
            prev_action,prev_hidden=None,None
            for t,(row,(take,_)) in enumerate(zip(rows,trace),1):
                a=row["action"]
                hidden=not (policy[direction] and k in take)
                if hidden!=prev_hidden:
                    ob.hide_render=ob.hide_viewport=hidden
                    ob.keyframe_insert("hide_render",frame=t)
                    ob.keyframe_insert("hide_viewport",frame=t)
                    prev_hidden=hidden
                if a!=prev_action:
                    for j,point in enumerate(ends(a)):
                        tip=ob.data.splines[0].points[j]
                        tip.co=(*point,1)
                        tip.keyframe_insert("co",frame=t)
                    prev_action=a


def receiver_mask(sc):
    """Store an occlusion mask beside each raw frame for the sRGB analysis pass."""
    sc.use_nodes=True
    sc.view_layers[0].use_pass_object_index=True
    tree=sc.node_tree
    tree.nodes.clear()
    source=tree.nodes.new("CompositorNodeRLayers")
    source.location=(-450,90)
    main=tree.nodes.new("CompositorNodeComposite")
    main.location=(20,180)
    tree.links.new(source.outputs["Image"],main.inputs["Image"])
    mask=tree.nodes.new("CompositorNodeOutputFile")
    mask.base_path="//coverage"
    mask.file_slots[0].path="screen-######"
    mask.format.file_format="PNG"
    mask.format.color_mode="BW"
    mask.format.color_depth="8"
    mask.format.compression=11
    mask.location=(20,-20)
    tree.links.new(source.outputs["IndexOB"],mask.inputs[0])


def validate_paths(sc,scene,graph,frame,row):
    policy=json.loads(sc["aps_rays"])
    sun=scene.sun_for(row["action"]) if hasattr(scene,"sun_for") else scene.sun
    sources=photography.ray_indices(scene,frame,row,policy)
    seen=set()
    worst=0.
    worst_reflection=0.
    for item in sc.objects:
        if "ray_kind" not in item:
            continue
        tx=item.evaluated_get(graph)
        k=item["row_index"]
        kind=item["ray_kind"]
        assert tx.hide_render==(k not in sources or not policy[kind])
        if not tx.hide_render:
            seen.add((k,kind))
        segment=tx.data.splines[0].points
        positions=np.asarray([pt.co[:3] for pt in segment])
        xyz=scene.xyz[k]
        goal=frame["aims"][k]
        target=[xyz,goal] if kind=="reflected" else [xyz+sun*180,xyz]
        worst=max(worst,float(np.abs(positions-target).max()))
        if frame["mask"][k]:
            norm=frame["normals"][k]
            reflected=2.*(sun@norm)*norm-sun
            worst_reflection=max(worst_reflection,float(np.abs(unit(goal-xyz)-reflected).max()))
    expected={(k,d) for k in sources for d in ("incident","reflected") if policy[d]}
    if seen!=expected or worst>1.e-4 or worst_reflection>2.e-6:
        raise ArithmeticError(f"光路几何、可见性或反射定律复核失败 {worst} / {worst_reflection}")
    return dict(visibleRays=len(seen),rayErrorM=worst,reflectionError=worst_reflection)



def build(scene, folder, rows, config):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.preferences.filepaths.save_version = 0
    sc = bpy.context.scene
    v5 = config.get("presentation") == "v5"
    recorded = config.get("recording", False)
    sc.name = ("哈密一期 5.0 · 虚拟实时片段" if recorded else
               "哈密一期 APS 5.0 · 封存工程算例" if v5 else "哈密一期 APS 4.0 · 云散之前")
    sc["aps_presentation"] = "v5" if v5 else "v4"
    sc["run_id"] = scene.data["id"]
    sc["sha256"] = scene.signature
    sc["scenario_id"] = scene.data["scenario"]["id"]
    sc["notice"] = scene.data["notice"]
    sc["basis"] = "incident kW/m²"
    dem = None
    if config.get("visual_terrain_sha"):
        raw = (folder / "terrain.json").read_bytes()
        if hashlib.sha256(raw).hexdigest() != config["visual_terrain_sha"]:
            raise ValueError("Blender 的地形文件未通过核对")
        dem = json.loads(raw)
        sc["visual_terrain"] = config["visual_terrain_sha"]
        sc["visual_terrain_license"] = dem["license"]
    sc.render.engine = "CYCLES"
    sc.render.threads_mode = "FIXED"
    sc.render.threads = 2
    sc.cycles.samples = config["samples"]
    sc.cycles.max_bounces = 3 if v5 else 2
    sc.cycles.diffuse_bounces = 1 if v5 else 0
    sc.cycles.glossy_bounces = 2 if v5 else 1
    sc.cycles.transparent_max_bounces = 6
    sc.cycles.use_denoising = True
    sc.cycles.use_adaptive_sampling = False
    sc.cycles.seed = 1529
    sc.cycles.use_animated_seed = False
    sc.render.use_motion_blur = False
    sc.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
    sc.cycles.sample_clamp_direct = 3.2 if v5 else 8.0
    sc.cycles.sample_clamp_indirect = 1.8 if v5 else 4.0
    sc.render.resolution_x = config["width"]
    sc.render.resolution_y = config["width"] * 9 // 16
    sc.render.resolution_percentage = 100
    sc.render.fps = config["fps"]
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_mode = "RGB"
    sc.render.image_settings.compression = 11
    sc.view_settings.view_transform = "AgX"
    sc.view_settings.look = "AgX - Medium High Contrast"
    sc.view_settings.exposure = -0.12 if v5 else -0.24
    sc.frame_start = 1
    sc.frame_end = config["duration"] * config["fps"]
    coll = collection(sc, "00  /  镜头路径 · 可编辑")
    title = ("值班记录" if recorded else "回瞄途中" if scene.data.get("motion") else
             "分秒之间" if scene.data.get("pacing") else "云散之前")
    camera = obj(coll, title + " · 主摄影机", bpy.data.cameras.new("主摄影机"))
    camera.data.clip_start = 0.12
    camera.data.clip_end = 101000 if dem else 37000
    camera.data.sensor_fit = "VERTICAL"
    camera.data.sensor_height = 24.0
    sc.camera = camera
    for i, row in enumerate(rows, 1):
        look_at(camera, row["eye"], row["target"])
        camera.data.lens = 12 / math.tan(math.radians(row["fov"]) / 2)
        camera.keyframe_insert("location", frame=i)
        camera.keyframe_insert("rotation_euler", frame=i)
        camera.data.keyframe_insert("lens", frame=i)
        if i == 1 or row["shot"] != rows[i - 2]["shot"] or row["branch"] != rows[i - 2]["branch"]:
            sc.timeline_markers.new(
                row["branch"] + " · CAM " + str(row["camera"]) + " · " + str(row["sim_s"]) + "s", frame=i
            )
    keys = []
    mapping = {}
    indices = []
    for r in rows:
        k = (r["action"], float(min(scene.knots[-1], max(scene.knots[0], r["phase"]))))
        if k not in mapping:
            mapping[k] = len(keys)
            keys.append(k)
        indices.append(mapping[k])
        r["phase"] = k[1]
    sc["texture_columns"] = len(keys)
    print("Rendering states", len(keys), "frames", len(rows), flush=True)
    ensure_capacity(folder, 4.0)
    geometry = {k: norm(scene, k) for k in set(r["action"] for r in rows)}
    sky(sc, scene, synthetic_ridges=dem is None, live_rows=rows if recorded else None)
    print("sky", flush=True)
    if not v5 or config.get("volume",False):
        cloud_volume(sc, scene, rows)
    surface(sc, scene, rows, keys, indices, dem)
    print("terrain", flush=True)
    field(sc, scene, rows, keys, indices, geometry)
    print("mirrors", flush=True)
    tower(sc, scene, rows, keys, indices)
    print("tower", flush=True)
    rays(sc, scene, rows, geometry, config)
    print("rays", flush=True)
    if v5:
        receiver_mask(sc)
        sc.render.filepath="//renders/"
        sc["aps_layers"]=json.dumps({k:config.get(k) for k in ("layer","saltPaths","rays")})
        sc.frame_end=len(rows)
    for action in bpy.data.actions:
        # Blender 4.5 co-locates an object's visibility and the coordinates
        # on its Curve data in different slots. action.fcurves only sees
        # the first one. Other slots must also hold each sampled state.
        for layer in action.layers:
            for strip in layer.strips:
                for bag in strip.channelbags:
                    for fc in bag.fcurves:
                        for pt in fc.keyframe_points:
                            pt.interpolation = "CONSTANT"
    notes = bpy.data.texts.new("说明 · 哈密一期 APS")
    notes.write(
        scene.data["notice"]
        + "\n运行编号 "
        + scene.data["id"]
        + "\n"
        + scene.signature
        + "\n使用结果里的镜位和光斑，额外瞄准误差为 0。"
        + (
            "来自虚拟值班台的逐秒采样，摄像机走自己的帧率。片段内没有外插补值。"
            if recorded else "E1 改瞄镜以模拟法向转动采样复算，停投仍按端点切换。"
            if scene.data.get("motion")
            else "几何更新按已生效的动作端点切换，未模拟扫掠。"
        )
        + "\n停投水平姿态、塔体外观、分片、管排、立柱、地形与云高为示意。工程热图为显示变换后的独立图层。"
        + ("\n采样时钟、会话和原帧号见 frames.csv。" if recorded else
           "\n主片之外的帧为同步对照分支。分批取原时机，改瞄轨迹取到位切换，其他取原方案。对应关系见 frames.csv。")
        + "\n主相机及姿态已逐帧写入，不需要外部脚本。镜面材质与入射图可在着色器节点中修改。"
    )
    bpy.data.texts.new("帧时钟 · JSON").write(json.dumps(rows, ensure_ascii=False))
    sc.frame_set(1)
    for area in bpy.context.screen.areas if bpy.context.screen else []:
        if area.type == "VIEW_3D":
            area.spaces.active.region_3d.view_perspective = "CAMERA"
            area.spaces.active.overlay.show_overlays = False
            area.spaces.active.clip_end = 24000
    bpy.ops.wm.save_as_mainfile(filepath=str(folder / "editable.blend"), compress=True)


def validate(sc, scene, rows, folder=None):
    if (
        sc["run_id"] != scene.data["id"]
        or sc["sha256"] != scene.signature
        or sc["scenario_id"] != scene.data["scenario"]["id"]
    ):
        raise ValueError("Blender 运行编号或限值不匹配")
    assert sc["aps_location_sha"] == assets.location_digest(scene.data["ids"],scene.xyz)
    assert sc["aps_asset_sha"] == assets.manifest()["assetSha"]
    blocks = [o for o in sc.objects if "aps_panel" in o]
    assert len(blocks) == 16 and sum(b["count"] for b in blocks) == len(scene.xyz)
    assert len([im for im in bpy.data.images if im.packed_file]) >= 4
    indices = {0, len(rows) - 1}
    indices.update(i for i, row in enumerate(rows) if i and rows[i - 1]["action"] != row["action"])
    indices.update(i for i,row in enumerate(rows) if i and (row["shot"]!=rows[i-1]["shot"] or
                                                row["branch"]!=rows[i-1]["branch"]))
    indices.update(max(i - 1, 0) for i in list(indices))
    stats = []
    movers = set(scene.data.get("motion", {}).get("indices", []))
    rays = {
        o["row_index"]: o
        for o in sc.objects
        if o.type == "CURVE" and o.get("ray_kind")=="reflected" and o["row_index"] in movers
    }
    if set(rays) != movers:
        raise ValueError("改瞄光路缺失")
    if movers:
        indices.update(range(len(rows)))
    for ix in sorted(indices):
        r = rows[ix]
        sc.frame_set(ix + 1)
        f = scene.frame(r["branch"], r["sim_s"])
        assert r["action"] == f["record"]["action"] and r["online"] == int(f["mask"].sum())
        graph = bpy.context.evaluated_depsgraph_get()
        err = 0.0
        for block in blocks:
            b = block.evaluated_get(graph)
            n = b["count"]
            out = np.empty(3 * n, np.float32)
            b.data.polygons.foreach_get("normal", out)
            idx = np.empty(n, np.int32)
            b.data.attributes["row_index"].data.foreach_get("value", idx)
            err = max(err, float(np.abs(out.reshape(-1, 3) - f["normals"][idx]).max()))
            obj = bpy.data.objects["受热面 · " + block["aps_panel"]]
            branch = int(obj["path"] == "B")
            assert abs(obj["outlet_C"] - f["record"]["temp"][branch][obj["order"] - 1]) < 0.00012
        if err > 1.0e-4:
            raise ArithmeticError(f"镜面法向不符 {err}")
        sample = dict(
            frame=ix + 1, t=r["sim_s"], online=r["online"], normal_error=err, branch=r["branch"]
        )
        visible_error,levels=fittings.detail_check(sc,scene,graph,f,ix==0)
        position_error,normal_world=fittings.checked_positions(sc,scene,blocks,graph,f,levels,
                       folder/"blender-layout.csv" if folder and ix==0 else None)
        assert np.all(levels[[row["focus"] for row in rows]]==2)
        sample.update(geometry_error_m=visible_error,position_error_m=position_error,
                      normal_world_error=normal_world,locationSha=sc["aps_location_sha"],
                      levels=list(sc["aps_detail_counts"]),asset=sc["aps_asset_sha"],camera=r["camera"])
        sample.update(validate_paths(sc,scene,graph,f,r))
        camera = sc.camera.evaluated_get(graph)
        from mathutils import Vector
        v = np.asarray(camera.matrix_world.to_quaternion() @ Vector((0.,0.,-1.)))
        look = unit(np.asarray(r["target"])-r["eye"])
        focal = 12./math.tan(.5*math.radians(r["fov"]))
        if (np.max(np.abs(v-look))>1.e-5 or abs(camera.data.lens-focal)>1.e-4
                or np.max(np.abs(np.asarray(camera.matrix_world.translation)-r["eye"]))>5.e-4):
            raise ArithmeticError("影片相机与帧时钟不匹配")
        if "sample_seq" in r:
            light = bpy.data.objects["太阳 · 采样几何"].evaluated_get(graph)
            from mathutils import Vector
            solar = np.asarray(light.matrix_world.to_quaternion() @ Vector((0.0, 0.0, 1.0)))
            error = float(np.max(np.abs(solar - scene.sun_for(f["record"]["action"]))))
            energy = 4.3 * scene.dni_for(f["record"]["action"]) / 800.
            if error > 1.e-5 or abs(light.data.energy - energy) > 1.e-5:
                raise ValueError("重开的 Blender 太阳采样与原帧不一致")
            sample.update(sample_seq=r["sample_seq"], sample_id=r["sample_id"], sun_error=error)
        if movers:
            tip_error = max(
                float(
                    np.max(
                        np.abs(
                            np.array(o.evaluated_get(graph).data.splines[0].points[1].co[:3])
                            - f["aims"][k]
                        )
                    )
                )
                for k, o in rays.items()
            )
            if tip_error > 2.0e-5:
                raise ValueError(f"轨迹光路终点与光学计算不一致 {tip_error}")
            sample["tip_error_m"] = tip_error
            if "center_xyz" in r:
                from bpy_extras.object_utils import world_to_camera_view
                from mathutils import Vector

                x, y, _ = world_to_camera_view(sc, sc.camera, Vector(r["center_xyz"]))
                sample.update(camera_x=x, camera_y=1 - y)
        stats.append(sample)
    return stats


def execute():
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=["build", "verify", "render"])
    ap.add_argument("folder", type=Path)
    ap.add_argument("--index", type=int, default=0)
    ap.add_argument("--list", default="")
    ap.add_argument("--preview", type=int)
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()
    limit("render" if args.task == "render" else "video", args.index)
    folder = args.folder.resolve()
    data = json.loads((folder / "task.json").read_text())
    reader = read_capture if data.get("recording") else load_scene
    scene = reader(data["root"], data["id"], data["sha"])
    rows = json.loads((folder / "clock.json").read_text())
    if args.task == "build":
        build(scene, folder, rows, data)
        return
    bpy.ops.wm.open_mainfile(filepath=str(folder / "editable.blend"))
    sc = bpy.context.scene
    if args.task == "verify":
        result = validate(sc, scene, rows, folder)
        (folder / "blender_check.json").write_text(json.dumps(result, indent=2))
        print("Verified", len(result), max(x["normal_error"] for x in result), flush=True)
        return
    if sc["run_id"] != scene.data["id"] or sc["sha256"] != scene.signature:
        raise ValueError("镜头关联错误")
    if not args.cpu:
        pref = bpy.context.preferences.addons["cycles"].preferences
        for kind in ("OPTIX", "CUDA"):
            try:
                pref.compute_device_type = kind
                pref.refresh_devices()
                devices = [d for d in pref.devices if d.type == kind]
                if not devices:
                    continue
                for d in pref.devices:
                    d.use = d == devices[0]
                sc.cycles.device = "GPU"
                if kind == "OPTIX":
                    sc.cycles.denoiser = "OPTIX"
                print("Device", kind, devices[0].name, flush=True)
                break
            except Exception:
                continue
        else:
            raise RuntimeError("未找到已分配的 GPU")
    else:
        sc.cycles.device = "CPU"
    print("APS_DEVICE", bpy.app.version_string, kind if not args.cpu else "CPU",
          sc.cycles.denoiser, sc.view_settings.view_transform, sc.view_settings.exposure, flush=True)
    sc.render.threads_mode = "FIXED"
    sc.render.threads = 2
    sc.render.use_persistent_data = True
    if args.preview:
        sc.render.resolution_x = args.preview
        sc.render.resolution_y = args.preview * 9 // 16
        sc.cycles.samples = min(8, data["samples"])
    target = folder / ("preview" if args.preview else "raw")
    target.mkdir(exist_ok=True)
    origin = None
    if sc.get("aps_presentation") == "v5" and not args.preview:
        origin = json.loads((folder / "request.json").read_text())["seal"]
    seq = (folder / args.list).read_text().split(",")
    for item in seq:
        if not item.strip():
            continue
        if (folder / ".pause").exists():
            break
        ensure_capacity(target, 1.0)
        frame = int(item)
        file = target / f"{frame:06}.png"
        if not args.preview and file.exists():
            continue
        sc.frame_set(frame)
        t = time.monotonic()
        sc.render.filepath = str(file.with_suffix(".partial.png"))
        bpy.ops.render.render(write_still=True)
        Path(sc.render.filepath).replace(file)
        if origin is not None:
            seal = target / f"{frame:06}.sha256"
            part = seal.with_suffix(".tmp")
            part.write_text(assets.frame_seal(folder, frame, origin), encoding="ascii")
            part.replace(seal)
        print(f"APS_FRAME {frame} {time.monotonic() - t:.3f}", flush=True)


if __name__ == "__main__":
    execute()
