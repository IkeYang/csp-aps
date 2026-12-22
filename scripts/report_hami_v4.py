"""Rebuild internal acceptance book and interactive offline index using the frozen release files."""

from __future__ import annotations

import argparse
import base64
import io
import math
import xml.etree.ElementTree as ET
from functools import lru_cache
from html import escape
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import numpy as np
import pandas as pd
from package_hami_v4 import DST, SPEC, V3, VALID, checksum, need, pin, table
from PIL import Image, ImageDraw

from cspaps.hami_v4.exchange import load_scene
from cspaps.hami_v4.refine import reviewed
from cspaps.hami_v4.resources import limit
from cspaps.hami_v4.spec import NOTE, OUT, VERSION, read, source_hash, write

AUD = OUT / "audits" / SPEC["audit"]
SCOPE = OUT / "scope" / SPEC["scope"]
SENS = OUT / "sensitivity" / SPEC["sensitivity"]
INDEP = VALID / "independent"


def f(v, n=3, plus=False):
    if v is None or pd.isna(v):
        return "—"
    return format(v, ("+" if plus else "") + ",." + str(n) + "f")


def fmt_time(t):
    return str(t).split("T")[-1][:8]


def esc(x):
    return escape(str(x))


def image_data(img, fmt="JPEG", **kwargs):
    stream = io.BytesIO()
    img.save(stream, format=fmt, **kwargs)
    return f"data:image/{fmt.lower()};base64," + base64.b64encode(stream.getvalue()).decode()


@lru_cache(maxsize=40)
def asset(name, width=1350):
    img = Image.open(VALID / name).convert("RGB")
    if img.width > width:
        img = img.resize((width, round(width * img.height / img.width)), Image.Resampling.LANCZOS)
    return image_data(img, quality=93, subsampling=0, optimize=True)


def image(name, cls="", width=1350, alt="场景记录"):
    return f'<img alt="{esc(alt)}" class="{cls}" src="{asset(name, width)}">'


def get_counts(path):
    body = ET.parse(path)
    return {
        k: sum(int(r.attrib.get(k, 0)) for r in body.iter("testsuite"))
        for k in ("tests", "errors", "skipped", "failures")
    }


def reference_set(draft):
    keys = pin()
    more = read(SCOPE / "index.json") | read(SCOPE / "margin.json")
    keys.update({k: v for k, v in more.items() if v not in keys.values()})
    return keys


def verify_video(name, status, frames, probes, blender, ui):
    """Bind the on-disk video, full decode and browser jump to one numbered frame."""
    data = read(VALID / "films" / f"{name}.json")
    need(
        data["id"] == status["id"] == ui["film"]
        and data["run"] == status["run"] == ui["code"] == ui["jump"]["run"]
        and data["sha"] == status["sha"] == ui["signature"]
        and data["clock"] == status["clock_sha256"]
        and data["frames"] == len(frames)
        and data["verified"] == len(blender)
        and data["thermal_max_error"] < 1e-7
        and ui["ready"] >= 2 and not ui["errors"] and not ui["failure"],
        name + " 成片、场景与浏览器证据错配",
    )
    for cut in ("engineering", "show"):
        evidence = data[cut]
        need(
            evidence["sha"] == status["files"][cut + ".mp4"]
            and evidence["decoded"] == probes[cut]["count"] == status["fps"] * status["duration"]
            and evidence["width"] == ui["w"] == status["width"]
            and evidence["height"] == ui["h"]
            and evidence["codec"] == "h264" and evidence["audio"] == "aac",
            name + " 解码证据错配 " + cut,
        )
    n = math.floor(ui["second"] * status["fps"]) + 1
    target = frames[n - 1]
    jump = ui["jump"]
    query = parse_qs(urlsplit(ui["frame_link"]).query)
    ref = target.get("reference")
    need(
        query == dict(run=[status["run"]], clip=[status["id"]], view=["movie"], frame=[str(n)])
        and target["video_frame"] == n
        and jump["time"] == target["sim_s"] and jump["plan"] == target["plan"]
        and jump["action"] == target["action"] and jump["count"] == target["online"]
        and jump["branch"] == target["branch"] and jump["dual"] == bool(ref)
        and jump["ref"] == (frames[ref - 1]["action"] if ref else None)
        and math.dist(jump["eye"], target["eye"]) < 1e-6,
        name + " 影片跳转未还原对应时刻、镜单与机位",
    )
    if name == "M":
        need(
            data["frame"] == n and data["verified"] == len(frames)
            and data["spot_s"] == jump["time"] and data["tip_m"] < 1e-4 and data["projection_px"] < .02,
            "M 的回瞄帧与逐帧校验不符",
        )
    return dict(decoded=data, jump=jump, frame_link=ui["frame_link"], video_frame=n)


class Study:
    def __init__(self, draft):
        self.draft = draft
        self.ids = reference_set(draft)
        self.runs = {}
        self.reviews = {}
        self.failed = {}
        self.summary = []
        self.sources = []
        self.speed = {}
        self.days = {k: read(OUT / "days" / v / "result.json") for k, v in SPEC["days"].items()}
        self.pair = None if draft else read(VALID / "dense/paired.json")
        self.independent = read(INDEP / "checks.json")
        self.formula = pd.read_csv(V3 / "formula_checks.csv")
        self.grid = pd.read_csv(INDEP / "static_checks.csv")
        self.same = pd.read_csv(INDEP / "same_cell.csv")
        self.four = pd.read_csv(INDEP / "same_cell_112.csv")
        self.source = pd.read_csv(INDEP / "hotspot_sectors.csv")
        self.sens = pd.read_csv(SENS / "results.csv")
        self.prefix = read(VALID / "prefix/result.json")
        self.conv = read(VALID / "prefix/convergence.json")
        self.cont = read(VALID / "prefix/boundary.json")
        self.extra = read(VALID / "substeps/result.json")
        for path, h in {
            "prefix/withdrawal-order.csv": self.prefix["order"],
            "prefix/samples.csv": self.prefix["samples"],
            "prefix/convergence.csv": self.conv["file"],
            "substeps/samples.csv": self.extra["file"],
            **{"prefix/" + k: v for k, v in self.cont["files"].items()},
        }.items():
            need(h == checksum(VALID / path), path + " 摘要")
        need(
            all(v["prior"] == v["substeps"] for v in self.extra["stats"].values()),
            "附加加密结果不一致，请更新评审判断",
        )
        self.fails = read(AUD / "checks.json")
        self.scope = pd.read_csv(SCOPE / "results.csv")
        self.direct = pd.concat(
            [pd.read_csv(x) for x in (AUD / "direct.csv", SCOPE / "direct.csv", SCOPE / "margin_direct.csv")]
        )
        self.tests = get_counts(VALID / "project-junit.xml")
        self.units = get_counts(VALID / "v4.xml")
        self.browser = read(VALID / "browser.json")
        need(
            self.tests["failures"] == self.tests["errors"] == self.tests["skipped"] == 0
            and self.units["failures"] == self.units["errors"] == self.units["skipped"] == 0,
            "回归",
        )
        need(not self.browser["errors"] and self.browser["checks"][-1]["test"] == "浏览器验收通过", "浏览器")
        need(all(self.fails.values()) and self.formula.ok.all(), "验证项")
        for key, id_ in self.ids.items():
            src = OUT / "runs" / id_
            if key.startswith("F-"):
                data = read(src / "failure.json")
                need(id_ == data["id"] and not (src / "manifest.json").exists(), key)
                self.failed[key] = data
                continue
            meta = read(src / "manifest.json")
            need(meta["id"] == id_ and meta["version"] == VERSION and meta["origin"] == "V4", key)
            if not draft:
                for name, val in meta["files"].items():
                    need(checksum(src / name) == val, f"{key}/{name}")
            check = reviewed(meta)
            need(check is not None, key + " 加密记录")
            self.runs[key] = meta
            self.reviews[key] = check
            for row in check["outcomes"]:
                self.summary.append(dict(case=key, **row))
            decisions = pd.read_csv(src / "decisions.csv")
            aps = decisions.loc[decisions.branch == "aps"].get("cpu_wall_s", pd.Series(dtype=float)).dropna()
            self.speed[key] = dict(total_s=meta["elapsed"], round_max=float(aps.max()) if len(aps) else None, round_count=len(aps))
            self.sources.append(
                dict(
                    name=key,
                    id=id_,
                    source=meta["source_hash"],
                    scene=meta["files"]["scene.json"],
                    review=check["seal"],
                    scenario=meta["scenario_id"],
                    input=meta["input_id"],
                    manifest=checksum(src / "manifest.json"),
                    cfg=meta["config_digest"],
                )
            )
        self.ext=dict(
            motion=read(VALID / "slew" / self.ids["M"] / "checked.json"),
            execution=read(VALID / "execution/checked.json"),
            sampler=read(VALID / "sampler/checked.json"),
            legacy=read(VALID / "legacy/checked.json"),
            pace={k:read(VALID / "paced" / k / "checked.json") for k in ("G","B","combined")},
        )
        for key,feature,parent in (("M","motion","combined"),("T","pacing","G")):
            item = self.runs[key][feature]
            need(item["source"]==self.ids[parent] and item["source_sha"]==self.runs[parent]["files"]["scene.json"], "派生场景原始记录不同")
        need(self.ext["motion"]["scene_sha"] == self.runs["M"]["files"]["scene.json"], "轨迹场景错配")
        need(self.ext["sampler"]["ids"] == SPEC["sampler"], "泵试验错配")
        for item, folder in (("motion",VALID/"slew"/self.ids["M"]),("sampler", VALID/"sampler"),("legacy", VALID/"legacy")):
            for file, sig in self.ext[item]["files"].items():
                need(checksum(folder/file) == sig, item+"独立验证缺失 "+file)
        for code in ["execution","paced","slew/"+self.ids["M"]]:
            ui = read(VALID/code/"browser/results.json")
            need(not ui["errors"] and ui["checks"], "分批与轨迹 UI 错误")
        self.fixed = read(VALID / "afd-batch/fixed.json")
        self.sweep = read(VALID / "afd-batch/sweep.json")
        self.afdcheck = read(VALID / "afd-batch/checked.json")
        need(
            self.afdcheck["ids"] == SPEC["batches"]
            and self.afdcheck["grid_sha"] == checksum(VALID / "afd-batch/grids.csv"),
            "批次网格记录",
        )
        from cspaps.hami_v4.batch import load_batch

        for tag, group in [("fixed", self.fixed), ("sweep", self.sweep)]:
            need(group == load_batch(SPEC["batches"][tag]), "批次数据")
            for row in group["rows"]:
                file = OUT / "runs" / row["run_id"]
                need(checksum(file / "scene.json") == row["scene_sha"], "批次回放校验")
                need(reviewed(read(file / "manifest.json"))["seal"] == row["refinement_seal"], "批次复核校验")
        self.films = {}
        for name, fid in SPEC["films"].items():
            folder = OUT / "films" / self.ids[name] / fid
            status = read(folder / "status.json")
            if draft and (status["status"] != "完成" or not (VALID / f"film-ui-{name}.json").exists()):
                continue
            task = read(folder / "task.json")
            frames = read(folder / "clock.json")
            probes = read(folder / "probe.json")
            ui = read(VALID / f"film-ui-{name}.json")
            need(
                not ui["failure"] and ui["duration"] == status["duration"] and self.ids[name] in ui["src"],
                name + " 播放",
            )
            need(
                status["status"] == "完成" and status["sha"] == self.runs[name]["files"]["scene.json"],
                name + " 成片",
            )
            need(all(checksum(folder / p) == v for p, v in status["files"].items()), name + " 媒体摘要")
            need(
                status["clock_sha256"] == checksum(folder / "clock.json")
                and all(t["sha"] == status["sha"] for t in frames),
                name + " 时钟",
            )
            probe = read(folder / "blender_check.json")
            need(all(abs(r["normal_error"]) < 1e-4 for r in probe), name + " 朝向")
            self.films[name] = dict(
                **verify_video(name, status, frames, probes, probe, ui),
                id=fid,
                frames=len(frames),
                video_frames=probes["engineering"]["count"],
                scene=status["sha"],
                run=status["run"],
                width=task["width"],
                spp=task["samples"],
                seconds=status["duration"],
                clock=status["clock_sha256"],
                files=status["files"],
                check=len(probe),
                max_normal_error=max(r["normal_error"] for r in probe),
            )
        self.offline = {}
        if not draft:
            need(
                self.pair["base"]["id"] == SPEC["days"]["base"]
                and self.pair["buffer"]["id"] == SPEC["days"]["buffer"],
                "日计划",
            )
            installed = get_counts(VALID / "install/offline-pytest.xml")
            need(installed == self.units, "安装包与项目 V4 专项结果不同")
            for key in ["B", "G", "T", "M"]:
                chip = read(VALID / "install" / f"zip-{key}.json")
                need(
                    chip["reference"] == self.ids[key] and chip["replay"] != self.ids[key]
                    and chip["reference_sha"] == self.runs[key]["files"]["scene.json"]
                    and chip["refinement"]["reference_seal"] == self.reviews[key]["seal"]
                    and chip["refinement"]["stats"] == self.reviews[key]["stats"]
                    and chip["refinement"]["records"] == len(self.reviews[key]["records"])
                    and set(chip["tracks"]) == set(self.runs[key]["summary"]) and chip["mirrors"] == 14500,
                    key + " 离线复算",
                )
                self.offline[key] = {k: chip[k] for k in (
                    "reference", "replay", "reference_sha", "replay_sha", "refinement", "canonical_sha256"
                )}
            for key in ("M", "T"):
                kit = read(VALID / "install/studio" / f"film-ui-{key}.json")
                need(
                    kit["jump"] == self.films[key]["jump"] and kit["film"] == self.films[key]["id"]
                    and not kit["errors"] and kit["signature"] == self.films[key]["scene"],
                    key + " 交付包影片跳转",
                )
            video = read(VALID / "install/zip-film.json")
            check = read(VALID / "install/zip-film-probe.json")
            need(
                video["status"] == "完成" and video["run"] == self.offline["G"]["replay"]
                and video["sha"] == self.offline["G"]["replay_sha"]
                and all(check[k]["count"] == 24 and check[k]["width"] == 640 for k in ("engineering", "show")),
                "离线渲染环境复验",
            )
        self.control = load_scene(OUT / "runs" / self.ids["B"], self.ids["B"])
        self.g = load_scene(OUT / "runs" / self.ids["G"], self.ids["G"])
        self.stat = self.control.data["static"]
        self.bgrid = self.independent["spot"]
        need(self.control.data["static"]["plan_id"] == self.g.data["static"]["plan_id"], "静态起点")
        self.long = pd.read_csv(OUT / "runs" / self.ids["B"] / "timeline.csv")
        self.wide = pd.read_csv(OUT / "runs" / self.ids["W-guard"] / "timeline.csv")
        self.gphoto = "movieg" if (VALID / "movieg/show-15.jpg").exists() else "movie"

    def s(self, k, m="aps"):
        return self.runs[k]["summary"][m]

    def u(self, k, m="aps"):
        return self.reviews[k]["stats"][m]

    def cell(self, key, mode="hold"):
        return self.four[(self.four.name == key) & (self.four.branch == mode)].iloc[0]

    def aps_result(self, k):
        return next(row for row in self.reviews[k]["outcomes"] if row["branch"] == "aps")

    def cost(self, k):
        return self.aps_result(k)["gain_mwh_th"]

    def film(self, t, cut="show", name="G"):
        return f"{dict(A='moviea', B='movie', G=self.gphoto)[name]}/{cut}-{t}.jpg"

    def export(self, folder):
        info = dict(
            version=VERSION,
            notice=NOTE,
            base=SPEC["reference"],
            source=source_hash(),
            experiments=self.sources,
            rejected=self.failed,
            days=self.pair,
            films=self.films,
            timing=self.speed,
            validation=dict(
                project=self.tests,
                offline=self.offline,
                v4=self.units,
                browser=len(self.browser["checks"]),
                audit=self.fails,
                direct=self.direct.shape[0],
                independent=self.independent["maximum"],
            ),
            batch=SPEC,
            extended=self.ext,
            afd_checks=self.afdcheck,
            prefix=self.prefix,
            boundary=self.cont,
            convergence=self.conv,
            substeps=self.extra,
            review_rows=len(self.summary),
            refinement_rows=sum(len(v["records"]) for v in self.reviews.values()),
            configuration="确定性数值模型，无随机抽样调度。单屏等效盐量、分路流量、泵响应、延迟为仿真假设。",
        )
        table(folder / "reviewed.csv", self.summary)
        info["results_sha256"] = checksum(folder / "reviewed.csv")
        write(folder / "release.json", info)
        return info


def fieldplot(study):
    sc = study.control
    view = sc.frame("aps", 75)
    base = view["mask"]
    after = sc.frame("aps", 83)["mask"]
    xy = sc.xyz[:, :2]
    w, h = 1440, 1120
    bounds = (np.min(xy, axis=0) + np.max(xy, axis=0)) / 2
    scale = min((w - 52) / np.ptp(xy[:, 0]), (h - 50) / np.ptp(xy[:, 1]))
    px = (xy - bounds) * [scale, -scale] + [w / 2, h / 2]
    center = (-bounds) * [scale, -scale] + [w / 2, h / 2]
    canvas = Image.new("RGB", (w, h), "#071f31")
    g = ImageDraw.Draw(canvas)
    cx, cy = center
    for radius in (250, 500, 750, 1000, 1250):
        r = radius * scale
        g.ellipse([cx - r, cy - r, cx + r, cy + r], outline="#1c4051", width=2)
    for angle in range(16):
        t = angle * math.pi / 8
        g.line([cx, cy, cx + 1500 * np.sin(t), cy - 1500 * np.cos(t)], fill="#204456", width=2)
    for (x, y), sec, active in zip(px, sc.sector, base):
        fill = "#37d8c6" if sec == 0 and active else "#88acbe" if active else "#335264"
        g.ellipse((x - 2.45, y - 2.45, x + 2.45, y + 2.45), fill)
    for x, y in px[base & ~after]:
        g.ellipse((x - 4, y - 4, x + 4, y + 4), "#ffb255")
    g.polygon([(cx, cy - 24), (cx + 18, cy + 17), (cx, cy + 10), (cx - 18, cy + 17)], "#fcf7e8")
    g.line((62, h - 61, 62 + 250 * scale, h - 61), fill="#dbe9ee", width=6)
    return image_data(canvas, quality=95, subsampling=0)


def heat_strip(study, mode, t, margin=False):
    frame = study.control.frame(mode, t)
    q = frame["fd"]
    if margin:
        v = 0.95 * frame["L"] - q
        stops = [-8, 0, 20, 80, 250, 650, 950]
        palette = ["#b3322b", "#f4814e", "#ffcb75", "#4caeb9", "#155570", "#0a304c", "#071f31"]
    else:
        v = q
        stops = [0, 80, 250, 450, 700, 860, 945]
        palette = ["#071f31", "#0b3854", "#176b85", "#20afb0", "#b1d976", "#ffbf5b", "#e95730"]
    colors = np.array([list(bytes.fromhex(c[1:])) for c in palette])
    im = np.uint8(np.stack([np.interp(v, stops, c) for c in colors.T], axis=-1))
    img = Image.fromarray(np.ascontiguousarray(im[::-1])).resize((1536, 384), Image.Resampling.NEAREST)
    draw = ImageDraw.Draw(img)
    for j in range(1, 16):
        draw.line((96 * j, 0, 96 * j, 384), fill="#a6c1ca", width=1)
    target = study.bgrid
    x = target["az_deg"] / 360 * 1536
    rec = study.control.data["receiver"]
    y = 384 * (1 - (target["z_m"] - rec["bottom"]) / rec["height"])
    draw.ellipse([x - 15, y - 15, x + 15, y + 15], outline="#09192a", width=7)
    draw.ellipse([x - 15, y - 15, x + 15, y + 15], outline="white", width=4)
    return image_data(img, "PNG")


CSS = """
*{box-sizing:border-box}
:root{--ink:#0e2b3b;--sub:#456071;--teal:#007f78;--line:#cadae1;--rust:#b74528;--bg:#f7fafb;--mono:'DejaVu Sans Mono',monospace}
body{margin:0;background:#d8e1e6;color:var(--ink);font:19px/1.55 'Noto Sans CJK SC',sans-serif;font-variant-numeric:tabular-nums}
article{width:1440px;height:810px;padding:42px 62px 38px;background:var(--bg);position:relative;margin:28px auto;break-after:page;box-shadow:0 6px 20px #16334523;isolation:isolate}
article:last-child{break-after:auto}
@media screen and (max-width:1510px){.nav{display:none}}
@media screen and (max-width:1450px){article{zoom:var(--zoom,1)}}
article.dark{color:var(--ink);--ink:#f4fafc;--sub:#bbd2de;--line:#335366;--teal:#5be0c9;--rust:#ffaf7b;--bg:#092539}
b,strong{font-weight:700}em{color:var(--teal);font-style:normal;font-weight:700}
header,footer,.row,.legend,.line,.strip-labels{display:flex;align-items:center;justify-content:space-between}
header{font-size:15px;letter-spacing:.08em;height:24px;color:var(--sub)}
.brand{display:inline-flex;gap:14px;align-items:center;font:700 17px/1 var(--mono);letter-spacing:.08em;color:var(--ink)}
.mark{width:25px;height:25px;border-radius:50%;display:inline-block;border:6px solid var(--teal);border-right-color:#efad4c;transform:rotate(-45deg)}
h1,h2,h3,p{margin:0}
h1{font-size:54px;line-height:1.25;letter-spacing:-1px}
h2{font-size:39px;line-height:1.35;letter-spacing:-.015em;margin:21px 0 5px}
h3{font-size:22px;line-height:1.45;margin-bottom:9px}
.lead{color:var(--sub);font-size:19px;line-height:1.52;max-width:1320px}
footer{font-size:14px;line-height:20px;letter-spacing:.01em;color:var(--sub);border-top:1px solid var(--line);position:absolute;left:62px;right:62px;bottom:22px;padding-top:11px}
footer span:last-child{font:14px var(--mono)}
main{margin-top:25px}
.split{display:grid;gap:34px;grid-template-columns:1fr 1fr;align-items:start}
.split>*{min-width:0}.gold{grid-template-columns:1.44fr 1fr}.gold.r{grid-template-columns:1fr 1.44fr}
.heroimg{position:absolute;inset:0;width:100%;height:100%;object-fit:cover;z-index:-3}
.veil{background:linear-gradient(88deg,#021d2ff7 0%,#031c2ec5 37%,#06203119 86%),linear-gradient(0deg,#00182dca 0%,transparent 48%,#00182d39 90%);position:absolute;inset:0;z-index:-2}
.dark .soft{background:#103146}.dark header{color:#d3e3eb}
.cover h1{font-size:62px;line-height:1.34;letter-spacing:-1px}.cover main{margin-top:128px}
.cover .lead{font-size:21px;color:#deebee;line-height:1.75}
.cover .eyebrow{font:700 18px var(--mono);letter-spacing:.14em;margin-bottom:23px;color:#64e0c4}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(155px,1fr));gap:18px;margin:15px 0}
.kpis>div{border-top:2px solid var(--line);padding-top:11px}.kpis span{display:block;font-size:16px;color:var(--sub)}
.kpis strong{display:block;font:700 33px/1.35 var(--mono);margin-top:3px;color:var(--teal)}
.kpis small{font-size:15px;color:var(--sub);font-weight:400}.kpis .negative{color:var(--rust)}
.cover .kpis{margin-top:64px;width:756px}.cover .kpis span{color:#deebee}.cover footer{color:#deebee}
.mono{font:16px/1.5 var(--mono);overflow-wrap:anywhere}.small{font-size:16px;line-height:1.6;color:var(--sub)}
table{border-collapse:collapse;width:100%;font-size:18px;line-height:1.38}td,th{text-align:right;padding:11px 12px;border-bottom:1px solid var(--line)}
th{font-size:16px;font-weight:500;background:#e6eef1;color:#304d60;white-space:nowrap}
td{font-variant-numeric:tabular-nums}
td:first-child,th:first-child{text-align:left;padding-left:13px}
.dark th{background:#15374c;color:#c5d9e1}
.compact td,.compact th{padding:8px 10px;font-size:16.5px}
.matrix td{font:18px var(--mono);padding:11px 14px}
.matrix td:first-child{font-weight:700;font-size:17px}
.matrix td.ok{background:#dcf2eb}.matrix td.fail{background:#fce3da}
.lines td,.lines th{text-align:left;padding:9px 13px}
.ok{color:var(--teal);font-weight:700}.fail{color:var(--rust);font-weight:700}
.callout{border-left:4px solid var(--teal);background:#e4f2ef;color:#22464b;margin-top:20px;padding:14px 18px;line-height:1.6;font-size:18px}
.dark .callout{background:#143c4d;color:#d9e9ed}.callout.amber{border-left-color:#e79d3a;background:#f8edda;color:#68472b}
.note{padding:16px 0;border-top:1px solid var(--line)}.note strong{color:var(--teal);font-size:19px}.note p{margin-top:5px;font-size:18px;line-height:1.55;color:var(--sub)}
.note:first-child{padding-top:0;border-top:0}
.source{position:absolute;bottom:65px;left:62px;right:62px;color:var(--sub);font-size:14px;line-height:22px}
svg,.figure{width:100%;display:block}.figure{border-radius:5px}
.legend{align-items:center;justify-content:flex-start;gap:23px;font-size:16px;line-height:1.5;color:var(--sub);margin:5px 0 2px;flex-wrap:wrap}
.legend i{display:inline-block;vertical-align:middle;width:22px;height:4px;margin-right:7px}
.heatcomp{max-width:94%}.strip-labels{font:15px var(--mono);color:var(--sub);margin-top:5px}.strip-labels span{flex:1;text-align:center}
.field{width:94%;position:relative;background:#071f31;border-radius:6px;overflow:hidden}.field b{position:absolute;font-size:16px;color:#d8ecf1}.field .scale{left:23px;bottom:30px}.field .north{left:27px;top:18px}
.line{padding:12px 0;border-bottom:1px solid var(--line);font-size:18px}.line b{font-size:21px;color:var(--teal)}.line b.fail{color:var(--rust)}
.mini{font-size:15px;color:var(--sub);margin-top:7px}
.rule{border-top:1px solid var(--line);margin:20px 0 15px}
.spaced{margin-top:22px}.block{margin-bottom:21px}.tight{margin-top:9px}
.calc{font:700 24px/1.5 var(--mono);margin:8px 0 2px;color:var(--teal)}
.nav{display:flex;flex-direction:column;position:fixed;top:15px;right:12px;z-index:20;gap:2px;max-height:95vh;overflow:auto}
.nav a{min-height:27px;width:32px;height:27px;line-height:27px;background:#123345ed;color:white;font:13px/27px var(--mono);text-decoration:none;text-align:center;border-radius:3px}
.nav a:hover{background:#008479}
@page{size:1440px 810px;margin:0}
@media print{*{print-color-adjust:exact;-webkit-print-color-adjust:exact}body{background:white}article{margin:0;box-shadow:none}.nav{display:none}}
"""
TEAL = "#00867d"
BLUE = "#3268af"
ORANGE = "#c65a26"
GRAY = "#66818d"
YELLOW = "#ca8814"


def tab(headers, rows, cls=""):
    return (
        '<table class="'
        + cls
        + '"><thead><tr>'
        + "".join("<th>" + str(h) + "</th>" for h in headers)
        + "</tr></thead><tbody>"
        + "".join("<tr>" + "".join("<td>" + str(v) + "</td>" for v in r) + "</tr>" for r in rows)
        + "</tbody></table>"
    )


def ok(x, yes="通过", no="未通过"):
    return '<span class="' + ("ok" if x else "fail") + '">' + (yes if x else no) + "</span>"


def note(title, txt):
    return f'<div class="note"><strong>{title}</strong><p>{txt}</p></div>'


def box(txt, amber=False):
    return '<div class="callout' + (" amber" if amber else "") + '">' + txt + "</div>"


def pair(a, b, cls=""):
    return f'<div class="split {cls}"><div>{a}</div><div>{b}</div></div>'


def kpi(rows):
    return (
        '<div class="kpis">'
        + "".join(
            f'<div><span>{k}</span><strong class="{"negative" if str(v).startswith("-") else ""}">{v}</strong><small>{u}</small></div>'
            for k, v, u in rows
        )
        + "</div>"
    )


def legend(*series):
    return (
        '<div class="legend">'
        + "".join(f'<span><i style="background:{col}"></i>{name}</span>' for name, col in series)
        + "</div>"
    )


def plot(
    lines,
    xlim,
    ylim,
    xticks,
    yticks,
    *,
    w=750,
    h=285,
    unit="",
    xlabel="事件时间 / s",
    bands=(),
    vertical=(),
    dash=(),
    format_x=None,
    format_y=None,
):
    x0, x1 = xlim
    y0, y1 = ylim
    L, R, T, B = 64, w - 19, 29, h - 47
    X = lambda v: L + (R - L) * (v - x0) / (x1 - x0)
    Y = lambda v: B - (B - T) * (v - y0) / (y1 - y0)
    marks = []

    def label(x, y, txt, align="middle", fill="#4f6773", size=15):
        marks.append(
            f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" fill="{fill}" text-anchor="{align}">{esc(txt)}</text>'
        )

    for a, b, c in bands:
        marks.append(f'<rect x="{X(a):.2f}" y="{T}" width="{X(b) - X(a):.2f}" height="{B - T}" fill="{c}" />')
    for y in yticks:
        marks.append(f'<path d="M{L} {Y(y):.2f} H{R}" fill="none" stroke="#cbd8dd" stroke-width="1"/>')
        label(L - 9, Y(y) + 5, format_y(y) if format_y else f"{y:g}", "end")
    for x in xticks:
        label(X(x), B + 20, format_x(x) if format_x else f"{x:g}")
    label(4, 16, unit, "start", size=15)
    label(R, h - 2, xlabel, "end", size=14)
    ident = "clip" + str(plot.count)
    plot.count += 1
    marks.append(
        f'<clipPath id="{ident}"><rect x="{L}" y="{T - 2}" width="{R - L}" height="{B - T + 4}" /></clipPath><g clip-path="url(#{ident})">'
    )
    for v, c, name in dash:
        marks.append(
            f'<path d="M{L} {Y(v):.2f} H{R}" stroke="{c}" stroke-dasharray="6 4" stroke-width="1.65"/>'
        )
        if name:
            label(R - 8, Y(v) - 6, name, "end", c, 14)
    for series in lines:
        x, y, c, *options = series
        command = "M"
        path = []
        for a, b in zip(x, y):
            if not np.isfinite(a) or not np.isfinite(b):
                command = "M"
                continue
            path.append(f"{command}{X(a):.2f} {Y(b):.2f}")
            command = "L"
        marks.append(
            f'<path d="{" ".join(path)}" stroke="{c}" stroke-linecap="round" stroke-linejoin="round" stroke-width="3" stroke-dasharray="{options[0] if options else "none"}" fill="none"/>'
        )
        if options and len(options) > 1:
            for a, b in zip(x, y):
                if np.isfinite(a) and np.isfinite(b):
                    marks.append(
                        f'<circle cx="{X(a):.2f}" cy="{Y(b):.2f}" r="4.4" stroke="#fff" stroke-width="1.5" fill="{c}"/>'
                    )
    marks.append("</g>")
    for x, name in vertical:
        xx = X(x)
        marks.append(f'<path d="M{xx:.2f} {T} V{B}" stroke="#5c7887" stroke-dasharray="3 3"/>')
        label(xx, 17, name, "middle", "#405d6a", 14)
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}">' + "".join(marks) + "</svg>"


plot.count = 0


def heatmap(s, mode, title):
    cells = "".join(f"<span>{k}</span>" for k in s.control.data["panels"])
    return f'<h3>{title}</h3><img class="figure" src="{heat_strip(s, mode, 112)}"><div class="strip-labels">{cells}</div>'


def matrix(s, k):
    r = s.reviews[k]
    grid = {v["kg"]: {} for v in r["records"] if v["branch"] == "aps"}
    for v in r["records"]:
        if v["branch"] == "aps":
            grid[v["kg"]][v["dt"]] = v
    out = (
        '<table class="matrix"><thead><tr><th>kg / 屏</th>'
        + "".join(f"<th>{t:g} s</th>" for t in r["steps"])
        + "</tr></thead>"
    )
    for mass, values in sorted(grid.items()):
        out += f"<tr><td>{mass:,.0f}</td>"
        for dt in r["steps"]:
            v = values[dt]
            out += f'<td class="{"ok" if v["passed"] else "fail"}">{max(v["peak_a"], v["peak_b"]):.3f}</td>'
        out += "</tr>"
    return out + "</table>"


def circuit(label, items):
    return (
        '<div style="margin:15px 0 25px"><h3>'
        + label
        + '</h3><div class="row">'
        + "".join(
            f'<div style="border-bottom:4px solid {"#088782" if i < 4 else "#3971b5"};background:{"#d7eeea" if i < 4 else "#e3edf8"};font:700 20px/42px var(--mono);width:62px;text-align:center">{name}</div>'
            + (" → " if i < 7 else "")
            for i, name in enumerate(items)
        )
        + "</div></div>"
    )


def receiver_evidence(s):
    from cspaps.hami_v3.common import incident, location, means
    from cspaps.hami_v4.plans import beams, static_snapshot
    from cspaps.hami_v4.spec import normalize

    cfg, sc = normalize(s.control.data["cfg"])
    snap = static_snapshot(cfg)
    g = snap.grids[2]
    spot = s.bgrid["cell"]
    z, x = divmod(spot, g.shape[1])
    palette = ["#b40037", "#e53142", "#ffb24b", "#ffdd79", "#a5d7ac", "#398ca5", "#154666", "#071f31"]
    rgb = np.array([list(bytes.fromhex(c[1:])) for c in palette])
    points = [-2, -0.001, 0, 10, 35, 120, 350, 950]
    outputs = []
    export_cols = {}
    for mode, title in [("hold", "原方案保持"), ("aps", "执行 APS")]:
        frame = s.control.frame(mode, 112)
        record = frame["record"]
        b = beams(snap, frame["pose"])
        b.power *= frame["tau"]
        q = incident(b, g, frame["mask"])
        L = sc.grid(g, snap.model.rec, means(record["temp"]), record["flow"])
        delta = sc.check * L - q
        limiting = location(g, delta.argmin())
        target = s.cell("B", mode)
        need(
            abs(delta[spot] - target.check_left) < 1.0e-7 and abs(delta.min() - target.min_all) < 1.0e-7,
            "同格余量",
        )
        for short, values in [
            ("FD", q),
            ("AFD", L),
            ("check", sc.check * L),
            ("physical", L - q),
            ("left", delta),
        ]:
            export_cols[mode + "_" + short] = values
        m = delta.reshape(g.shape)

        def graphic(region, scale, mark=None):
            v = np.uint8(np.stack([np.interp(region, points, c) for c in rgb.T], axis=-1))
            hh, ww = v.shape[:2]
            im = Image.fromarray(np.ascontiguousarray(v[::-1])).resize(
                (ww * scale, hh * scale), Image.Resampling.NEAREST
            )
            g0 = ImageDraw.Draw(im)
            if mark is not None:
                for j in range(1, 16):
                    g0.line((48 * j * scale, 0, 48 * j * scale, hh * scale), fill="#426477", width=1)
                cx, cy = mark
                g0.ellipse(
                    [(cx - 9) * scale, (cy - 9) * scale, (cx + 9) * scale, (cy + 9) * scale],
                    outline="#fff",
                    width=5,
                )
            else:
                # 27 columns by 15 heights, one white centre location.
                cx, cy = ww // 2, hh // 2
                g0.rectangle(
                    (cx * scale, cy * scale, (cx + 1) * scale - 1, (cy + 1) * scale - 1),
                    outline="white",
                    width=2,
                )
            return '<img class="figure" alt="第 112 秒复核余量分布" src="' + image_data(im, "PNG") + '">'

        allmap = graphic(m, 2, (x + 0.5, g.shape[0] - z - 0.5))
        detail = graphic(m[z - 7 : z + 8, x - 13 : x + 14], 12)
        tags = "".join(f"<span>{k}</span>" for k in s.control.data["panels"])
        outputs.append(
            f"<h3>{title}　｜　{int((delta < 0).sum())} 个审计网格越过复核线</h3>"
            + allmap
            + '<div class="strip-labels">'
            + tags
            + "</div>"
            + '<div class="split spaced" style="grid-template-columns:230px auto;gap:21px;align-items:center"><div>'
            + detail
            + "</div><div>"
            + f'<div class="line">白框原格<b class="{"fail" if delta[spot] < 0 else "ok"}">{f(delta[spot], 3, True)}</b></div><div class="line">整圈最小 · {limiting["panel"]}<b class="{"fail" if delta.min() < 0 else "ok"}">{f(delta.min(), 3, True)}</b></div>'
            + f'<p class="mini">最紧处位于 {limiting["az_deg"]:.3f}°、{limiting["z_m"]:.3f} m</p></div></div>'
        )
    if not s.draft:
        folder = VALID / "receiver"
        folder.mkdir(exist_ok=True)
        panel = np.asarray(s.control.data["panels"])[g.panel]
        tab = pd.DataFrame(
            dict(
                cell=np.arange(g.panel.size),
                panel=panel,
                az_deg=np.tile(g.azimuth_deg, g.shape[0]),
                height_m=g.cell_z,
                **export_cols,
            )
        )
        tab.to_csv(
            folder / "B112.csv.gz",
            index=False,
            compression={"method": "gzip", "compresslevel": 3, "mtime": 1},
        )
        tab[tab.hold_left < 0].to_csv(folder / "B112-over.csv", encoding="utf-8-sig", index=False)
        need((tab.hold_left < 0).sum() == 17 and (tab.aps_left < 0).sum() == 0, "复核格数")
        write(
            folder / "source.json",
            dict(
                id=s.ids["B"],
                scene=s.control.signature,
                grid="768×192",
                time_s=112,
                cell=spot,
                unit="kW/m²",
                azimuth="真北近似，顺时针正",
                files={k: checksum(folder / k) for k in ("B112.csv.gz", "B112-over.csv")},
                notice=NOTE,
                description="整圈网格，按原始单元索引与逐格入射值导出。check 为 0.95 AFD，physical 为 AFD−FD，left 为 check−FD。",
            ),
        )
    return pair(*outputs) + legend(
        ("负余量", "#e53142"),
        ("0", "#ffb24b"),
        ("10", "#ffdd79"),
        ("35", "#a5d7ac"),
        ("120", "#398ca5"),
        ("350", "#154666"),
        ("950 kW/m²", "#071f31"),
    )


def execution_pages(s, page):
    """Trace actuator timing, heat-transfer sensitivity and the optical motion path."""
    detail = s.ext
    q = detail["sampler"]["rows"]
    pump = tab(
        ["试验", "泵刷新 / s", "原指令峰温 / °C", "重算请求 / s", "最低在投", "重算峰温 / °C", "热量差 / MWh"],
        [[r["name"], f'{r["pump_period"]:g}', ok(r["fixed_pass"],f(r["fixed_fine_peak"]), f(r["fixed_fine_peak"])),
          r["requests"].replace("|", "、"), f(r["min_online"],0), f(r["fine_peak"]), f(r["gain"],4,True)] for r in q],
    )
    page("22　泵控制时钟", "同一组镜子遇到更慢的泵更新，仍能通过吗？",
         "固定 G 的初态、云影和泵延迟，只改变目标刷新周期。先复核 G 原指令，再按新周期重新决策。所有列均为模拟结果。",
         pump + pair(note("数值步长与泵控制周期分开", "初相位均为 0。调度时热工步长 0.25 s。表内峰温各取五档库存和两路出口的最大值，积分步长细至 1/128 s。"),
                     note("保留镜数与调节代价", "刷新间隔增至 5 或 15 秒时，原指令超温。重新求解后，最低在投减少 175 面。热量差只比较各行内通过复核的 APS 与模拟预撤。"),"spaced"),
         "刷新试验　validation/sampler/results.csv、samples.csv · 各次编号见 sampler.json · 565 °C 为研究筛查线")
    z = pd.read_csv(VALID/"paced/G/summary.csv").set_index("profile")
    a = z.loc["w11"]
    q = z.loc[["w4","w8","w10","w11","w12","w16","w14500"]]
    pts = z.loc[["w"+str(k) for k in range(4,17)]]
    line = plot([(pts.capacity,pts.original_peak,ORANGE,"",1),(pts.capacity,pts.peak,TEAL,"",1)],
          (4,16),(563.85,568.6),range(4,17,2),range(564,569),unit="°C",xlabel="每秒新发的镜数 / 面",
          dash=[(565,GRAY,"出口筛查线")],vertical=[(11,"T")],h=347,w=660)
    comparing = tab(["面 / 批","原峰温","新请求 / s","新峰温","热量差"],
        [[f(r.capacity,0),ok(r.original_passed,f(r.original_peak),f(r.original_peak)), f"{r.request}、{r.restore}",
          f(r.peak), f(r.gain,4,True) if pd.notna(r.gain) else "不可比"] for r in q.itertuples()],"compact")
    page("23　分批执行", "E1 同一组 250 面镜，发令时间决定出口峰温",
         "每秒发一批，每批在请求后 8 s 生效。对照固定 90 s 撤镜、135 s 恢复，与每轮按预测选择的时机。两者都按五档库存复核。",
         pair(legend(("原时机",ORANGE),("重排后",TEAL))+line, comparing+
              '<p class="small spaced">峰温为两路出口最高值，单位 °C。热量差单位 MWh(th)，与同一批容量的模拟保守方案比较。该对照未通过时不计算收益。</p>')+
         box("T 工况每批 11 面，共 46 批。两次请求分别提早 15 s，最低在投仍为 13,481 面。首轮最晚生效由 120 s 提到 105 s。"),
         f"分批验算　{a.trial} · {a.pace} · validation/paced/G/summary.csv")
    t = s.runs["T"]["pacing"]
    p = s.s("T","fixed")
    c = s.s("T")
    left = image("paced/browser/timing.png","figure",1100,"W8 同秒出口对照")
    right = note("先看 W8，再看同一时间的镜数",
             "在 1,500 kg/屏的回放中，第 148.5 秒，两侧分别生效 29、44 批。重排使镜组更早撤出，也更早恢复。") + note(
             "逐时画面与全事件极值分开",
             f'该秒 W8 的两侧读数为 565.077 和 564.311 °C。重排后全事件最高值为 {f(c["peak_a"])} °C，取峰时刻改变。') + note(
             "回执和动作同样要检查",
             "G 的 16 面/批试验另注入一次拒动或一次缺回执。即使温度通过，两组也不能记作完整可执行。")
    page("24　分批回放", "提前撤镜，也能提前把镜子投回来",
         "T 的回放选用温度最不利的一档库存，四个分支共享太阳、泵目标和天气。动作按批生效。下图左侧沿用原时机，右侧重排。",
         pair(left,right)+kpi([("原时机峰温",f(p["peak_a"]),"°C · 超出筛查线"),("重排峰温",f(c["peak_a"]),"°C · 联合校核"),
         ("最小余量",f(s.u("T")["min_left"],3,True),"kW/m² · 重排后"),("对模拟保守热量差",f(c["gain_mwh"],4,True),"MWh(th) · 360 s")]),
         f'同一镜组　{s.ids["T"]} · 由 {t["source"]} 派生 · 批容量为模拟条件，未验证物理驱动')
    m = s.runs["M"]["motion"]
    sweep = pd.read_csv(OUT/"runs"/s.ids["M"]/"sweep.csv")
    lines = []
    for b,col in (("fixed",ORANGE),("aps",TEAL)):
        rows = sweep.loc[(sweep.branch==b)&sweep.second.between(138,144)]
        lines.append((rows.second,rows.min_left,col))
    trace = plot(lines,(138,144),(-.2,11.2),range(138,145),[0,2,4,6,8,10],unit="kW/m²",w=660,h=316,
                 vertical=[(139,"起转"),(143,"到位")],dash=[(0,GRAY,"")])
    focus = detail["motion"]["optical"]["focus"]
    u = focus["aps"]
    readings = tab(["同格 / kW/m²","到位切换","平滑改瞄"],
        [[title,*[f(focus[j][k]*scale,4) for j in ("fixed","aps")]]
         for k,title,scale in [("q_kw_m2","入射 FD",1),("afd_kw_m2","整镜复核线",.95),("twelve_kw_m2","12 面镜的贡献",1),("margin","余量",1)]],"compact")
    page("25　改瞄轨迹", "光斑经过的位置，也要逐格检查",
         "M 固定温流修正工况的两次请求，12 面 E1 镜始终投入。镜面法向沿最短弧作五次平滑运动，每个采样点重算反射线与圆柱相交的位置。",
         pair(legend(("到位切换",ORANGE),("平滑改瞄",TEAL))+trace+'<p class="mini">全场最小复核余量随时间变化。曲线的最低点可能来自不同屏。</p>',
              note(f'第 {u["t"]} 秒，固定 E1 同一格',f'{f(u["az_deg"],6)}°，高 {f(u["z_m"],6)} m。两侧光学背景相同，盐温和限值各自推进。') +readings)+
         box(f'名义库存 2,000 kg/屏。全事件最低余量从 +1.170 降至 +{f(m["min_left"])} kW/m²。若回瞄提前 3.25 s，平滑改瞄分支略低于零，到位切换仍通过。单一模型边界不能当作设备时限。',True),
         f'轨迹复核　{s.ids["M"]} · motion.csv、sweep.csv、validation/slew/…/delay.csv · 未模拟散焦扫掠')
    imgs = ["moviet/engineering-38.4.jpg","moviem/engineering-36.jpg" if "M" in s.films else "slew/"+s.ids["M"]+"/browser/motion.png"]
    page("26　内部影片", "让镜单、光路和热工读数回到同一秒",
         "两片各 48 s，1920 × 1080，24 帧/秒。每片 1,152 帧主画面，另渲染 288 帧作为同步对照。展示版移除内部仪表及镜号，仍需授权。",
         pair(image(imgs[0],"figure",1000,"分批时机对照") + '<div class="mini">《分秒之间》　原发令时机与重排后的出口温度</div>',
              image(imgs[1],"figure",1000,"改瞄轨迹对照") + '<div class="mini">《回瞄途中》　同一格的实际入射、复核线及镜组贡献</div>')+
         '<p class="small spaced">工程片按非匀速时钟重放，分屏共享相机和事件秒。光束为抽样示意。可编辑场景逐帧保存镜面法向、逐镜透过率、云影和塔顶热图。</p>',
         f'内部工程　T · {SPEC["films"]["T"]}　｜　M · {SPEC["films"]["M"]}　｜　frame 与 sim_s 见各片 frames.csv',"dark")
    if "M" in s.films:
        movie = s.films["M"]
        pick = movie["jump"]
        review = movie["decoded"]
        frames = sum(v["video_frames"] * 2 for v in s.films.values())
        page("27　从影片查看原始工况", f'第 {movie["video_frame"]} 帧，回到仿真第 {pick["time"]} 秒',
             f'在《回瞄途中》切到工程片，选中第 36 秒，点击“定位到三维”。右图恢复同一机位和两套镜单，平滑改瞄分支在投 {pick["count"]:,} 面。',
             pair(image("film-ui-M.png","figure",1100,"工程片选帧")+'<div class="mini">选帧　｜　预览工程片与展示片，复制本帧链接</div>',
                  image("from-film-M.png","figure",1100,"还原同秒机位、分支与镜单")+'<div class="mini">定位　｜　对照到位切换与平滑改瞄，继续查看 E1</div>')+
             f'<p class="small spaced">五组双版成片共解码 {frames:,} 帧。M 重开 Blender 工程，读回 {review["verified"]:,} 帧，光路终点最大偏差 {review["tip_m"]*1e6:.2f} μm，镜头前方标记的最大投影差 {review["projection_px"]:.5f} 像素。均为数字场景内部误差。</p>',
             f'播放核对　{movie["id"]}　·　镜单 {pick["plan"]}　·　validation/films/M.json、film-ui-M.json')


def execution_notes(s):
    g = s.ext["legacy"]
    a = s.ext["motion"]
    outcome = s.s("T")
    source = s.runs["T"]["pacing"]
    rows = s.ext["sampler"]["rows"]
    text = [
        "## 执行时间、回瞄轨迹与独立复算",
        f"""**V3 双份归档**　对照 results/hami_v3 和 results/hami_v3_repeat。{g["records"]:,} 条记录中，149 条静态、3,349 条动态的镜单、动作及可行性判定相符。两份动态回放分别与自己的实算时钟匹配。受实测求解与复核时间影响，首次生效最大差 {g["differences"]["first_effective_s"]["max_abs"]:.6f} s，热量最大差 {g["differences"]["energy_mwh"]["max_abs"]:.8f} MWh。两份中各有 42 条模型无效且伴随已知超限的记录，均未因状态缺失改判通过。原值与复算值见 `validation/legacy/paired.csv`。""",
        """**泵目标更新试验**　以 G 初态重算五种泵刷新时钟。每行都在固定的刷新周期下细化积分步长，比较沿用 G 原镜单和重新求解。表内温度取 1/128 s 时步的出口峰温，收益只比较同一行完整可行的策略。""",
        md_table(["编号","刷新 s","原指令 °C","重算 °C","最低在投","重算请求 s","相对模拟预撤 MWh(th)"],
                 [[r["name"],r["pump_period"],f(r["fixed_fine_peak"],5),f(r["fine_peak"],5),r["min_online"],r["requests"].replace("|","、"),f(r["gain"],6)] for r in rows]),
        """**分批执行**　按权限分开保持、预撤、原时机和重排。对发令批量、间隔、额外延迟、拒动和回执丢失做固定指令复核。各表中的总数包含多次重放同一批镜的记录。重排只重选已有动作的请求时机，候选受评估周期、前视及分批约束。未通过或失去回执的试验不会被简单计为可执行。""",
        md_table(["主工况","固定执行试验","逐镜光学复核时刻","重排试验","原未过且重排通过","重排后通过"],
                 [[k,len(d["trials"]),d["direct"],s.ext["pace"].get(k,{}).get("total","—"),s.ext["pace"].get(k,{}).get("rescued","—"),s.ext["pace"].get(k,{}).get("passed","—")] for k,d in s.ext["execution"]["cases"].items()]),
        f"""**T　分批时机**　`{s.ids["T"]}` 由 G 的 `{source["trial"]}` 和 `{source["pace"]}` 派生。每秒发令 11 面，单批延迟 8 s。250 面 E1 镜分 23 批撤出，再分 23 批恢复。两次请求由 90、135 s 提前至 75、120 s。原时机最高出口温度 {f(s.u("T","fixed")["peak_c"],6)} °C，重排后 {f(s.u("T")["peak_c"],6)} °C。两路、五档库存及三档积分步长联合复核。相对同条件的模拟预撤，累计吸收热量差 {f(outcome["gain_mwh"],6,True)} MWh(th)。该数字不能解读为相对不合格原时机的收益。见 `validation/paced/G/summary.csv`。""",
        f"""**M　改瞄与恢复**　`{s.ids["M"]}` 由 `{s.ids["combined"]}` 派生。名义 2,000 kg/屏，12 面镜在投，94–98 s 改瞄，139–143 s 回瞄。反射法向按起止速度、加速度为零的五次曲线运动。第 142.28125 秒在 E1 的 768×192 网格 44567，入射 762.271210 kW/m²，其中 12 面镜贡献 32.373625 kW/m²。同格复核余量 +0.347141 kW/m²，到位切换为 +32.724551 kW/m²。对应全场而非同格的到位切换余量为 +10.402 kW/m²。1,500 kg/屏的敏感性试验未过，不能据此认定跨库存可行。运动段 1/32 s 显示，1/64 s 检查。独立比对 {a["angles"]["rows"]:,} 条法向记录及 {a["optical"]["cells"]:,} 个网格样本。回瞄相对原时钟提前 3.25 s 的试验未过，提前 3.234375 s 的试验通过。这是给定模型和离散样本的分界，未推导设备安全时间。见 `validation/slew/{s.ids["M"]}/`。""",
        """全程无实际设备控制。动态模型已能分开处理泵的目标刷新、延迟、爬坡、发令批量、生效、回执及热工积分。实际电机轴速与加速度、异步运动、停投扫掠、执行队列和定值均待核实。三维与影片读取同一场景签名。"""
    ]
    return "\n\n".join(text)


def build(s):
    pages = []

    def page(tag, title, lead, content, source, cls="", backdrop=""):
        pages.append((tag, title, lead, content, source, cls, backdrop))

    B, H, C = s.s("B"), s.s("B", "hold"), s.s("B", "conservative")
    G = s.s("G")
    P = s.stat
    a, b, g = (s.ids[k] for k in "ABG")
    booklink = f"B  /  {b}　　 G  /  {g}"
    page(
        "内部工程验收　｜　2026.12",
        "",
        "",
        '<div class="eyebrow">HAMI  /  ENGINEERING REVIEW　 4.0</div>'
        + "<h1>云散前，<br>该调哪几面镜？</h1>"
        + '<p class="lead spaced">哈密一期智能镜场调度与吸热器数字孪生系统<br>晴空基准、滚动预测与同一事件的三种运行策略</p>'
        + kpi(
            [
                ("恒流工况 A", "0", "额外调镜 / 面"),
                ("慢泵工况 B", f(B["changed"], 0), "名义库存撤镜 / 面"),
                ("联合工况 G", f(G["changed"], 0), "五档共同撤镜 / 面"),
            ]
        ),
        "",
        "dark cover",
        image("movieg/frame-35.jpg", "heroimg", 1440, "哈密镜场低空视角") + '<div class="veil"></div>',
    )

    lead = "同一片云、同一太阳几何、同一基准镜单。先问保持会怎样，再比较两套通过全过程复核的动作。"
    compact = tab(
        ["策略", "最低在投 / 面", "最低复核余量", "出口峰温 / °C", "吸收热量 / MWh", "模型判定"],
        [
            [
                name,
                f(t["min_online"], 0),
                f(t["min_left"], 3, True),
                f(max(t["peak_a"], t["peak_b"])),
                f(t["energy"], 6),
                ok(t["passed"]),
            ]
            for name, t in (
                ("A　恒流保持", s.s("A")),
                ("B　慢泵保持", H),
                ("B　模拟保守", C),
                ("B　名义 APS", B),
                ("G　联合 APS", G),
            )
        ],
    )
    page(
        "01　结论",
        "慢泵恢复时，E1 先触及复核线，随后 W8 超温",
        lead,
        compact
        + pair(
            box(
                f"B 的 APS 比模拟保守方案多保留 <b>{B['min_online'] - C['min_online']} 面</b>，多吸收 <b>{f(s.cost('B'), 4)} MWh(th)</b>。峰温距 565 °C 仅 {f(565 - B['peak_a'])} °C。将库存改为 1,500 kg/屏，同一动作超温。"
            ),
            box(
                f"G 用同一批镜子通过五种库存、三种步长的 15 组复核。最不利出口 <b>{f(s.u('G')['peak_c'])} °C</b>，比同设置的模拟保守方案多吸收 <b>{f(s.cost('G'), 4)} MWh(th)</b>。"
            ),
        )
        + '<p class="small spaced">表中复核余量单位为 kW/m²，热量均为吸收光热量。A、B 的步长为 1 s，G 为 0.25 s。各行报原步长与名义库存，G 联合包络另列。B 保持未通过，热量仅作诊断。模拟保守策略预撤 E1 在投镜的 60%，现场运行基线待取证。</p>',
        booklink,
    )

    field = (
        f'<div class="field"><img class="figure" src="{fieldplot(s)}"><b class="north">↑　北</b><b class="scale">250 m</b></div>'
        + legend(("E1 持续在投", "#18a89c"), ("第 83 秒撤出", "#ee9637"), ("其他在投镜", "#7799ad"))
    )
    page(
        "02　镜场输入",
        "14,500 个候选镜位逐镜关联到 KKS",
        "保留工程坐标和镜号，按近似真北分为 16 区。镜场图由归档坐标绘制，原点为推算塔心。",
        pair(
            field,
            note(
                "镜表与说明书有两种数量口径",
                "XLSX 共 14,564 条，去掉 4 面移走镜和 60 面待定镜。含待定的 14,560 个位置已与 DWG 逐号对齐。说明书列 14,366 面，现有基线多 134 面，需现场清册裁定。",
            )
            + note(
                "E1 可调范围对北向敏感",
                "近似真北下有 1,290 面，格网北下为 1,261 面。两种北向使全场 306 面镜换区。北起顺时针等分 22.5°，首屏角度仍需安装图确认。",
            )
            + note(
                "理想中心命中仍有有限光斑",
                "额外瞄准偏差取零。有效面积 48.5 m²，反射比 0.93。太阳盘与斜率展宽仍可使单镜跨屏。地形按端板高程插值，镜面分片和远景为示意。",
            )
            + note(
                "会议证据边界",
                "原始进展目录仅见校订转写。联合采用 12 月 18 日规划中记录的泵滞后与相邻管问题，未复听原始音频。",
            ),
        ),
        "资料　工程 DOCX 图 1、XLSX 与 DWG 坐标对照 · docs/HAMI-SOURCES.md · V3 sector_crosswalk.csv · B / actions.csv",
    )

    equations = (
        note("静态目标", "在每面镜最多一个有效目标的前提下，最大化全场吸收功率。均匀度只作剖面监测。")
        + '<div class="calc">P = 10⁻³ Σ α A<sub>g</sub> FD<sub>g</sub>　 MW</div><div class="rule"></div>'
        + note(
            "逐格硬约束",
            "FD 和 AFD 统一为受热面入射量。先叠加全场，再按同格同刻比较。吸收率 0.95 只用于功率积分。",
        )
        + '<div class="calc">M = AFD − FD<br>M<sub>check</sub> = 0.95 AFD − FD</div>'
        + box("滚动窗口先排除越线、超温和无效状态，再比较累计吸收热量。动作量与横向差异单列。")
    )
    trains = (
        circuit("A 路　北侧入盐，交叉后到 W8", s.control.data["paths"]["A"])
        + circuit("B 路　北侧入盐，交叉后到 E8", s.control.data["paths"]["B"])
        + note(
            "逐屏全混与热惯性",
            "每屏出口作为下一屏入口。入口 290 °C，各路初始 426.8 kg/s。按两路末屏分别筛查 565 °C。单屏等效库存名义 2,000 kg，单屏特征时间约 4.69 s。",
        )
        + note(
            "仍待核准",
            "A、B 为模型标签。实际分流、屏内上下流向、联箱、管壁热容、偏流与风损待确认。未用两路混合出口代替单路峰值。",
        )
    )
    page(
        "03　理论边界",
        "保留吸收功率目标，将能力约束写成随状态变化的局部 AFD",
        "调度按扇区给动作权限，复核覆盖全场光斑和两路交叉串联盐温。保持、改瞄和投撤分别沿自己的热历史推进。",
        pair(equations, trains),
        "模型　hami_v4/{plans,field,physics,inventory,dispatch}.py · hami_v3/afd.py · 吸热器中心高 200 m，直径 14.15 m，受热高度 15.69 m",
    )

    levels = np.array([700, 850, 1000, 1150, 1300])
    u = np.linspace(0, 1, 201)
    xi = 2 * u - 1
    names = ["严苛 700", "偏严 850", "中等 1,000", "偏宽 1,150", "宽松 1,300"]
    colors = [ORANGE, YELLOW, TEAL, BLUE, "#7053ab"]
    shapes = [u * 0 + 1, 1 + 0.1 * xi, 1 - 0.1 * xi, 1 + 0.05 * (1 - 3 * xi**2), 1 - 0.05 * (1 - 3 * xi**2)]
    la = "<h3>同一形状下改变平均值　P3</h3>" + legend(*zip(names, colors))
    la += plot(
        [(u * 100, shapes[3] * level, c) for level, c in zip(levels, colors)],
        (0, 100),
        (580, 1420),
        [0, 25, 50, 75, 100],
        [600, 800, 1000, 1200, 1400],
        w=645,
        h=292,
        unit="入射 AFD / kW/m²",
        xlabel="屏底至屏顶的相对高度 / %",
        dash=[(1000, GRAY, "S3-P0")],
    )
    lb = "<h3>同一平均值下改变形状　S3</h3>" + legend(
        *zip(["P0 恒定", "P1 下严", "P2 上严", "P3 端严", "P4 中严"], colors)
    )
    lb += plot(
        [(u * 100, shape * 1000, c) for shape, c in zip(shapes, colors)],
        (0, 100),
        (880, 1120),
        [0, 25, 50, 75, 100],
        [900, 950, 1000, 1050, 1100],
        w=645,
        h=292,
        unit="入射 AFD / kW/m²",
        xlabel="屏底至屏顶的相对高度 / %",
    )
    page(
        "04　限值选择",
        "同样的平均 AFD，限制放在什么高度也会改变镜单",
        "形状幅度 β 为 0.10。按等宽有效面积归一化，三套网格在各自物理点查询相同曲线。左图灰虚线为原型 1,000 kW/m²。",
        pair(la, lb)
        + pair(
            box(
                "V3 全场 P3 试验中，晴空原镜单在 S1、S2 失效，重算后五档吸收功率从 279.964 增至 352.116 MW。"
            ),
            box(
                "V3 同均值 S3 试验中，P3 为 326.418 MW，P4 为 319.492 MW。两者相差约 6.925 MW。不能仅凭平均值排序。"
            ),
        ),
        "来源　V3 B-S1-P3 至 B-S5-P3、C 组归档 · cases/hami_v3/afd_presets.yaml · 曲线未加温流修正 · 这里的全场范围与 B 事件的 E1 单屏修正不同",
    )

    qa = [
        (
            "01　56.994 MW 的来源",
            "B00 的 11,227 面共同镜少吸收 11.283 MW。新增 2,412 面带来 68.277 MW，原居中独有镜数为零。",
        ),
        (
            "02　E1 开放第二高度",
            "E1-B00 逐镜 H2 对 H1 增加 2.116570 MW，少撤 71 面。H7 对 H2 再增 0.422590 MW，实际使用 6 个高度。",
        ),
        (
            "03　云散后能等多久",
            "B00 旧单热点在 E2，仅撤 E1 不够。E-S3-P0-D3 云散瞬间已越线。仅 S5-P3、D1、采样前 1 ms 的特例曾通过 9.890 s。",
        ),
        (
            "04　何处开始出现平台",
            "X-wider 的 1,800 和 2,100 两个试验点都为 355.992 MW。流路出口接近 565 °C，仅能确认这两个样本。",
        ),
        (
            "05　温流修正的影响",
            "F-fixed 加盐温修正后限制位置从 W1 移至 E5，原单失效。EF 组现有分辨率无法分清所需提前量。",
        ),
    ]
    v3tab = tab(
        ["E1-B00", "全场 MW", "E1 在投", "E1 撤出"],
        [
            ["G 分组", "323.092246", "1,171", "119"],
            ["H1 单点", "323.702653", "1,192", "98"],
            ["H2 双点", "325.819224", "1,263", "27"],
            ["H7 七候选", "326.241813", "1,286", "4"],
        ],
        "compact",
    )
    page(
        "05　历史对照",
        "旧原型的 56.994 MW 主要来自允许更多镜子投入",
        "这里引用 V3 已归档的分组与逐镜试验。V4 用这些结果确定工程基准。试验代号只在各自版本内有效。",
        pair(
            "".join(note(*x) for x in qa[:3])
            + box("V3 的 G 代表分组算法。后文 V4 的 G 代表同一批镜子联合筛查五档盐库存。"),
            v3tab + '<div class="spaced">' + "".join(note(*x) for x in qa[3:]) + "</div>",
        ),
        "原归档　results/hami_v3/report.md · mirror_power_delta.csv · static_compare.csv · afd_comparison.csv · 7 个候选高度保留为离线历史对照",
    )

    single = P["single"]
    grid = tab(
        [
            "周向 × 高度",
            "峰值屏",
            "方位 / °",
            "高度 / m",
            "FD 峰值",
            "工作余量",
            "复核余量",
            "吸收 MW",
            "复核线",
        ],
        [
            [
                z.grid,
                z.q_panel,
                f(z.q_az_deg, 4),
                f(z.q_z_m, 4),
                f(z.q, 6),
                f'<span class="{"ok" if z.work_left >= 0 else "fail"}">{f(z.work_left, 4, True)}</span>',
                f(z.left, 4, True),
                f(z.power_mw, 6),
                ok(z.check_pass),
            ]
            for z in s.grid.itertuples()
        ],
    )
    page(
        "06　静态基准",
        "双点起始镜单多投 92 面，三级网格均满足整镜复核线",
        "北京时间 2026-06-21 13:42，晴空 DNI 800 W/m²。先求分组单点，再冻结其余 15 区，用 E1 逐镜双点细化。",
        kpi(
            [
                ("单点基准", f(single["power_mw"], 3), f"{f(single['online'], 0)} 面在投 · MW"),
                ("E1 双点", f(P["power_mw"], 3), f"{f(P['online'], 0)} 面在投 · MW"),
                ("功率变化", f(P["power_mw"] - single["power_mw"], 4, True), "MW · 运行网格"),
                ("E1 在投", f(P["e1"], 0), "区内 1,290 面候选镜"),
            ]
        )
        + '<div class="spaced">'
        + grid
        + "</div>"
        + pair(
            box(
                "E1 瞄准标高 196.515132 m 与 206.000000 m。运行网格给吸收功率，细网格独立复核。分组单点与逐镜单点的自由度不同。"
            ),
            box(
                "S3-P0 此刻原始值 1,000，连续工作线 938，整镜复核线 950，单位 kW/m²。细网格超过工作线，整镜仍满足 5% 预留。",
                True,
            ),
        ),
        f"本轮复算　{b} · 镜单 {P['plan_id']} · validation/independent/static_checks.csv",
    )

    four = tab(
        ["试验", "泵响应", "追加投入", "FD", "AFD", "复核线", "未扣余量", "复核余量", "所在格"],
        [
            [
                name,
                pump,
                boost,
                f(r.fd, 4),
                f(r.afd, 4),
                f(r.check, 4),
                f(r.raw_left, 4, True),
                '<span class="'
                + ("ok" if r.check_left >= 0 else "fail")
                + '">'
                + f(r.check_left, 4, True)
                + "</span>",
                r.panel,
            ]
            for name, pump, boost in (
                ("A", "恒流", "0 面"),
                ("B", "慢泵", "0 面"),
                ("C", "恒流", "27 面"),
                ("D", "慢泵", "27 面"),
            )
            for r in [s.cell(name)]
        ],
    )
    page(
        "07　同格归因",
        "第 112 秒，慢泵压低复核线，补投又抬高同格入射",
        f"E1 · {s.bgrid['grid']} 网格 · 方位 {s.bgrid['az_deg']:.6f}° · 标高 {s.bgrid['z_m']:.9f} m。四组均沿用各自预排计划，未加 APS 干预。数值单位为 kW/m²。",
        four
        + kpi(
            [
                (
                    "A → B　复核线变化",
                    f(s.cell("B").check - s.cell("A").check, 4, True),
                    "仅 E1 按 A 路流量修正",
                ),
                ("A → C　原格 FD 变化", f(s.independent["additional"], 4, True), "补投 27 面的总贡献"),
                ("B → APS　原格 FD 变化", f(-s.independent["released"], 4, True), "撤出 125 面 · 逐镜求和"),
            ]
        )
        + box(
            "B 与 D 均越过复核线，仍低于模拟原始 AFD。只检查是否超过 1,000 会漏报。A 与 C 的复核线为 950，B 与 D 随流量降至约 937.32。"
        ),
        "本轮复算　validation/independent/same_cell_112.csv、hotspot_sources.csv · A / B / C / D · 0 至 360 s，时间步长 1 s",
    )

    sr = s.source.sort_values("B_hold_kw_m2", ascending=False)
    total = sr.B_hold_kw_m2.sum()
    srcrows = [
        [r.sector, f(r.B_hold_kw_m2), f(100 * r.B_hold_kw_m2 / total, 2) + "%", f(r.released_kw_m2)]
        for r in sr.iloc[:5].itertuples()
    ]
    srcrows.append(
        [
            "其余 11 区",
            f(sr.iloc[5:].B_hold_kw_m2.sum()),
            f(100 * sr.iloc[5:].B_hold_kw_m2.sum() / total, 2) + "%",
            "0.000",
        ]
    )
    maps = (
        heatmap(s, "hold", "B 保持　｜　原格 939.178 kW/m²")
        + '<div style="height:14px"></div>'
        + heatmap(s, "aps", "B 调度　｜　原格 811.146 kW/m²")
    )
    srcbar = tab(["来源区", "原格入射", "占比", "释放量"], srcrows, "compact")
    srcbar += box(
        f"同一物理位置的复核余量从 <b>{f(s.cell('B').check_left, 3, True)}</b> 变成 <b>{f(s.cell('B', 'aps').check_left, 3, True)}</b>。同秒其余网格仍须检查，全场最小值为 <b>{f(s.cell('B', 'aps').min_all, 3, True)}</b>。"
    )
    srcbar += '<div class="mini">热图为 192×48 显示网格，白圈定位审计点。右表按 768×192 的原格重算。入射及释放量单位为 kW/m²。</div>'
    page(
        "08 A　空间复核",
        "同一热点还有约五分之一的能流来自其他扇区",
        "吸热器沿北起顺时针展开。两张图采用相同的入射色标，深蓝为 0，青色约 450，黄色约 860，红色约 945 kW/m²。",
        pair('<div class="heatcomp">' + maps + "</div>", srcbar, "gold"),
        f"本轮复算　{b} · t = 112 s · scene.json · validation/independent/hotspot_sectors.csv",
    )

    page(
        "08 B　局部余量",
        "同一秒看整圈余量，调镜后最紧位置随之改变",
        "对 768×192 审计网格按原镜号、姿态和逐镜 DNI 重算。下方局部图放大白圈中的 27×15 格，白框标出原 E1 热点。色标在零点附近加密。",
        receiver_evidence(s),
        f"本轮复算　{b} · 112 s · 复核余量 = 0.95 AFD − FD，单位 kW/m² · 仅统计审计网格，不代表逐管测量",
    )
    fixed = s.same[(s.same.name == "B")]
    h = fixed[fixed.branch == "hold"]
    r = fixed[fixed.branch == "aps"]
    l = legend(("保持 FD", ORANGE), ("APS 后 FD", TEAL), ("复核线", BLUE))
    l += plot(
        [(h.t_s, h.fd, ORANGE), (r.t_s, r.fd, TEAL), (h.t_s, h.check, BLUE, "7 4")],
        (60, 180),
        (450, 1000),
        range(60, 181, 20),
        [500, 600, 700, 800, 900, 1000],
        w=755,
        h=302,
        unit="E1 同格 / kW/m²",
        bands=[(104, 112, "#f6e3c9")],
        vertical=[(83, "撤镜"), (158, "恢复")],
    )
    l += box(
        "云影在 104–112 s 消散。第 75 秒发布的预测已指向同一格。保持会在 111.824 s 越线，距该次发布约 36.824 s。"
    )
    zoom = legend(("保持的复核余量", ORANGE), ("零余量", GRAY))
    zoom += plot(
        [(h.t_s, h.check_left, ORANGE)],
        (110, 135),
        (-3, 7),
        [110, 115, 120, 125, 130, 135],
        [-2, 0, 2, 4, 6],
        w=535,
        h=270,
        unit="局部放大 / kW/m²",
        dash=[(0, GRAY, "")],
        bands=[(H["first_optical"], H["last_optical"], "#fce5d8")],
    )
    zoom += tab(
        ["保持方案", "首次 / s", "最后 / s", "时长 / s"],
        [
            ["复核线", f(H["first_optical"]), f(H["last_optical"]), f(H["optical_s"])],
            ["原始 AFD", "—", "—", f(H["raw_s"])],
        ],
        "compact",
    )
    zoom += '<p class="mini">越线时长按全场任一格的时间并集计算，临界时刻由同格线性插值得出。显示位数不代表仪表精度。</p>'
    page(
        "09　预测与执行",
        "动作发出后，旧光斑继续存在 8 秒",
        "每 15 s 评估未来 180 s。75 s 发出撤镜请求，83 s 实际切换。150 s 请求恢复，158 s 生效。图中竖跳为生效前后两侧取值。",
        pair(l, zoom, "gold"),
        f"本轮复算　{b} · validation/independent/issue75.csv、same_cell.csv · 8 s 为模拟端点延迟，未验证连续光路扫掠",
    )

    q = s.long[s.long.branch == "hold"]
    r = s.long[s.long.branch == "aps"]
    p = s.long[s.long.branch == "conservative"]
    vs = [(112, "光照恢复")]
    f1 = legend(("A 路目标", GRAY), ("A 路实际", TEAL), ("B 路实际", BLUE))
    f1 += plot(
        [(q.t, q.target_A, GRAY, "4 4"), (q.t, q.flow_A, TEAL), (q.t, q.flow_B, BLUE)],
        (0, 270),
        (340, 440),
        [0, 45, 90, 135, 180, 225, 270],
        [350, 370, 390, 410, 430],
        w=645,
        h=296,
        unit="质量流量 / kg·s⁻¹",
        vertical=vs,
    )
    f2 = legend(("保持 W8", ORANGE), ("APS W8", TEAL), ("保守 W8", GRAY), ("保持 E8", BLUE))
    f2 += plot(
        [
            (q.t, q.W8_out_c, ORANGE),
            (r.t, r.W8_out_c, TEAL),
            (p.t, p.W8_out_c, GRAY),
            (q.t, q.E8_out_c, BLUE, "7 4"),
        ],
        (0, 270),
        (522, 575),
        [0, 45, 90, 135, 180, 225, 270],
        [525, 535, 545, 555, 565, 575],
        w=645,
        h=296,
        unit="分路出口 / °C",
        dash=[(565, ORANGE, "筛查线")],
        vertical=vs,
    )
    f1 += box(
        "外生目标取基准镜单的分路负荷比例。慢泵延迟 9 s，增流与降流斜率上限各为 0.55、2.2 kg/s²。112 s 目标回到 426.8，A 路实际仅 369.836 kg/s。"
    )
    f2 += box(
        f"保持分支的 W8 在 {f(H['first_temperature'])} s 超温，{H['peak_a_s']:.0f} s 达 {f(H['peak_a'])} °C，比光照恢复晚 {H['peak_a_s'] - 112:.0f} s。E8 最高 {f(H['peak_b'])} °C。两路须分别取峰。"
    )
    page(
        "10　吸热器热惯性",
        "第 112 秒光照恢复，W8 还要再过 51 秒才到温峰",
        "外部天气、初态和泵控制策略保持一致。每个分支只按已生效的镜单推进自己的温度。主图展示前 270 s，复核窗口完整覆盖 360 s。",
        pair(f1, f2),
        f"本轮复算　{b} · timeline.csv · B-fixed 关闭 AFD 的流量修正后仍在 {f(s.s('B-fixed', 'hold')['first_temperature'])} s 触及出口筛查线",
    )

    modes = [("原方案保持", H), ("模拟保守", C), ("名义 APS", B)]
    metrics = [
        ("平均投入 / 面", "mean_online", 1),
        ("最低保留 / 面", "min_online", 0),
        ("最大 AFD 利用率 / %", "max_afd", 3),
        ("复核线越线 / s", "optical_s", 3),
        ("超过原始 AFD / s", "raw_s", 3),
        ("W8 峰温 / °C", "peak_a", 3),
        ("E8 峰温 / °C", "peak_b", 3),
        ("出口超温 / s", "temperature_s", 3),
        ("累计热量 / MWh(th)", "energy", 6),
    ]
    perf = tab(
        ["B　360 s", *[m[0] for m in modes]],
        [
            [text, *[f(row[key] * (100 if key == "max_afd" else 1), n) for _, row in modes]]
            for text, key, n in metrics
        ]
        + [["名义全过程", *[ok(m["passed"]) for _, m in modes]]],
        "compact",
    )
    comp = note(
        "先排除未通过的分支", "保持方案有最高的累计热量，但先后违反复核线与分路温度限制。该值只能作诊断。"
    )
    comp += note(
        "如何计算保守对照",
        "第 0 秒请求预撤 758 面，8 秒生效。APS 延至第 83 秒撤出 125 面。两套镜单均于 158 秒恢复。",
    )
    comp += kpi(
        [
            ("最低在投多保留", f(B["min_online"] - C["min_online"], 0), "面 · 同一事件"),
            ("多吸收热量", f(s.cost("B"), 4, True), "MWh(th) · 360 s"),
        ]
    )
    comp += box("在各光斑实际生效时刻分段积分，阶跃的左右值分开保存。对照为模拟预撤，未采集现场基线。", True)
    page(
        "11　三策略比较",
        "名义工况下，APS 比 60% 预撤方案多保留 633 面镜",
        "单屏等效盐量 2,000 kg。吸收功率按事件秒数积分后除以 3,600。计入热量比较的两条分支均已恢复，固定指令加密复核通过。",
        pair(perf, comp, "gold"),
        f"本轮复算　{b} · 对照比例分母为 E1 基准在投的 1,263 面 · 未换算发电量或经济收益",
    )

    f1 = (
        "<h3>B　名义筛查后冻结 125 面</h3>"
        + matrix(s, "B")
        + box(
            "B 只用 2,000 kg/屏做决定。1,500 和 1,750 kg/屏都出现超温。原指令在这两档失效，不能据此推断所有单区动作都失效。",
            True,
        )
    )
    f2 = (
        "<h3>G　联合筛查后冻结 250 面</h3>"
        + matrix(s, "G")
        + box(
            f"G 于 90 s 发出请求，98 s 撤镜，143 s 恢复。五档联合最不利温峰为 {f(s.u('G')['peak_c'])} °C。名义累计吸收 {f(G['energy'], 6)} MWh(th)。"
        )
    )
    page(
        "12　库存与步长",
        "库存未知时，125 面的名义动作无法覆盖全部五档",
        "表内为两路出口中较高的峰温，单位 °C。每个表内固定同一批镜号与相同时刻，绿色为完整通过，红色为超温。各列为仿真步长。",
        pair(f1, f2),
        booklink + "　·　B 与 G 均保留五档自检，只有 G 把五档同时纳入决策",
    )

    pref = read(VALID / "prefix/result.json")
    conv = read(VALID / "prefix/convergence.json")
    tabconv = tab(
        ["工况", "撤出 / 面", "原步长 / s", "原步长峰温", "1/256 s 峰温", "连续目标峰温", "原判定"],
        [
            [
                t["case"],
                t["n"],
                f(t["nominal_dt"], 2),
                f(t["nominal_peak"], 6),
                f(t["fine_peak"], 6),
                f(t["continuous_peak"], 6),
                ok(t["min_fail_dt"] is None),
            ]
            for t in conv["results"]
        ],
        "compact",
    )
    page(
        "13　动作边界",
        "按相同顺序逐面试算，临界镜数取决于泵的更新方式",
        "固定 B 的 83–158 s 与 G 的 98–143 s。逐一检查从 0 面开始的所有较短镜单。B 限名义库存，G 取五档最不利值。表内温度单位 °C。",
        tabconv
        + pair(
            box(
                f"共 {f(pref['checks'], 0)} 个离散样本。要求原步长及后续加密均通过，B 最短为 122 面，G 为 223 面。比演示各少 3 面和 27 面。此边界只适用于给定次序和时刻。"
            ),
            box(
                f"连续跟随目标的泵模型下，121 面与 222 面也通过。另做 {conv['checks']} 次步长试验，1/256 s 时与独立积分最大温差 {max(x['max_temp_diff'] for x in conv['results']):.5f} °C。现场最少镜数仍待验证。",
                True,
            ),
        ),
        "补充模型试验　validation/prefix/ · withdrawal-order.csv、samples.csv、boundary.csv、convergence.csv · 独立逐镜全场叠加及分段 DOP853",
    )

    data = s.sens
    v = data[(data.study == "reserve") & (data["mode"] == "aps")]

    ra = legend(("完整可比时的热量差", TEAL), ("对照未通过", "#e59975"))
    ra += plot(
        [(v.reserve * 100, v.gain_mwh, TEAL, "", True)],
        (0, 100),
        (0, 1),
        [0, 20, 40, 60, 80, 100],
        [0, 0.2, 0.4, 0.6, 0.8, 1],
        w=645,
        h=300,
        unit="相对模拟预撤的增量 / MWh(th)",
        xlabel="E1 在投镜的预撤比例 / %",
        bands=[(0, 8, "#f8dccc")],
    )
    ra += box(
        "预撤 8% 时保守分支超温，无法比较。10% 时多吸收 0.050798 MWh(th)，60% 时增量为 0.523698 MWh(th)。比较比例不进入 APS 候选集。"
    )
    ramp = data[(data.study == "ramp")]
    fixed = ramp[ramp["mode"] == "frozen"]
    opt = ramp[ramp["mode"] == "aps"]
    rb = legend(("固定 B 的撤回动作", ORANGE), ("重新调度", TEAL))
    rb += plot(
        [(fixed.up, fixed.peak_a, ORANGE, "", True), (opt.up, opt.peak_a, TEAL, "", True)],
        (0.38, 1.02),
        (557, 570),
        [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1],
        [558, 560, 562, 564, 566, 568, 570],
        w=645,
        h=300,
        unit="W8 出口峰温 / °C",
        xlabel="最大增流速率 / kg·s⁻²",
        dash=[(565, GRAY, "")],
    )
    rb += box(
        "增流速率 0.50 时，固定动作峰温 565.875 °C，重算改撤 250 面。速率达 0.85 时，重算只需 12 面改瞄。各点均为单因素假设。"
    )
    page(
        "14　对照与敏感性",
        "多保留多少热量，取决于现场原本会撤多少镜",
        f"围绕 B 做了 {len(data)} 行单因素试验，分别改变泵爬坡、云散时刻、库存、执行延迟、步长与保守比例。每组共用同一初态与云影。",
        pair(ra, rb),
        f"补充模型试验　{SPEC['sensitivity']} · results.csv · 名义时间步长，折线连接已测样点 · 对照策略属于研究假设",
    )

    edge = data[(data.study == "edge") & (data.lookahead == 0)]

    def edge_case(m, e):
        return edge[(edge["mode"] == m) & (edge.early == e)].iloc[0]

    rows = []
    for e in [0, 6, 12, 18, 24]:
        v0 = edge_case("frozen", e)
        v1 = edge_case("aps", e)
        rows.append([f"{e} s", f(v0.peak_a), ok(v0.passed), f(v1.peak_a), v1.changed, ok(v1.passed)])
    left = "<h3>云比预报更早离开</h3>" + tab(
        ["提前", "冻结 °C", "判定", "滚动 °C", "变更镜数", "判定"], rows, "compact"
    )
    left += box(
        "提前 6 s 就能让原有 125 面的固定时序在 W8 超温。滚动方案根据已观测的云影重算。表中变更镜数为事件内去重面数，未把恢复计作第二面。"
    )
    right = note(
        "已知完整预测时的执行时延",
        "B 的 18 个离散延迟样点中，1 至 111 s 的已测点通过，112、115、145 s 未通过。111 s 的动作在 0 s 已发出。",
    )
    right += note(
        "若在云散开始后才响应",
        "本例云散从 104 s 开始。保持首次越线在 111.824 s，理想可用窗口约 7.824 s。即使立刻发出 8 s 指令，生效也晚于首处越线。",
    )
    right += note(
        "迟到与预留的区别",
        "111 s 是已提前预知时的请求到生效间隔。没有提前信息时，还须扣除采样等待、计算和通信。旧 B00 的 300 s 阶跃是另一个试验。",
    )
    page(
        "15　预测时效",
        "提前知道云将移开，和检测到云已移开，时间预算相差很大",
        "以 15 s 周期重新评估。下表保留原预测，改变实际恢复边沿。冻结表示沿用 B 的全部原动作。滚动表示按新观测重新选择动作。",
        pair(left, right, "gold"),
        f"补充模型试验　{SPEC['sensitivity']} · edge 与 delay · 预报边沿不提前 · W8 峰温 · 仿真时钟与程序耗时分开记录",
    )

    change = s.s("combined")
    a0 = s.cell("combined")
    a1 = s.cell("combined", "aps")
    p1 = image("receiver.png", "figure", 1100, "管屏与热流图层")
    ab = note(
        "另一条路径可以只调点",
        "combined 采用 S2-P1，E1 同时启用温度和流量修正。第 90 秒发出请求，98 秒将 12 面从 196.515132 m 改瞄至 206 m，143 秒恢复。",
    )
    ab += tab(
        ["112 秒原格", "保持", "改瞄"],
        [
            [label, f(v), f(w)]
            for label, v, w in [
                ("入射 FD", a0.fd, a1.fd),
                ("复核线", a0.check, a1.check),
                ("复核余量", a0.check_left, a1.check_left),
            ]
        ],
        "compact",
    )
    ab += box(
        f"共 {change['aimed']} 面次，临时撤镜 0 面。全窗口最小余量 {f(change['min_left'], 3, True)} kW/m²，W8 峰温 {f(change['peak_a'])} °C。仅在名义库存下通过。"
    )
    page(
        "16　动态改瞄",
        "在 S2-P1 工况，12 面镜改瞄就能保住在投镜数",
        "改瞄候选和选择性撤镜共用同一轮的云场、盐温与流量。处在模型有效域内并通过全场约束后，以预测累计热量选择动作。",
        pair(
            p1
            + '<div class="mini">控制台的管屏视角示例。右表为 combined 在 B 原热点物理坐标的独立试算，单位 kW/m²。</div>',
            ab,
            "gold",
        ),
        f"本轮复算　combined / {s.ids['combined']} · actions.csv、comparison.csv、same_cell_112.csv · 其他库存需另行复核",
    )

    combined = s.s("W-guard")
    steps = []
    for k, lbl in (("W-all", "名义"), ("W-guard", "联合")):
        for dt in [0.25, 0.125, 0.0625]:
            rec = [
                r
                for r in s.reviews[k]["records"]
                if r["dt"] == dt and r["branch"] == "aps" and (r["nominal"] or k == "W-guard")
            ]
            worst = max(rec, key=lambda r: max(r["peak_a"], r["peak_b"]))
            steps.append(
                [
                    k,
                    lbl,
                    f(dt, 4),
                    f(worst["kg"], 0),
                    f(max(worst["peak_a"], worst["peak_b"]), 6),
                    ok(all(i["passed"] for i in rec)),
                ]
            )
    qa = "<h3>大云影　｜　900 s 复核</h3>" + tab(
        ["固定指令", "库存", "步长 / s", "峰温档 kg", "峰温 °C", "判断"], steps, "compact"
    )
    qa += box(
        "W-all 在 0.25 s 时仅差约 0.012 °C 触线。保持相同镜单和时刻，缩至 0.125 s 与 0.0625 s 均超温。报告取消该项收益。",
        True,
    )
    qb = note(
        "E-time　时间不足",
        "执行延迟 145 s 时，最早指令也赶不上 111.824 s 的光学越线。原方案继续推进并保留失败。",
    )
    qb += note(
        "E-space　许可范围不足",
        "大云影先在 W1 越线。即使瞬间撤出全部在投 E1，仍有出口超温。扩大至 E1、E2、W1 三区，900 s 内现有候选也未找到通过方案。",
    )
    qb += note(
        "W-guard　放宽全场投撤许可",
        f"只允许 E1 改瞄。98 s 同时撤出 {f(combined['removed'], 0)} 面，分批恢复到 413 s。相对全场 60% 模拟预撤多收 {f(s.cost('W-guard'), 4)} MWh(th)。未验证这种并发能力。",
    )
    page(
        "17　失败与扩区",
        "扩大撤镜范围可以消除部分风险，粗步长会改变判断",
        "扩区试验将流量修正应用到 E1 和 W1，短窗口还未完成恢复，复核延长到 900 s。通过项只对相同权限和时窗的模拟对照计算热量差。",
        pair(qa, qb, "gold"),
        f"扩区试验　{SPEC['scope']} · W-all / {s.ids['W-all']} · W-guard / {s.ids['W-guard']}",
    )

    base = s.days["base"]
    alt = s.days["buffer"]
    aa = pd.DataFrame(alt["rows"])
    hours = pd.to_datetime(aa.time, format="ISO8601").dt
    ts = hours.hour + hours.minute / 60 + hours.second / 3600
    l = "<h3>6 月 21 日　｜　晴空基准</h3>" + legend(("带额外预留的参考点", TEAL), ("提前换单", ORANGE))
    ix = aa.applied.notna()
    l += plot(
        [(ts, aa.power_mw, TEAL), (ts[ix], aa.power_mw[ix], ORANGE, "0 99999", True)],
        (7, 20.5),
        (0, 350),
        [8, 10, 12, 14, 16, 18, 20],
        [0, 70, 140, 210, 280, 350],
        w=740,
        h=298,
        unit="吸收光功率 / MW",
        xlabel="北京时间 / h",
    )
    l += '<div class="mini">实线连接参考点，仅表达日内趋势。实际投撤与瞄准使用离散镜单，积分另取切换前后两端的状态。</div>'
    r = note(
        "从 53 个初始点开始",
        "按晴空太阳几何与 DNI 逐时求解，15 min 一点。持有旧镜单到下一个时刻前，重新核对中点和末端。临界区间最多再细分两轮。",
    )
    r += note(
        "基准方案的临界点",
        "原方案由 53 点细分到 127 点，12 个区间提前换单。检查全部旧单和新单时，08:22:30 切换前 W3 余量仅 0.003861 kW/m²。",
    )
    r += note(
        "加入点间预留目标",
        "将 2 kW/m² 用于每轮细分和试切换。得到 132 个时刻，20 个区间提前换单。仍按同一套局部 AFD 复核。镜位顺序与镜单摘要一并导出。",
    )
    page(
        "18　单日基准",
        "参考点通过，仍需复核两次换单之间的旧镜单",
        "本例覆盖北京时间 07:15–20:15。仅考虑已通盐稳定工况。太阳高度低于 10° 的时段、预热和停机另行处理。",
        pair(l, r, "gold"),
        f"本轮复算　{base['day_id']} · {alt['day_id']} · 单日参考表、区间表与 schedule.zip",
    )

    if s.pair:
        day = s.pair
        ref = pd.read_csv(VALID / "dense/paired.csv")
        x = (
            7.25
            + (pd.to_datetime(ref.time, format="ISO8601") - pd.Timestamp(ref.time.iloc[0])).dt.total_seconds()
            / 3600
        )
        ra, rb = day["base"], day["buffer"]
        daily = [
            [title, *[f(item[col], prec) for item in (ra, rb)]]
            for title, col, prec in (
                ("逐镜记录", "entries", 0),
                ("密网状态数", "points", 0),
                ("最小余量 / kW/m²", "minimum_left", 6),
                ("出口峰温 / °C", "hottest_c", 3),
                ("平均投入 / 面", "mean_mirrors", 1),
                ("投撤面次", "on_off_changes", 0),
                ("改瞄面次", "reaims", 0),
                ("吸收热量 / MWh(th)", "energy_mwh_th", 5),
            )
        ]
        daily.append(["模型判定", ok(ra["qualified"]), ok(rb["qualified"])])
        l = tab(["指标", "原方案", "预留 2 kW/m²"], daily, "compact")
        if day["comparable"]:
            y = ref.cumulative_delta_mwh_th
            low = min(0, y.min()) - 0.002
            top = max(0, y.max()) + 0.002
            r = "<h3>相对原方案的累计热量差</h3>" + plot(
                [(x + ref.duration_s / 3600, y, TEAL)],
                (7, 20.5),
                (low, top),
                [8, 10, 12, 14, 16, 18, 20],
                np.linspace(low, top, 5),
                w=650,
                h=266,
                unit="MWh(th)",
                xlabel="北京时间 / h",
                format_y=lambda v: f(v, 3),
                dash=[(0, GRAY, "")],
            )
            r += box(
                f"覆盖 {f(day['instants'], 0)} 个相同时刻，积分 {day['integral_hours']:.0f} 小时。额外预留使最小余量提高 {f(rb['minimum_left'] - ra['minimum_left'], 4)} kW/m²。吸收光热量变化 {f(day['delta_mwh_th'], 5, True)} MWh(th)，约 {f(day['delta_percent'], 6, True)}%。"
            )
        else:
            r = box("两份方案未同时满足全部验收条件，仅列诊断量，不给热量收益。", True)
    else:
        l = r = box("配对积分与完整逐镜哈希校验尚未完成，草稿不用于验收。", True)
    page(
        "19　点间核验",
        "在相同的日照时钟下，量化多留一点余量的代价",
        "独立读取两份逐镜压缩包。在不超过 30 s 的网格逐镜重算，切换点同时保留旧单左值与新单右值。分段梯形积分，无跨阶跃平滑。",
        pair(l, r),
        "本轮复算　validation/dense/paired.csv、paired.json · 逐点重算双路稳态 · 对整日动作频率、行程及连续温度史仍需另行验证",
    )

    txt = note(
        "01　同一事件",
        "先打开 A，恒流时无额外动作。接着打开 B，在 75 秒查看预测和首处越线。暂停在 83 秒切换前后，核对旧光斑何时离开。",
    )
    txt += note(
        "02　同一位置",
        "在 112 秒选中原 E1 风险格，切换保持与 APS。查看原格、整圈最小余量、贡献镜与逐屏盐温。",
    )
    txt += note(
        "03　相同镜单重放",
        "打开 G，核对联合筛查、三个策略和库存矩阵。改变 AFD 后需重新计算，旧片和旧镜单仍保留原运行编号。",
    )
    page(
        "20 A　三维操作",
        "从同一个入口看预测、执行和恢复",
        "本机服务默认加载 B。可在三维镜场放置云影，调整泵和预设，查看管屏与双盐路。断网回放保留已计算内容。",
        pair(
            '<div style="margin-top:2px">' + image("console.png", "figure", 1510, "控制台第75秒") + "</div>",
            txt,
            "gold",
        ),
        f"控制台实测　validation/console.png、browser.json · {b} · localhost:8765 · 计算仅限本机，无设备下发",
        "dark",
    )

    # Separate the frozen comparison and re-optimized start from operational benefits.
    rows = []
    for old, new in zip(s.fixed["rows"], s.sweep["rows"], strict=True):
        need(old["config_digest"] == new["config_digest"], "同工况限值配对")
        rows.append(
            [
                new["scenario"],
                f(old["static_online"], 0),
                f(old["static_left"], 3, True),
                ok(old["static_pass"]),
                f(new["static_online"], 0),
                f(new["static_mw"], 4),
                f(new["static_left"], 3, True),
                f(new["peak_c"], 3),
                ok(new["passed"]),
            ]
        )
    screen = tab(
        [
            "预设",
            "固定镜数",
            "固定余量",
            "原单静态",
            "重算镜数",
            "重算 MW",
            "重算余量",
            "峰温 °C",
            "重算事件",
        ],
        rows,
        "compact",
    )
    screen += pair(
        box(
            "S1-P3 与 S2-P3 在事件开始时已超限。保留原 KKS、姿态和投入状态的压力试验完整归档。重新计算后，起点和调度均需逐项复核。"
        ),
        box(
            "S4-P3、S5-P3 重算后两路出口已接近 565 °C。放宽光学限值仍需考虑热工限制。不同预设对应不同假设，表内跨档功率差不作调度收益。",
            True,
        ),
    )
    page(
        "20 B　AFD 批次",
        "固定同一份起始镜单，严苛与偏严两档在晴空就越线",
        "6 月 21 日 13:42 · 全部 16 屏 · 固定曲线 · β = 0.10 · E1 双点 · 慢泵云散。余量为静态最小复核余量，单位 kW/m²。峰温取重算后 APS 名义库存的加密最不利值。",
        screen,
        f"本轮复算　{SPEC['batches']['fixed']} / {SPEC['batches']['sweep']} · 原单 {P['plan_id']} · 单独归档于 batches/",
    )
    controls = note(
        "01　先查高度曲线",
        "选择观察管屏与相对高度，分别读取原始、求解和整镜上限。切换至背景屏时使用其独立场景。手动试算的热状态不会改变仿真初态。",
    )
    controls += note(
        "02　批量运行与追溯",
        f"六条预设采用两种起点，各按三种网格复核。独立检查 {f(s.afdcheck['cells'], 0)} 个格值。界面与命令行 {len(s.afdcheck['matches'])} 组完整场景配对相符。",
    )
    controls += note(
        "03　失败隔离",
        "在 S1-P3 和 S5-P3 之间插入未知档位 S6-P3。仅中间项记为无法评估，保留其余运行编号、原始曲线和回放。",
    )
    page(
        "20 C　限值操作",
        "把预览、批量核算和回放绑在同一套限值上",
        "点击工况栏的“曲线与批量”。图中屏高 75% 处，S3-P3 的原始限值为 1,012.5 kW/m²。勾选多条曲线后可从记录中逐项打开回放。",
        pair(image("afd-batch/levels.png", "figure", 1500, "模拟五档曲线"), controls, "gold"),
        f"浏览器与命令行　validation/afd-batch/ · browser.json、checked.json、grids.csv · 异常项 {SPEC['batches']['invalid']}",
        "dark",
    )

    left = image(s.film(41, "engineering"), "figure", 950, "成片分支比较")
    right = image(s.film(57, "engineering"), "figure", 950, "联合筛查矩阵成片")
    page(
        "21　Blender 成片",
        "从镜组动作回到同一份计算结果",
        "共五组影片。A 为 15 s、720p，B 与 G 各 60 s、1080p，另有分批和轨迹两组。均配合成音乐。下图截自 G 的工程片。",
        pair(
            left + '<div class="mini">视频第 41 秒　｜　双画面对照已执行与保持分支</div>',
            right + '<div class="mini">视频第 57 秒　｜　固定 250 面的多档复核结果</div>',
        )
        + '<p class="small spaced">相机、分支、仿真秒与视频帧按 clock.json 对齐。影片使用非匀速时钟。展示版移除指标与镜号，仍保留可辨识布局。工程文件含项目数据，外发需授权。</p>',
        f"Blender 4.5　{SPEC['films']['G']} · {g} · scene SHA-256 前 20 位 {s.films['G']['scene'][:20]}",
        "dark",
    )

    execution_pages(s, page)
    formula = tab(
        ["试验号", "检查项", "输入或条件", "文件记录值", "核对"],
        [
            [esc(r.experiment), esc(r.item), esc(r.condition), esc(r.actual), ok(r.ok)]
            for r in s.formula.itertuples()
        ],
        "compact lines",
    )
    page(
        "28　公式与数值",
        "十项基础验算均有可追溯记录",
        "本页读取 V3 归档的程序输出。验算所用数值属于研究参照。V4 的动态预测、时间步长和逐镜闭合在其他页单独核验。",
        formula,
        "原归档　results/hami_v3/formula_checks.csv · 入口各点用同一物理坐标，等宽屏面积均值采用连续积分，功率与热量分开",
    )

    errs = s.independent["maximum"]
    tests = tab(
        ["实测项目", "覆盖或误差"],
        [
            ["全项目回归", f"{s.tests['tests']} 项，零失败、零跳过"],
            ["其中 V4 专项", f"{s.units['tests']} 项"],
            ["A 至 F 等断言", f"{len(s.fails)} 项"],
            ["三网格直接叠加", f"{len(s.direct)} 个时刻"],
            ["附加固定动作复核", f"{s.extra['count']} 次 · 至 1/128 s"],
            ["FD 最大差", f"{s.direct.d_fd.abs().max():.3g} kW/m²"],
            ["热图独立积分", f"{s.independent['branches']} 个分支"],
            ["最大温差", f"{errs['max_temperature_error_C']:.3g} °C"],
            ["单步逐屏能量残差", f"{errs['max_balance_error_J']:.3g} J"],
            ["离线复算", "B、G、T、M 与参考归档一致"],
        ],
        "compact",
    )
    sources = note(
        "保留失败与无法评估的区别",
        "E-time、E-space 和 partial 等保留原全过程。流量过期、状态出域、预算为零分别归入 F-age、F-domain、F-timeout。无有效结果时不恢复旧值。",
    )
    sources += note(
        "独立验证覆盖什么",
        "逐镜直接重算与压缩候选的极值比较。再对展示热图积分，用独立矩阵指数推进两路全混盐温。数值一致只能验证实现与守恒。",
    )
    sources += note(
        "从空环境重新安装",
        "Linux x86_64、CPython 3.11 离线安装。四份归档逐镜、逐帧比对，复核采样与汇总同步检查。以重算的 G 另生成两版 Blender 测试片。",
    )
    page(
        "29　验证记录",
        f"{len(s.sources)} 个事件归档、{len(s.summary)} 条分支，另保留 {len(s.failed)} 次预期拒绝",
        "发布清单逐个核验配置、场景、影片和复核摘要。加密判定覆盖原步长结果，未通过或未恢复的组合不计热量差。历史记录保持原样。",
        pair(tests, sources),
        "验收证据　validation/{project-junit.xml,v4.xml,browser.json,independent,install} · release.json 与 reviewed.csv",
    )

    runrows = []
    for code in ("A", "B", "G", "combined", "W-all", "W-guard"):
        tm = s.speed[code]
        runrows.append(
            [
                code,
                s.ids[code],
                f(tm["total_s"]),
                tm["round_count"],
                f(tm["round_max"], 4),
                ok(s.aps_result(code)["passed"]),
            ]
        )
    page(
        "30　复算与边界",
        "单轮预测耗时和整次仿真耗时分开记录",
        "使用静态缓存时可省去首次求解。单轮为 decisions.csv 中 APS 分支最大实测墙钟，整次为原始运行清单记录值，均不含离线成片。",
        tab(["事件", "运行编号", "整次 / s", "评估轮次", "单轮最大 / s", "加密后 APS"], runrows, "compact")
        + pair(
            box(
                "数值计算与渲染分别排队。求解和渲染限制可用核、控制内存及显存余量。所有指标仅说明本机离线仿真，不构成 15 s 实时承诺。"
            ),
            box(
                "将焦点放在实测替换。单屏全混、分路等流、短时冻结太阳与端点切换均为试验假设。镜间遮挡、连续扫掠和单管应力需要单独核验。",
                True,
            ),
        ),
        f"工作区　fix/layout-worker-memory · {SPEC['reference']} 及未提交改动 · 归档源码摘要另见 release.json",
    )

    needs = tab(
        ["用途与优先级", "要取得的资料", "当前可替代范围"],
        [
            [
                "现场复盘必需",
                "同一云事件的逐时 DNI、云图、在投清单和姿态<br>两路流量、泵速、阀位、温度、采样与回执时间",
                "合成地面云影与分路爬坡模型<br>只可做策略对照",
            ],
            [
                "几何确认必需",
                "签发镜表、KKS 可用状态、塔心与高程基准<br>屏号朝向、支路顺序、屏内流向、管数与节距",
                "坐标表、DWG 点位、近似真北<br>16 个等角屏及双路交叉",
            ],
            [
                "设备能力必需",
                "厂方 AFD 的入射或吸收口径、面积、有效域<br>材料、温度、应力、腐蚀、热历史及保护定值",
                "五档曲线和温流修正用于联调<br>核准来源缺表时拒绝计算",
            ],
            [
                "执行验证必需",
                "实际转动及扫掠、同时动作上限、拒动、失联<br>独立保护与联锁、缓冲罐有效容积及分流动态",
                "模拟端点切换与回执<br>扩区结果仅供识别能力缺口",
            ],
            [
                "可并行补齐",
                "核实 N06625、外径 42.2 mm、壁厚 1.65 mm<br>并联偏流、涂层、风损、壁温、管间热应力",
                "先输出屏内横向剖面与差异<br>预留单管计算和厂方校准",
            ],
        ],
        "lines",
    )
    page(
        "31　下一步",
        "优先取得一段可对时的多云运行记录",
        "用同一场云下的实际镜单与泵流量回放，才能估计可保留容量和撤镜时间。现有模型适用于已通盐稳定运行的内部仿真。",
        needs
        + box(
            "工程负荷表中，285 MW ÷ 719.4 kg/s 对应 396.2 kJ/kg，356 MW ÷ 853.6 kg/s 对应 417.1 kJ/kg。两档口径需核对，本轮保留原值。"
        ),
        "资料　docs/HAMI-SOURCES.md · docs/HAMI-V4.md · 材料、管径和壁厚来自提资记载，尚待版次确认 · 未接入厂方数据库、COMSOL 或现场控制系统",
    )

    def render(i, p):
        tag, title, lead, content, source, cls, backdrop = p
        heading = (f"<h2>{title}</h2>" if title else "") + (f'<p class="lead">{lead}</p>' if lead else "")
        return (
            f'<article class="{cls}" id="p{i}">'
            + backdrop
            + '<header><span class="brand"><i class="mark"></i>HAMI / APS　4.0</span><span>'
            + tag
            + "</span></header>"
            + heading
            + f'<main>{content}</main><div class="source">{source}</div>'
            + f"<footer><span>哈密一期　/　内部离线仿真　　 {NOTE}</span><span>{i:02d} / {len(pages):02d}</span></footer></article>"
        )

    menu = (
        '<aside class="nav">'
        + "".join(
            f'<a title="{esc(p[1] or "封面")}" href="#p{i}">{i:02d}</a>' for i, p in enumerate(pages, 1)
        )
        + "</aside>"
    )
    return (
        '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>哈密一期 APS 4.0　工程验收与复算记录</title><style>'
        + CSS
        + "</style><body>"
        + menu
        + "".join(render(i, p) for i, p in enumerate(pages, 1))
        + '<script>const scale=()=>document.documentElement.style.setProperty("--zoom",Math.min(1,window.innerWidth/1440));scale();window.addEventListener("resize",scale)</script></body></html>'
    )


INDEX_STYLE = """
*{box-sizing:border-box}html{scroll-padding-top:90px;scroll-behavior:smooth}
:root{color-scheme:dark;--ink:#f3f8fc;--mid:#adc0cd;--slate:#7992a4;--accent:#62e4d2;--gold:#ffb561;--line:#243b4a;--mono:"DejaVu Sans Mono",monospace}
body{margin:0;background:#09141f;color:var(--ink);font:16px/1.65 system-ui,"Noto Sans CJK SC","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
a{color:inherit;text-decoration:none}a:focus-visible{outline:2px solid var(--accent);outline-offset:4px}a:hover{color:var(--accent)}
header{position:sticky;top:0;z-index:5;background:#0c1925f2;backdrop-filter:blur(14px);border-bottom:1px solid var(--line)}
h1,h2,h3,p{margin:0}h1{font-size:clamp(38px,4vw,62px);line-height:1.24;letter-spacing:-.03em}h2{font-size:26px;line-height:1.3}h3{font-size:19px}
.layout{width:min(1390px,92vw);margin:auto}.hbar,.row,.actions,nav,.identity{display:flex;align-items:center;gap:22px}.hbar,.row{justify-content:space-between}
.hbar{height:76px}.identity{gap:14px}.identity strong{letter-spacing:.025em;font-size:20px}.identity strong span{color:var(--accent)}
.identity small{font:11px/1.3 var(--mono);color:var(--mid);letter-spacing:.14em;display:block}
nav{gap:34px;color:#c2ced6;font-size:15px}.muted{color:var(--mid)}.safe{font:12px var(--mono);color:var(--accent);letter-spacing:.07em}
.safe:before{content:"";display:inline-block;width:7px;height:7px;background:var(--accent);border-radius:100%;margin-right:9px;box-shadow:0 0 9px #55ecd580}
.hero{position:relative;isolation:isolate;overflow:hidden;border:1px solid #344959;margin-top:26px;border-radius:12px;min-height:410px;background:#082131;padding:44px 4.1%;display:flex;align-items:center}
.hero>img{position:absolute;object-fit:cover;object-position:center 49%;height:100%;width:74%;right:0;top:0;z-index:-2}
.hero:after{position:absolute;inset:0;content:"";background:linear-gradient(90deg,#091e2d 0%,#0b2130 25%,#0b2130df 35%,#10253514 72%),linear-gradient(0deg,#091825be 0%,transparent 45%);z-index:-1}
.kicker{font:600 13px var(--mono);letter-spacing:.16em;color:var(--accent);margin-bottom:16px}
.hero p{font-size:16px;line-height:1.8;color:#d1e1ea;max-width:512px;margin:17px 0 23px}
.actions{gap:12px;flex-wrap:wrap}
.btn{display:inline-flex;gap:18px;font-weight:600;align-items:center;background:#172d3ddc;border:1px solid #52717f;border-radius:6px;min-height:45px;padding:7px 19px}
.btn:hover{border-color:var(--accent)}.primary{background:var(--accent);color:#042728;border-color:transparent}.primary:hover{background:#a4f9ea;color:#052328}
.tag{font:12px/1.4 var(--mono);background:#0a172599;letter-spacing:.05em;padding:5px 11px;border-radius:3px;color:#d7e7ec}
.hero .tag{position:absolute;right:21px;bottom:19px}.disclaimer{margin:12px 0;color:#b7c9d5;font-size:14px}
section{margin-top:39px}section>.row{margin-bottom:18px;gap:12px;align-items:baseline}section>.row p{font-size:14px;color:var(--mid)}
.cards,.files{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:18px}
.card{display:block;border-radius:10px;overflow:hidden;border:1px solid var(--line);background:#101f2d}
.card:hover{border-color:#55cbbd}
.photo{height:clamp(105px,10vw,165px);overflow:hidden;position:relative}
.photo img{width:100%;height:100%;object-fit:cover;display:block}
.photo .tag{position:absolute;left:13px;top:13px;background:#081824c4}
.body{padding:19px 21px}.body p{font-size:14px;color:var(--mid);margin-top:5px;min-height:48px}
.body strong{font:600 22px/1.45 var(--mono);color:var(--accent)}.body .row:last-child{border-top:1px solid var(--line);padding-top:12px;margin-top:12px}
.arrow{font-size:18px;color:var(--accent)}.body .row span,.body small{font-size:13px;color:var(--mid)}
.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;white-space:nowrap;font-size:14px}
td,th{text-align:right;padding:13px 15px;border-bottom:1px solid var(--line)}td:first-child,th:first-child{text-align:left;padding-left:16px}
tbody tr:hover{background:#132738}th{color:#b9c8d1;background:#112232;font-weight:500}td:first-child span{display:inline-block;font:13px var(--mono);color:var(--mid);min-width:94px}
td:first-child a{font-weight:600}td:last-child>a{margin-left:16px;color:var(--accent)}td:last-child>a:hover{text-decoration:underline}
.ok{color:var(--accent)}.fail{color:var(--gold)}.link{color:var(--accent);font-weight:500;font-size:15px}
.files{border:1px solid var(--line);padding:22px 25px;border-radius:9px;gap:34px;background:#0e1d29}
.files h3{margin:0 0 9px}.files .row{font-size:14px;color:var(--mid);padding:10px 0;gap:10px}
.files .row:hover{color:var(--accent)}.files .row+.row{border-top:1px solid #243b4a}
.files b{font:12px var(--mono);color:var(--slate)}footer{padding:27px 0 40px;font-size:13px;color:var(--mid)}
@media(max-width:970px){.safe{display:none}.hero{padding:33px 27px;min-height:360px}.hero p{max-width:440px}.cards,.files{gap:12px}.body{padding:15px}.body .row{gap:7px}.body strong{font-size:17px}.body p{min-height:66px}.files{padding:16px}}
@media(max-width:760px){.hero{min-height:0;margin-top:13px;padding:24px 21px}.hero>img{width:100%}.hero:after{background:linear-gradient(90deg,#071b2bf5,#11233399)}.hero p{font-size:15px}.hero .tag,nav{display:none}.safe{display:block;font-size:10px;letter-spacing:0}.identity strong{font-size:16px}.identity small{font-size:9px}.identity{gap:8px}.hbar{height:64px;gap:5px}.btn{font-size:14px;min-height:40px;padding:7px 13px;gap:8px}.cards,.files{grid-template-columns:1fr}.body p{min-height:0}.photo{height:156px}section{margin-top:26px}section>.row{display:block}section>.row p{margin-top:8px}h2{font-size:22px}.files{gap:22px}}
"""


def demo_index(base, idx):
    meta = read(base / "release.json")
    values = pd.read_csv(base / "reviewed.csv")
    aps = values[values.branch.eq("aps")].set_index("case")
    titles = {
        "A": "恒流保持",
        "short": "短时遮挡",
        "B": "慢泵云散",
        "C": "恒流与临时补投",
        "D": "慢泵与临时补投",
        "G": "五档库存联合筛查",
        "combined": "温流修正与双点改瞄",
        "E-time": "动作赶不上",
        "E-space": "仅 E1 能力不足",
        "W-all": "扩区后步长翻转",
        "W-guard": "扩区与联合复核",
        "T":"分批时机重排",
        "M":"在投镜的改瞄轨迹",
    }
    need(set(titles) == set(SPEC["showcase"]), "展示工况")

    def url(key, query=""):
        return "events/" + key + "/replay.html" + ("?" + esc(query) if query else "")

    def card(key, frame, title, text, value, unit, query):
        return (
            f'<a class="card" href="{url(key, query)}"><div class="photo">'
            + image(f"movieg/frame-{frame}.jpg", "", 840, "仿真镜场画面")
            + f'<span class="tag">CASE　{key}</span></div><div class="body"><div class="row"><h3>{title}</h3><div class="arrow">↗</div></div><p>{text}</p><div class="row"><strong>{value}</strong><span>{unit}</span></div></div></a>'
        )

    cards = "".join(
        [
            card(
                "A",
                371,
                "这片云经过，为什么没调镜？",
                "在投镜被云遮挡后，热流和盐温随之变化。恒定流量下原计划仍满足约束。",
                f(aps.loc["A", "changes"], 0),
                "额外调镜 / 面",
                "t=75",
            ),
            card(
                "B",
                566,
                "云散前，哪里会先越线？",
                "打开第 75 秒发布的预测，跟踪第 112 秒的 E1 原格。切换保持与 APS，检查两种余量。",
                f(aps.loc["B", "gain_mwh_th"], 4, True),
                "相对模拟预撤 / MWh(th)",
                "t=112&branch=hold&view=risk&issue=75",
            ),
            card(
                "G",
                946,
                "同一批镜子能覆盖五档盐量吗？",
                "逐档重放同一份 250 面镜单。比较五种等效库存和三种步长下的出口峰温。",
                f(aps.loc["G", "peak_c"], 3),
                "联合最不利温峰 / °C",
                "view=review",
            ),
        ]
    )
    tr = []
    for k in SPEC["showcase"]:
        t = aps.loc[k]
        need(t.id == idx[k], k)
        query = {"M":"view=slew","T":"view=timing"}.get(k,"")
        tr.append(
            f'<tr><td><span>{k}</span><a href="{url(k,query)}">{titles[k]} ↗</a></td><td>{ok(t.passed, "通过", "未通过")}</td><td>{f(t.min_online, 0)}</td><td>{f(t.min_left_kw_m2, 3, True)}</td><td>{f(t.peak_c, 3)}</td><td>{f(t.gain_mwh_th, 4, True)}</td><td><a href="{url(k, "view=compare")}">策略</a><a href="{url(k, "view=review")}">复核</a><a href="events/{k}/actions.csv">镜单</a></td></tr>'
        )
    fixed = read(base / "evidence/afd-batch/fixed.json")
    sweep = read(base / "evidence/afd-batch/sweep.json")
    paired = []
    for a, b in zip(fixed["rows"], sweep["rows"], strict=True):
        k = a["scenario"]
        need(k == b["scenario"] and a["config_digest"] == b["config_digest"], "工况不一致")
        for mode in ("fixed", "sweep"):
            need((base / f"afd/{mode}/{k}/replay.html").is_file(), k + " 独立回放")
        paired.append(
            f'<tr><td><b>{k}</b></td><td>{f(a["static_online"], 0)}</td><td>{f(a["static_left"], 3, True)}</td><td>{ok(a["static_pass"], "通过", "未通过")}</td><td>{f(b["static_online"], 0)}</td><td>{f(b["static_mw"], 3)}</td><td>{f(b["static_left"], 3, True)}</td><td><a href="afd/fixed/{k}/replay.html?view=static">固定复核</a><a href="afd/sweep/{k}/replay.html?view=static">重算复核</a></td></tr>'
        )
    resources = [
        (
            "计算与回放",
            [
                ("工程验收报告", "Hami-APS-V4.pdf", "PDF"),
                ("逐页浏览报告", "report.html", "HTML"),
                ("五问与复算记录", "report.md", "MD"),
                (f"完整加密判定 · {len(values)} 行", "reviewed.csv", "CSV"),
                ("场景与版本索引", "release.json", "JSON"),
                ("单事件报告示例", "evidence/event-report.html", "HTML"),
            ],
        ),
        (
            "日计划与逐镜数据",
            [
                ("原方案 · 127 个时刻", "days/base-schedule.zip", "ZIP"),
                ("额外预留 · 132 个时刻", "days/buffer-schedule.zip", "ZIP"),
                ("同刻积分与换单对照", "days/paired.csv", "CSV"),
                ("112 秒越线格坐标", "evidence/receiver/B112-over.csv", "CSV"),
                ("整圈余量 · 两策略全量", "evidence/receiver/B112.csv.gz", "GZ"),
                ("热点逐镜贡献", "evidence/independent/hotspot_sources.csv", "CSV"),
            ],
        ),
        (
            "执行与转动",
            [
                ("V3 复算配对", "evidence/legacy/paired.csv", "CSV"),
                ("泵控制刷新", "evidence/sampler/results.csv", "CSV"),
                ("分批与温峰", "evidence/paced/G/summary.csv", "CSV"),
                ("12 面镜的法向与瞄准位置", "events/M/motion.csv", "CSV"),
                ("最紧格逐镜复算", "evidence/slew/witness.csv", "CSV"),
                ("回瞄时间扰动", "evidence/slew/delay.csv", "CSV"),
            ],
        ),
        (
            "工程核对",
            [
                ("V3 组会八图", "evidence/V3/figures/Hami-APS-V3.pdf", "PDF"),
                ("敏感性试验 · 202 行", "evidence/sensitivity/results.csv", "CSV"),
                ("逐面撤镜与库存", "evidence/prefix/samples.csv", "CSV"),
                ("临界步长与连续目标", "evidence/prefix/convergence.csv", "CSV"),
                ("附加 270 次复核", "evidence/substeps/samples.csv", "CSV"),
                ("待补设备数据", "evidence/V3/physical_limits_pending.csv", "CSV"),
            ],
        ),
    ]
    out = []
    for title, rows in resources:
        out.append(
            "<div><h3>"
            + title
            + "</h3>"
            + "".join(f'<a class="row" href="{p}"><span>{n}</span><b>{kind} ↗</b></a>' for n, p, kind in rows)
            + "</div>"
        )
    for k in titles:
        need((base / f"events/{k}/actions.csv").is_file(), "动作清单")
    for _, rows in resources:
        for _, filename, _ in rows:
            need((base / filename).is_file(), filename)
    logo = '<svg width="38" height="38" viewBox="0 0 40 40" xmlns="http://www.w3.org/2000/svg"><g fill="none" stroke="#65e6d5" stroke-width="2.4" stroke-linecap="round"><path d="M3 23 Q20 17 37 23 M5 28 Q20 22 35 28 M8 33 Q20 28 32 33 M13 37 Q20 34 27 37"/><path stroke="#ffb764" d="M5 17 L2 16 M10 11 L7 8 M16 7 L15 4 M24 7 L25 4 M30 11 L33 8 M35 17 L38 16"/></g><path fill="#ffb764" d="M11 17.8 A9 9 0 0 1 29 17.8 Q20 16 11 17.8"/></svg>'
    text = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>哈密一期 APS　｜　内部离线演示</title><style>{INDEX_STYLE}</style></head>
<body id="top"><header><div class="layout hbar"><a href="#top" class="identity">{logo}<div><strong>哈密一期 <span>APS</span></strong><small>HAMI / DIGITAL TWIN</small></div></a><nav><a href="#demo">三段演示</a><a href="#runs">工况库</a><a href="#afd">限值对照</a><a href="#docs">工程资料</a></nav><span class="safe">离线归档　4.0</span></div></header>
<main class="layout">
<div class="hero">{image("movieg/frame-73.jpg", "", 1680, "仿真场景中的定日镜与吸热塔")}<div><div class="kicker">HAMI　 /　 01　　 APS 4.0</div>
<h1>云散之前，<br>哪些镜子还能留？</h1><p>让同一片云经过哈密镜场。对照两条盐路的温度与流量，<br>从预测越线的管屏，找到需要提前调整的镜子。</p>
<div class="actions"><a class="btn primary" href="{url("B", "t=75")}">进入三维镜场　↗</a><a class="btn" href="{url("G", "view=compare")}">比较三种策略</a></div></div><span class="tag">BLENDER　/　G　·　模拟场景</span></div>
<p class="disclaimer">{NOTE}。仅限内部复盘。可断网播放，重新计算与离线渲染需启动本机工程服务。</p>
<section id="demo"><div class="row"><h2>三段演示</h2><p>从保持、干预到联合复核　·　同一云影与初始镜单</p></div><div class="cards">{cards}</div></section>
<section><div class="row"><h2>同一动作，两种回放</h2><p>分批时机与回瞄光路　·　左右对照</p></div>
<div class="cards" style="grid-template-columns:repeat(auto-fit,minmax(min(360px,100%),1fr))">
<a class="card" href="{url('T','view=timing')}"><div class="photo">{image("moviet/engineering-38.4.jpg","",900,"分批动作")}</div><div class="body"><h3>分批时机　/　追踪 W8 出口 ↗</h3><p>每秒 11 面镜，调度提前 15 秒。定位到原时机出口峰温。</p></div></a>
<a class="card" href="{url('M','view=slew')}"><div class="photo">{image("moviem/engineering-36.jpg","",900,"回瞄途中")}</div><div class="body"><h3>回瞄途中　/　跟踪同一格 ↗</h3><p>观察 12 面镜始终在投时，运动中的光斑如何改变局部余量。</p></div></a>
</div></section>
<section id="runs"><div class="row"><h2>工况库</h2><p>{len(titles)} 个事件回放　·　<a class="link" href="outcomes.csv">下载 {len(pd.read_csv(base/"outcomes.csv"))} 条策略对照 ↓</a></p></div>
<div class="scroll"><table><thead><tr><th>进入三维回放</th><th>APS 复核</th><th>最低在投 / 面</th><th>最低余量 / kW/m²</th><th>峰温 / °C</th><th>增量 / MWh(th)</th><th>资料</th></tr></thead><tbody>{"".join(tr)}</tbody></table></div>
<p class="disclaimer">余量为逐格复核余量，峰温取两路出口较高值。G、T 与 W-guard 显示五档联合包络，其余按名义库存。仅在同一事件内与模拟保守方案比较，未通过的组合用横线标记。W-guard 放宽了投撤许可，现场并发能力尚待确认。</p></section>
<section id="afd"><div class="row"><h2>AFD 限值对照</h2><p>六个预设　·　<a class="link" href="evidence/afd-batch/fixed.csv">固定镜单 ↓</a>　<a class="link" href="evidence/afd-batch/sweep.csv">重算起点 ↓</a>　<a class="link" href="evidence/afd-batch/grids.csv">逐网格核验 ↓</a></p></div>
<div class="scroll"><table><thead><tr><th>预设</th><th>固定镜数</th><th>固定余量</th><th>原单静态</th><th>重算镜数</th><th>重算 MW</th><th>重算余量</th><th>三维回放</th></tr></thead><tbody>{"".join(paired)}</tbody></table></div>
<p class="disclaimer">六条假设曲线应用于 16 屏，关闭热状态修正，保持日照与慢泵设置。表中余量取整镜静态最小值，单位 kW/m²。跨档位功率差仅用于敏感性分析。</p></section>
<section id="docs"><div class="row"><h2>工程资料</h2><p>核心事件 {len(meta["experiments"])} 组　·　预期拒绝 {len(meta["rejected"])} 组</p></div><div class="files">{"".join(out)}</div></section>
<footer>工程镜位、KKS 与运行依据仅供内部研究。复核表 reviewed.csv 包含加密判定，comparison.csv 保存原步长结果。影片与编辑场景单独交付。</footer>
</main></body></html>"""
    (base / "index.html").write_text(text, encoding="utf8")


def md_table(head, rows):
    def line(v):
        return "| " + " | ".join(str(i).replace("|", "／").replace("\n", " ") for i in v) + " |"

    return "\n".join([line(head), line(["---"] * len(head)), *(line(r) for r in rows)])


def named(m):
    return "通过" if m else "未通过"


def markdown(s):
    H = s.s("B", "hold")
    G = s.s("G")
    p = s.stat
    info = s.pair
    out = []
    add = out.append
    add("""# 哈密一期 APS 4.0 工程验收与复算记录

**模拟 AFD，仅用于研究，未经哈密厂方核准。** ① V3 B00 增加的 56.994 MW 主要由 2,412 面新增镜贡献，共同镜反而少收 11.283 MW。② V3 E1-B00 逐镜 H2 对 H1 增加 2.116570 MW，少撤 71 面，H7 再增 0.422590 MW。本轮 V4 双点对分组单点增加 2.726977 MW，多投 92 面。③ 本轮慢泵 B 可提前干预，保持时约 111.824 s 首次越过复核线。若等 104 s 开始云散才发出 8 s 指令，时间不够。大云影 E-space 仅调 E1 也不够。④ V3 原基准在全场 S1-P3、S2-P3 下失效，按各档重算功率从 279.964 增至 352.116 MW。S3 五形状相差约 6.925 MW，另两个宽松样点 1,800 与 2,100 kW/m² 都为 355.992 MW。⑤ V3 F-fixed 加温度修正后最紧屏由 W1 移到 E5。V4 B 的流量修正使 E1 早于下游 W8 触线。库存、预测时钟与泵目标采样都影响动作边界。上述数值均为模型结果。

[验收图册](Hami-APS-V4.pdf)　·　[逐页浏览](report.html)　·　[各策略加密判定](reviewed.csv)　·　[归档与摘要](release.json)

本机根目录为项目 csp-aps。V4 结果根为 `results/hami_v4/`，下文的 runs、validation、days、films、audits、scope、sensitivity、delivery 都相对此目录。V3 对照位于 `results/hami_v3/`。离线演示包已复制代表事件至 `events/`，限值对照在 `afd/`，独立复核在 `evidence/`，日计划在 `days/`。影片、源码和离线安装轮包另存。所有事件均无设备下发接口。

## 1　已完成的改动与工程取舍

- **本轮已复算**。围绕 V4 同一场景贯通静态、逐镜光学、预测发布、滚动动作、热工、3D、影片与导出。15 s 评估一次，向前推演 180 s。控制台沿用 16 屏全场复核，区分动作请求、送达、生效前后与回执。旧场景保留，输入改变必须重算。缺片、摘要错配和无法评估有独立状态。
- **工程来源**。以 12 月 10 日进展目录下校订转写、镜位表、DOCX 的图 1 与布局图中匹配点为依据，结合 12 月 18 日规划及用户所述泵恢复、保守撤镜、屏内横向差异与展示需求。未取得原始音频、原概念片或概念工程。三维画面和影片使用本地计算生成。建模依据见 `docs/HAMI-SOURCES.md`。
- **历史对照**。B00、E1-B00、D0 至 D4、V3 的五档五型、M01 和十项验算均引用既有文件。已核对对应数表。另在独立目录完成 V3 全矩阵复算。保留原始数表和复算差异。原报告的 323.092、266.098 MW 仅保留为低精度参考。
- **当前只做 APS**。晴空单日按时刻给起点。动态继承具体的分时镜单。均匀度及相邻单元差异用于诊断。年度计算、启动预热、自动下发、全场多点联合最优求解均未列入本版。""")
    add(
        md_table(
            ["模块", "实际位置", "作用"],
            [
                [
                    "配置与镜单",
                    "cases/hami_v4、src/cspaps/hami_v4/spec.py、plans.py",
                    "场景解析、输入与镜单摘要、双点细化、旧方法复用",
                ],
                ["日计划", "day.py、day_export.py", "晴空基准、临界区间细分、提前换单、NPZ 与逐时 CSV"],
                ["光学和云影", "sky.py、field.py", "逐镜 DNI、全场叠加、三网格与候选镜单"],
                [
                    "热工和决策",
                    "physics.py、inventory.py、dispatch.py",
                    "泵响应、两路串联、分支热历史、预排与恢复、多库存",
                ],
                [
                    "归档",
                    "archive.py、exchange.py、legacy.py、refine.py",
                    "结果校验、V3 恢复、加密判定、离线回放",
                ],
                [
                    "界面",
                    "hami_dashboard.py、hami_v4/server.py、data/twin/",
                    "首页、WebGL 镜场、受热图、贡献追踪、同步视窗、报告与机位",
                ],
                [
                    "成片",
                    "movie.py、compose.py、shots.py、scripts/hami_v4_blender.py",
                    "离线渲染、时钟、配乐、工程和展示双版本",
                ],
                [
                    "验证",
                    "scripts/check_hami_v4_*、tests/test_hami_v4.py",
                    "复算、浏览器联调、密网、独立积分、冻结指令与边界扫描",
                ],
                [
                    "交付",
                    "scripts/report_hami_v4.py、render_hami_v4_report.cjs、package_hami_v4.py",
                    "生成工程资料、离线包、逐项校验",
                ],
            ],
        )
    )
    add(f"""## 2　如何复算

基线分支 `fix/layout-worker-memory`，提交 `{SPEC["reference"]}`，工作树在本轮前已有未提交修改，提交号本身无法还原当前实现。V4 本次报告所见数值代码摘要为 `{source_hash()}`。原始运行各有自己的 source_hash，见 release.json。仿真调度不作随机抽样。静态沿用 V3 组合、LP、整镜修复和复核。HiGHS 由 SciPy 调用，BLAS 与 NUMBA 设为单线程。主仿真使用 CPU，渲染可独立占用已检查空闲显存的设备。CPU 24 线程，内存约 251 GiB，8 张 RTX 2080 Ti。各次渲染按显存、内存、负载与任务上限选择显卡，M 使用 8 张，渲染共享 6 个逻辑核。驱动工具版本不一致时经 CuPy 检查，未能可靠检查时回退 CPU。

运行命令及授权数据恢复见 `docs/HAMI-V4.md`。核心离线包解压后先安装，Linux x86_64 和 CPython 3.11。以下为项目内复算入口，重算会分配全新编号。完整审计、研究图册和打包还需全部原始运行目录与完整开发依赖。

```bash
bash scripts/run_hami_v4.sh gui --port 8765
bash scripts/run_hami_v4.sh run --case B
bash scripts/run_hami_v4.sh run --case G
bash scripts/run_hami_v4.sh run --case combined
bash scripts/run_hami_v4.sh run --case W-guard
bash scripts/run_hami_v4.sh audit
bash scripts/run_hami_v4.sh sensitivity
bash scripts/run_hami_v4.sh day --day-buffer 2
bash scripts/run_hami_v4.sh refine {s.ids["G"]}
bash scripts/run_hami_v4.sh timeline {s.ids["G"]} --trial {s.runs["T"]["pacing"]["trial"]} --pace {s.runs["T"]["pacing"]["pace"]}
bash scripts/run_hami_v4.sh slew {s.ids["combined"]}
bash scripts/run_hami_v4.sh render {s.ids["G"]} --config cases/hami_v4/film.json
bash scripts/run_hami_v4.sh render {s.ids["T"]} --config cases/hami_v4/film-paced.json
bash scripts/run_hami_v4.sh render {s.ids["M"]} --config cases/hami_v4/film-slew.json
export PYTHONPATH="$PWD/src"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
.venv/bin/python -m pytest -q tests/test_hami_v4.py
HAMI_VALIDATION_DIR="$PWD/results/hami_v4/validation" bash scripts/run_hami_v3.sh project-test --workers 2
node scripts/check_hami_v4_ui.cjs 8765
.venv/bin/python scripts/check_hami_v4_film.py
node scripts/check_hami_v4_film.cjs 8765
```

完整组会资料的 V3 入口是 `bash scripts/run_hami_v3.sh minimal` 和 `bash scripts/run_hami_v3.sh full --workers 4`。在新目录或已有备份的研究副本中运行。原 3,498 行研究表保持不动。

## 3　模型与工程输入

镜场原 XLSX 14,564 条，剔除已移走 4 面及待定 60 面，余 14,500 面，全按 KKS 关联。DWG 中匹配 14,560 个剔除移走镜后的位置。说明书为 14,366 面，相差 134 面，待核对。按 00 环拟合塔心格网东 416501.5000 m、北 4831770.0001 m，暂取端板高程中位数 713.9787 m 为本地标高零点，转心偏移 +4.62 m。北起顺时针为正，近似真北下 E1 有 1,290 面，格网北下 1,261 面，306 面镜换区。直径 14.15 m，受热高度 15.69 m，中心高 200 m。方位、转心和安装号需竣工图确认。镜面有效面积 48.5 m²、反射比 0.93。理想中心命中，保留光斑宽度和跨屏叠加。未引入随机指向偏移。镜间遮挡和真实光斑形状待校准。

A 路 E1 → E2 → E3 → E4 → W5 → W6 → W7 → W8。B 路 W1 → W2 → W3 → W4 → E5 → E6 → E7 → E8。支路名称为模型标签。入口 290 °C，初始各路 426.8 kg/s，逐屏全混，末屏分别检查 565 °C。额定点 356 MW 与总流量 853.6 kg/s 推得 417.1 kJ/kg。80% 点 285 MW 与 719.4 kg/s 推得 396.2 kJ/kg，保留并待核。未另建管壁蓄热、风损及偏流。每屏 1,500 至 2,500 kg 对应 3.51 至 5.86 s 的单屏特征时间。

每镜可选一个允许目标或撤出。静态目标 `P_abs = 10⁻³ Σ α A_g FD_g`，单位 MW。先叠加所有分区的光斑，FD、AFD 均为圆柱有效受热面上的入射点值，单位 kW/m²。原始物理余量为 `AFD − FD`，工作线 `0.938 AFD`，整镜硬复核线 `0.95 AFD`，复核余量 `0.95 AFD − FD`。吸收率 0.95 仅用于积分。每格按未舍入值判定，等于边界通过。零上限直接查正入射，限值出域或来源缺失时不回退。

预设 `S3-P0` 为常数 1,000。S1 至 S5 的标称值依次为 700、850、1,000、1,150、1,300。定义 ξ = 2u − 1，u 为相对高度。P0 为 1，P1 与 P2 为 1 ± βξ，P3 与 P4 为 1 ± β(1−3ξ²)/2。β 默认 0.10。空间曲线按物理面积归一。温度与流量修正按选择乘以 1 − aθ 和 1 − b(1−r)。θ = (逐屏进出口均温 − 290)/275，r = 分路流量/426.8，θ 应落在 0 到 1，r 应落在 0.25 到 1，a 与 b 默认 0.10。单屏修正以外的背景默认 S3-P0。

B 的晴空基准为北京时间 2026-06-21 13:42，DNI 800 W/m²，静态镜单 `{p["plan_id"]}`，输入 `{p["input_id"]}`。仅 E1 随 A 路流量修正。云影半径 410 m，最大衰减 90%，以 9 m/s 向东，62 s 中心在塔东 170、北 720 m。逐镜天气节点间线性插值。104 至 112 s 恢复，短事件内固定太阳。泵目标随基准分路负荷，最低为晴空的 25%，属于外生策略。模拟慢泵滞后 9 s，增流 0.55、降流 2.2 kg/s²。动态先审查保持，再比较暂缓、改瞄、投撤、联合动作。各候选的热历史从同一周期状态复制。只有实际动作推进主时间轴。按秒积分功率并除以 3,600，硬约束、有效域和恢复终态均通过方可比较热量。

## 4　关键数值与证据

### 静态与 V3 来源归因

V3 `mirror_power_delta.csv` 中共同投入 11,227 面，变化 −11.283112 MW。仅 APS 2,412 面贡献 +68.277373 MW，居中独有为零。B00 连续解略超工作线约 5×10⁻⁷ kW/m²。V3 E1-B00 H1、H2、H7 在固定其他 15 区下分别为 323.702653、325.819224、326.241813 MW。H2 与 H1 差 2.116570 MW。V4 的单点基准为分组方案 {p["single"]["power_mw"]:.6f} MW，{p["single"]["online"]} 面。双点 {p["power_mw"]:.6f} MW，{p["online"]} 面。E1 在投 {p["e1"]} 面，标高 {p["heights"][0]:.6f} m 和 {p["heights"][1]:.6f} m。两组差值的参照算法不同。""")
    add(
        md_table(
            ["网格", "吸收 MW", "峰值", "屏", "方位 °", "标高 m", "工作余量", "复核余量", "整镜检查"],
            [
                [
                    z.grid,
                    f(z.power_mw, 6),
                    f(z.q, 6),
                    z.q_panel,
                    f(z.q_az_deg, 5),
                    f(z.q_z_m, 5),
                    f(z.work_left, 6, True),
                    f(z.left, 6, True),
                    named(z.check_pass),
                ]
                for z in s.grid.itertuples()
            ],
        )
    )
    add("""V3 M01 在移动云影旧峰值帧整体放大入射 1%，384×96 峰值从 940.68982 升到 950.096718，768×192 复核余量为 −0.720388 kW/m²。重选后由 13,903 面降至 13,867 面，吸收功率从 315.377423 降到 314.307257 MW。见 `moving_perturbations.csv`。后续独立测量镜形与光学宽度，当前按用户设定保持中心命中。

### 112 秒同格试验

固定 B 的 E1 审计点，方位 11.484375°、标高 196.772109375 m，网格 768×192，原始单元 43032。A 和 C 恒流，B 和 D 慢泵，C/D 增投 27 面。表内 FD 和余量均用 kW/m²。""")
    add(
        md_table(
            ["工况", "分支", "FD", "AFD", "复核线", "原始余量", "复核余量", "全场最小"],
            [
                [
                    r.name,
                    r.branch,
                    *[f(v, 6) for v in (r.fd, r.afd, r.check, r.raw_left, r.check_left, r.min_all)],
                ]
                for r in s.four.itertuples()
            ],
        )
    )
    add(f"""见 `validation/independent/same_cell_112.csv`、`issue75.csv`、`hotspot_sources.csv` 与 `validation/receiver/B112.csv.gz`。第 75 秒已预测到保持原单会在 {H["first_optical"]:.6f} s 首先触线。相同物理格的 125 面释放 {s.independent["released"]:.6f} kW/m²。该秒 768×192 网格有 17 格越线，干预后为 0。新最紧位置在 W3。C/D 的新增 27 面贡献 {s.independent["additional"]:.6f} kW/m²。B 保持超过复核线 {H["optical_s"]:.6f} s，原始 AFD 超限为 0 s。W8 在 {H["first_temperature"]:.6f} s 超温，峰值 {H["peak_a"]:.6f} °C 出现在 {H["peak_a_s"]:.0f} s。即使关闭状态修正，B-fixed 保持仍会超温。

### 保持、保守与调度

表内为原始步长下名义库存的诊断数值，最后一列按该事件要求的库存范围及后续固定动作加密判定。G 与 W-guard 需五档同时通过。表中跨工况不互算收益。""")
    modes = ("hold", "conservative", "aps")
    add(
        md_table(
            [
                "工况",
                "分支",
                "平均面数",
                "最低面数",
                "最大 FD/AFD %",
                "最小余量",
                "光学超限 s",
                "出口超温 s",
                "W8 °C",
                "E8 °C",
                "热量 MWh(th)",
                "复核",
            ],
            [
                [
                    k,
                    m,
                    f(r["mean_online"], 1),
                    f(r["min_online"], 0),
                    f(r["max_afd"] * 100),
                    f(r["min_left"]),
                    f(r["optical_s"]),
                    f(r["temperature_s"]),
                    f(r["peak_a"]),
                    f(r["peak_b"]),
                    f(r["energy"], 6),
                    named(s.u(k, m)["passed"]),
                ]
                for k in ("A", "B", "G", "combined", "W-all", "W-guard")
                for m in modes
                for r in [s.s(k, m)]
            ],
        )
    )
    add(f"""- A 保持 13,731 面，额外调镜 0。另有 short，整段 {s.s("short")["energy"]:.6f} MWh(th)，额外动作同样为零。
- B 先在 75 s 请求、83 s 生效，撤出 125 面。150 s 请求、158 s 恢复。回执比生效晚 0.2 s。相对 E1 在投镜预撤 60% 的模拟策略，最低保留多 633 面，增量 {s.cost("B"):.9f} MWh(th)。同一 125 面在 0.25 s 步长、1,500 和 1,750 kg/屏下的峰温分别为 567.623 与 566.091 °C，不能覆盖未知库存。
- G 固定一批 250 面，90 s 请求、98 s 撤出、135 s 请求、143 s 恢复。五档与三个步长共 15 组通过。最不利温峰 {s.u("G")["peak_c"]:.6f} °C，名义热量 {G["energy"]:.9f} MWh(th)，可比增量 {s.cost("G"):.9f} MWh(th)。
- combined 为 S2-P1 加两项状态修正，12 面从 196.515132 改到 206 m 再恢复，共 24 面次，无撤镜。名义通过，未覆盖全部五档。
- 8 s 只表示模拟请求至端点生效，期间使用旧光斑。未校核连续扫掠或实际并发吞吐。真实 CPU 耗时、仿真时钟以及预测发布与有效时间分别存档。

### 单因素与给定次序的动作边界

`{SPEC["sensitivity"]}` 的 202 行包含短步长、五档库存、提前云散、泵爬坡、时延和预撤比例。B 同一套 APS 的对照增量在预撤 10% 时为 0.050798 MWh(th)，60% 时为 0.523698 MWh(th)。8% 预撤出口超温，禁止比较。早散 6 s 会让原动作在 W8 达到 566.442 °C，而滚动重算后名义为 564.974 °C。

已知预测时，延迟扫描 1、4、8、12、15、20、30、45、60、75、90、100、105、110、111 s 通过，112、115、145 s 未通过。111 s 样本从第 0 秒就已发出请求。若只在第 104 s 发现云散，到越线仅有 7.824 s，还要扣除采样、研判与通信。原归档 S5-P3 D1 采样前 1 ms 阶跃的 9.890 s 仅属于该例，不能移用到本次事件。

`validation/prefix/` 中依次撤出固定次序的前 N 面。前 40 面按 E1 风险格贡献，余者按固定镜号顺序规则，保留 KKS。固定 B 和 G 各自的执行时刻，共做 {s.prefix["checks"]} 次筛查。每个更短镜单至少有一次明确违反约束。要求原步长和后续步长全部通过，B 名义库存最短 122 面、G 联合最短 223 面。仅限定在该顺序与时刻，不证明任意选镜和改瞄的全局下界。

在相同天气节点按整张镜单直接重叠加三套网格。另用延迟后的连续目标、限速斜坡与独立 DOP853 试算。六份镜单共 {s.conv["checks"]} 条加密记录，步长减至 1/256 s 时，两路峰温最大差 {max(t["max_temp_diff"] for t in s.conv["results"]):.6f} °C。原来未通过的 121 与 222 面在更细的步长会翻转。建议团队保留 125 与 250 面演示动作，等待泵曲线与实际执行记录。""")
    add(
        md_table(
            ["工况", "镜数", "原步长 s", "原步长峰温", "1/256 s 峰温", "连续目标峰温", "原步长通过"],
            [
                [
                    r["case"],
                    r["n"],
                    r["nominal_dt"],
                    f(r["nominal_peak"], 6),
                    f(r["fine_peak"], 6),
                    f(r["continuous_peak"], 6),
                    named(r["min_fail_dt"] is None),
                ]
                for r in s.conv["results"]
            ],
        )
    )

    add(f"""### V4 全屏 AFD 假设的敏感性

固定试验 `{s.fixed["id"]}` 取 B 的晴空镜单 {p["plan_id"]}。重算试验 `{s.sweep["id"]}` 逐档单独求起点并运行调度。均为 6 月 21 日 13:42、DNI 800 W/m²、慢泵、全 16 屏、β = 0.10、固定 AFD、名义 2,000 kg/屏。各档重新按相同规则求晴空稳态，目标流量随各自基准负荷比例变化。每行复核 16 屏和两条盐路。固定列只看起点的静态余量，动态同镜单保持和干预分支在原运行归档中。温峰取重算后 APS 在名义库存上加密校验的包络。不同限值下不计算调度收益。""")
    add(
        md_table(
            [
                "预设",
                "原单余量 kW/m²",
                "重算投入",
                "重算 MW",
                "重算余量 kW/m²",
                "峰温 °C",
                "事件",
                "固定运行",
                "重算运行",
            ],
            [
                [
                    n["scenario"],
                    f(o["static_left"], 5, True),
                    n["static_online"],
                    f(n["static_mw"], 6),
                    f(n["static_left"], 5, True),
                    f(n["peak_c"], 5),
                    named(n["passed"]),
                    o["run_id"],
                    n["run_id"],
                ]
                for o, n in zip(s.fixed["rows"], s.sweep["rows"], strict=True)
            ],
        )
    )
    add(
        f"""命令为 `bash scripts/run_hami_v4.sh batch --config cases/hami_v4/afd-fixed.json` 和 `bash scripts/run_hami_v4.sh batch --config cases/hami_v4/afd-sweep.json`。详见 `validation/afd-batch/`。两种起点 × 6 预设 × 3 网格，解析式独立查验 {s.afdcheck["cells"]:,} 个网格值。限值最大差 {s.afdcheck["max_limit_error"]:.3g} kW/m²。浏览器 6 组重算和 3 组固定与独立命令行比对了完整场景及各次加密复核。只跳过任务号、实耗和压缩数组容器摘要。异常注入 `{SPEC["batches"]["invalid"]}` 的中间项 S6-P3 无法评估，前后两项正常完成。批次归档与核心 {len(s.runs)} 个事件及 {len(s.summary)} 条分支表分开统计。"""
    )

    add(f"""### 晴空单日

第一份为 `{SPEC["days"]["base"]}`，额外目标 0。第二份为 `{SPEC["days"]["buffer"]}`，把点间预留 2 kW/m² 用到每轮细分、现有镜单与提前切换比较。两份均以 53 个 15 分钟时刻开始，按太阳高度至少 10° 筛选。中间试算 `{SPEC["days"]["advance"]}` 只在末段试提前换单，仍有区间不足 2 kW/m²。保留中间记录，未将其充当改进方案。

基准 08:22:30 旧单 W3 余量仅 +0.003861 kW/m²。所有被替代的旧检查都保留，实际执行镜单按摘要和逐个 KKS 重新读取。至少检查每段中点及切换前左右极限，并在 ≤30 s 步距按实际时刻、太阳矢量和 DNI 独立求三网格与双路稳态。日计划不含换单过程中连续镜面转动和动态热库存。""")
    if info:
        add(
            md_table(
                ["单日校核", "原方案", "预留目标 2"],
                [
                    [name, *[f(info[k][col], digits) for k in ("base", "buffer")]]
                    for name, col, digits in [
                        ("参考时刻", "rows", 0),
                        ("逐镜项", "entries", 0),
                        ("提前换单区间", "applied", 0),
                        ("区间检查含被替代项", "checks", 0),
                        ("被替代的失败项", "replaced_failures", 0),
                        ("最终有效区间检查", "active_intervals", 0),
                        ("未解决", "unresolved", 0),
                        ("密网状态", "points", 0),
                        ("最紧余量 kW/m²", "minimum_left", 6),
                        ("出口峰温 °C", "hottest_c", 6),
                        ("投撤面次", "on_off_changes", 0),
                        ("改瞄面次", "reaims", 0),
                        ("平均在投", "mean_mirrors", 3),
                        ("热量 MWh(th)", "energy_mwh_th", 8),
                    ]
                ],
            )
        )
        if info["comparable"]:
            add(
                f"两份结果的初始场景、DNI 和 KKS 一致，共 {info['instants']} 个相同时刻。按切换后右值到下次切换前左值分段积分 {info['integral_hours']:.1f} 小时。新方案相对原案 {f(info['delta_mwh_th'], 8, True)} MWh(th)，约 {f(info['delta_percent'], 7, True)}%。见 `validation/dense/paired.json` 与 `paired.csv`。"
            )
        else:
            add("未同时满足点间目标，热量仅供诊断。")
    add(f"""## 5　失败案例、数值检查和证据范围

- **E-time** 在 145 s 才能执行第一批，晚于首次越线。**E-space** 的大云影让 W1 先越线，只撤 E1 后仍有下游 E8 超温。**partial** 未恢复，截断。均没有可比收益。
- **扩区**。仅扩大投撤权限，改瞄仍为 E1。360 s 未充分恢复，另开 900 s。现有 E1 或三区候选未解决。W-all 在 0.25 s 初筛为 564.987950 °C，固定时刻缩至 0.125 s 为 565.189065 °C，0.0625 s 为 565.163905 °C，1/128 s 为 565.189058 °C。`comparison.csv` 维持初算值，`reviewed.csv` 屏蔽收益。W-guard 联合档初始审计 15 组最不利峰 {s.u("W-guard")["peak_c"]:.6f} °C、最低复核余量 {s.u("W-guard")["min_left"]:.6f} kW/m²，最低在投 8,239 面，98 s 撤出 5,492 面后逐批恢复到 413 s。相对 60% 全场模拟预撤增量 {s.cost("W-guard"):.6f} MWh(th)，未验证现场能否并行执行。
- **拒绝计算**。输入过期、预算不足或状态出域时只保留失败文件，错配分支、编号与摘要的校验另存于 `audits/{SPEC["audit"]}/checks.json`。求解失败和物理不可行分别记录。""")
    add(
        md_table(
            ["拒绝项", "编号", "类别", "记录原因"],
            [[k, t["id"], t["kind"], t["reason"]] for k, t in s.failed.items()],
        )
    )
    add("### 十项验算　V3 归档逐条读取")
    add(
        md_table(
            ["原试验", "核对项", "条件", "程序记录", "判定"],
            [[t.experiment, t.item, t.condition, t.actual, named(t.ok)] for t in s.formula.itertuples()],
        )
    )
    add(f"""### 本轮试验索引

`{SPEC["audit"]}` 的 {len(s.fails)} 项判断全部通过。基础批次 38 份事件及 3 次预期拒绝，扩区增加 9 个归档，泵刷新试验增加 5 个，另有 T、M 两个派生事件，总计 {len(s.runs)} 个事件、{len(s.summary)} 条分支。每个事件保留保持、模拟保守和 APS 三分支，T 和 M 另保留原时机或到位切换对照。表中最小余量、峰温及判定采用固定动作复核的全组极值。常规工况取名义库存，联合工况含五档。热量保持原始步长记录。原分支和对照同时通过且策略允许比较时才给出差值。""")
    add(
        md_table(
            [
                "工况",
                "编号",
                "APS 判定",
                "余量 kW/m²",
                "峰温 °C",
                "最低在投",
                "能量 MWh(th)",
                "增量 MWh(th)",
                "任务 s",
                "最长轮次 s",
            ],
            [
                [
                    k,
                    s.ids[k],
                    named(t["passed"]),
                    f(t["min_left_kw_m2"], 4, True),
                    f(t["peak_c"], 4),
                    f(t["min_online"], 0),
                    f(t["energy_mwh_th"], 6),
                    f(t["gain_mwh_th"], 6, True),
                    f(s.speed[k]["total_s"]),
                    f(s.speed[k]["round_max"], 4),
                ]
                for k in s.runs
                for t in [s.aps_result(k)]
            ],
        )
    )
    add("### 独立复核和回归")
    mx = s.independent["maximum"]
    add(f"""- 直接叠加 {len(s.direct)} 个时刻，每个时刻计算 192×48、384×96、768×192。FD 最大差 {s.direct.d_fd.abs().max():.4g} kW/m²，复核余量差 {s.direct.d_left.abs().max():.4g} kW/m²。另有 {s.cont["direct"]} 组边界试算的整镜三网格，见 `validation/prefix/boundary-direct.csv`。
- 21 个事件、{s.independent["branches"]} 条分支，用展示热图重新积分并按独立矩阵指数求两路出口和逐屏焓升。最大温差 {mx["max_temperature_error_C"]:.4g} °C，单步单屏最大能量残差 {mx["max_balance_error_J"]:.4g} J，事件热量差 {mx["integral_error_mwh"]:.4g} MWh。该结果核对数值模型及单位守恒，不能替代现场测量。
- 固定已执行指令并加密，正式库共 {sum(len(r["records"]) for r in s.reviews.values())} 行。另对 A、B、G、combined、W-all 与 W-guard 做 1/32、1/64、1/128 s 加密，3 种策略与 5 档库存共 {s.extra["count"]} 条，18 个分支的合格状态与正式库一致。见 `validation/substeps/`。
- 全项目 50 份测试文件，{s.tests["tests"]} 项，0 失败、0 错误、0 跳过。V4 专项 {s.units["tests"]} 项属于其中一部分。浏览器从 S3-P0 切到 S1-P3 再返回，核对 60/112/180 s 实际限值、镜单与热图，验证新工况无旧视频回填与过期拦截。覆盖 6 种桌面视口和移动侧栏、回放、日计划继承、导出和 V3 静动态归档。
- 用源码包在空目录离线重装。B、G 从空的 V4 输出目录求解。T 从交付的 G、原分批和重排记录重建，M 从 combined 的既有指令重算运动。排除运行号、实测耗时与静态数组容器摘要后，逐镜、各分支、热图与场景内容相符。另核两套复核文件签名、逐样本数据与分支汇总。以重算的 G 在独立渲染环境另输出两版 2 s、640×360、12 fps 测试片。所有通过数仅代表程序和模型验收。
- 计算与渲染使用不同的资源队列。初次准备 Blender 时存在 Python 依赖兼容问题，已隔离环境，主程序 NumPy 2.4.6、Blender 4.5.4 使用 NumPy 1.26.4。首轮失败记录与重新生成的成片分别保留。""")
    add("## 6　影片、交付及待确认数据")
    if s.offline:
        add(md_table(["案例", "参考编号", "独立复算编号", "复核样本数", "场景比对摘要前 20 位"],
                     [[key, v["reference"], v["replay"], v["refinement"]["records"], v["canonical_sha256"][:20]]
                      for key,v in s.offline.items()]))
        add("对照文件见 `validation/install/zip-{B,G,T,M}.json`。安装后的控制台从同级 studio 读取 T、M，跳转证据见 `validation/install/studio/`。解压 demo 可离线查看 13 个代表事件与 12 个 AFD 对照回放。")
    add(
        md_table(
            [
                "事件",
                "影片编号",
                "时长 s",
                "宽度 px",
                "采样",
                "每版帧数",
                "含分屏源帧",
                "重开工程最大法向误差",
            ],
            [
                [
                    k,
                    v["id"],
                    v["seconds"],
                    v["width"],
                    v["spp"],
                    v["video_frames"],
                    v["frames"],
                    f"{v['max_normal_error']:.4g}",
                ]
                for k, v in s.films.items()
            ],
        )
    )
    if "M" in s.films:
        film = s.films["M"]
        test = film["decoded"]
        add(f"""五组双版影片共解码 {sum(2*x['video_frames'] for x in s.films.values()):,} 帧。打开 [M 第 {film['video_frame']} 帧]({film['frame_link']}) 后点“定位到三维”，将跳到 {film['jump']['time']} s 的同一机位及镜单。M 的 .blend 重开后对照了 {test['verified']:,} 条主画面与对照帧记录。最大法向误差 {test['max_normal_error']:.5g}，光路终点差 {test['tip_m']:.5g} m，镜头前方标注的最大投影差 {test['projection_px']:.6f} px。只验证场景读回的一致性。详见 `validation/films/`、`validation/film-ui-M.json`。""")
    add("""每个 `films/<运行号>/<影片号>/` 有工程片 engineering.mp4、精简展示片 show.mp4、editable.blend、clock.json、frames.csv、score.wav、摘要和分镜表。H.264 视频、AAC 音轨，成片均逐帧解码并检查浏览器跳转。三维镜场、热图和 Blender 读取同一次场景。抽样光束、环境与停镜姿态有示意处理。视频非匀速，按 clock.json 的仿真秒追溯。早期 A/B 的帧表含 NumPy 类型标记，studio 包补齐纯数字 clock-numeric.csv。

内部演示、内部复算源码、渲染环境、内部工程及展示影片按 demo、source、render、studio、show 分包，见 `delivery/SHA256SUMS`。每份包内还有逐文件摘要。demo、source、studio 含内部项目资料。show 移除内部算法、调度指标和逐镜文件，但仍能辨认场地布局，外发需另获授权。

**工程应用前必需**。取得签发 KKS 清册、塔心与标高基准、首屏方位、两路交叉顺序、屏内流向、并联管数、联箱与测点。取得厂方 AFD 定义、面积基准、有效域与版本，核实 N06625、外径 42.2 mm、壁厚 1.65 mm、热应力、腐蚀、壁温与盐膜温度依据。取得至少一次对时完整云事件的 DNI、云图、逐镜指令与回执、泵速、阀位、分路流量、盐温及恢复过程。确认通信吞吐、光斑扫掠、拒动、失联处置与保护联锁。

**可以先估算**。局部 AFD 形状、温度与流量系数、库存、泵延迟与爬坡、分路比例、塔基与转心偏移、吸收率、云形与控制时延仍作为带标签的研究输入。实际参数到位后再校准。相邻管热应力和风向散热只预留分析方向。现有 768×192 格距约 57.9×81.7 mm，无法替代逐管校核。单管 COMSOL、真实 DCS 及厂家核准数据未接入。""")
    add(execution_notes(s))
    return "\n\n".join(out) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--draft", action="store_true")
    args = parser.parse_args()
    limit()
    folder = args.output if args.output else (OUT / "validation/draft" if args.draft else DST)
    need(not args.draft or folder.resolve() != DST.resolve(), "草稿不得覆盖发布目录")
    folder.mkdir(exist_ok=True, parents=True)
    s = Study(args.draft)
    doc = build(s)
    result = markdown(s)
    (folder / "report.html").write_text(doc, encoding="utf8")
    (folder / "report.md").write_text(result, encoding="utf8")
    info = s.export(folder)
    print(folder, info["review_rows"], info["validation"]["project"], len(doc), len(result))


if __name__ == "__main__":
    main()
