#!/usr/bin/env python3
"""Package the verified Blender views and make a narrated-by-data APS review film."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess

from PIL import Image, ImageDraw, ImageFont

from cspaps.hami_files import read_table, result_digest, REPLAY_FILES

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN = ROOT / "results" / "hami_aps"
SCENARIOS = {"moving": "移动云影", "sudden": "突发云散"}
GREEN, WHITE, LIGHT, AMBER, BLUE = "#67efd1", "#ecf6ff", "#a1bace", "#ffbf61", "#93bfff"


def get_font(size, name="Noto Sans CJK SC"):
    font = subprocess.check_output(["fc-match", "-f", "%{file}", name], text=True)
    return ImageFont.truetype(font, size)


def encode_images(folder, path, count, expected):
    info = json.loads((folder / "render.json").read_text())
    if info["digest"] != expected or info["count"] != count:
        raise ValueError("渲染与仿真批次不一致")
    path.mkdir(exist_ok=True, parents=True)
    for view in ["field", "receiver"]:
        for frame in range(1, count+1):
            name = f"{view}-{frame:03d}"
            with Image.open(folder / f"{name}.png") as source:
                source.convert("RGB").save(path / f"{name}.webp", "WEBP", quality=89, method=5)


def make_movie(frames, dynamic, meta, output):
    output.parent.mkdir(exist_ok=True, parents=True)
    fonts = {s: get_font(s) for s in (18, 20, 23, 26, 30, 34, 43)}
    numbers = {s: get_font(s, "DejaVu Sans Mono") for s in (18, 20, 23, 26, 30, 34, 43)}
    cmd = ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", "1920x1080", "-r", "2", "-i", "-", "-vcodec", "libx264", "-preset", "medium",
           "-r", "24", "-pix_fmt", "yuv420p", "-crf", "15", "-movflags", "+faststart", str(output)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
        for scenario, title in SCENARIOS.items():
            rows = [r for r in dynamic if r["scenario"] == scenario]
            for i, row in enumerate(rows):
                image = Image.new("RGB", (1920, 1080), "#08121e")
                draw = ImageDraw.Draw(image)

                def text(x, y, body, size=23, color=WHITE, mono=False, right=False):
                    draw.text((x, y), body, font=(numbers if mono else fonts)[size],
                              fill=color, anchor="rm" if right else "lm")

                def value(key):
                    return float(row[key])

                def value_box(x, label, number, suffix, color=WHITE):
                    text(x, 843, label, 20, LIGHT)
                    text(x, 897, number, 43, color, mono=True)
                    text(x+numbers[43].getlength(number)+13, 901, suffix, 20, LIGHT)

                text(50, 51, "HELIOS   APS", 34, GREEN, True)
                text(352, 48, "哈密一期   /   "+title, 30)
                text(1220, 52, "合成云影    ·    30× 回放", 20, LIGHT)
                text(1873, 53, row["local_time"][:19].replace("T", " "), 26, WHITE, True, True)
                source = frames / scenario
                with Image.open(source / f"field-{i+1:03d}.png") as field:
                    image.paste(field, (32, 94))
                with Image.open(source / f"receiver-{i+1:03d}.png") as rec:
                    image.paste(rec.crop((360, 0, 920, 720)), (1328, 94))
                draw.rectangle((32, 94, 1311, 813), outline="#283b4e")
                draw.rectangle((1328, 94, 1887, 813), outline="#283b4e")
                text(56, 133, "01   /   "+row["panel"]+"  调度扇区", 23, GREEN)
                text(56, 170, "透过率  "+f'{100*value("transmittance"):.1f}%', 23, WHITE)
                text(56, 772, "投入  "+f'{meta["mirrors"]-int(row["dynamic_defocused_mirrors"]):,} / {meta["mirrors"]:,}', 23)
                text(1284, 766, "紫圈   云影边界" if row["cloud_active"] == "True" else "云影已消散" if int(row["seconds"]) >= 300 else "晴空",
                     20, LIGHT, right=True)
                text(1353, 124, "02   /   管屏入射热流", 20)
                text(1864, 124, "白色靶环   当前点", 18, LIGHT, right=True)
                value_box(49, "吸收功率", f'{value("dynamic_mw"):.2f}', "MWth")
                value_box(383, "细网格峰值 / AFD", f'{100*value("dynamic_fine_afd_ratio"):.2f}', "%", GREEN)
                value_box(660, "A 路期末出口", f'{value("dynamic_path_a_outlet_c"):.1f}', "°C")
                value_box(936, "B 路期末出口", f'{value("dynamic_path_b_outlet_c"):.1f}', "°C")
                text(1290, 134, f'五档盐量峰温   {value("dynamic_inventory_peak_c"):.2f} °C',
                     23, WHITE, right=True)
                value_box(1341, row["panel"]+" 方位角", f'{value("azimuth_deg"):.2f}', "°", AMBER)
                value_box(1611, "瞄准高度", f'{value("z_m"):.2f}', "m", AMBER)
                seconds = int(row["seconds"])
                text(50, 973, f"{seconds//60:02}:{seconds%60:02}", 23, WHITE, True)
                text(1870, 973, "11:00", 23, LIGHT, True, True)
                line = [(160+int(1590*j/(len(rows)-1)), 991-39*float(r["transmittance"])) for j,r in enumerate(rows)]
                draw.line(line, fill="#366276", width=3)
                draw.line(line[:i+1], fill=GREEN, width=4)
                x, y = line[i]
                draw.ellipse((x-7,y-7,x+7,y+7), fill=GREEN, outline=WHITE, width=2)
                text(50, 1037, "扇区透过率    /    15 秒一步       ·       理想命中       ·       AFD 及泵响应采用试算参数", 20, LIGHT)
                text(1870, 1037, "两路并联，各 8 屏串联，第 4 屏后交叉换侧", 20, LIGHT, right=True)
                encoder.stdin.write(image.tobytes())
        encoder.stdin.close()
        if encoder.wait() != 0:
            raise RuntimeError("视频编码失败")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--frames", type=Path, required=True)
    parser.add_argument("--movie", type=Path)
    args = parser.parse_args()
    meta = json.loads((args.input / "case.json").read_text())
    output = args.input / "blender"
    digest = result_digest(args.input, REPLAY_FILES)
    count = meta["duration_s"]//meta["dt_s"]+1
    for scenario in SCENARIOS:
        encode_images(args.frames/scenario, output/scenario, count, digest)
    (output / "render.json").write_text(json.dumps(dict(count=count, digest=digest)))
    if args.movie:
        make_movie(args.frames, read_table(args.input / "dynamic.csv"), meta, args.movie)


if __name__ == "__main__":
    main()
