"""Local-only Hami APS dashboard, also exportable as a self-contained HTML file."""
from __future__ import annotations

import argparse
import base64
from datetime import datetime, timedelta
from functools import lru_cache
from http.client import HTTPConnection, HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import re
from pathlib import Path
import subprocess
import sys
import threading
from urllib.parse import urlparse
import webbrowser

import numpy as np

from .hami_files import REPLAY_FILES, STATIC_FILES, checked_arrays, read_table, result_digest

ROOT = Path(__file__).resolve().parents[2]
ASSETS = Path(__file__).resolve().parent / "data" / "hami"
DEFAULT = ROOT / "results" / "hami_aps"
LAYOUT = ROOT / "cases" / "hami_phase1" / "layout.csv"
PANELS = tuple([f"E{i}" for i in range(1, 9)] + [f"W{i}" for i in range(8, 0, -1)])


def encoded(array):
    return base64.b64encode(array.tobytes()).decode("ascii")


def load_hami_data(folder=DEFAULT, layout=LAYOUT):
    """Pack simulation snapshots with ID-aligned 3D positions, mirror masks and flux textures."""
    meta = json.loads((folder / "case.json").read_text(encoding="utf-8"))
    if meta.get("thermal_model") != "exact_zoh":
        raise ValueError("当前工况缺少周期内温度复核，请重新求解静态与动态 APS")
    refs = read_table(folder / "static.csv")
    if [r["panel"] for r in refs] != meta["panels"] or tuple(meta["panels"]) != PANELS:
        raise ValueError("管屏编号与静态瞄准点不一致")
    field = read_table(layout)
    ids = np.array([int(m["id"]) for m in field])
    start = datetime.fromisoformat(meta["time"])
    packed = {"meta": meta, "moving": [], "sudden": [], "static": []}
    packed["aims"] = [[float(r[k]) for k in ("azimuth_deg", "z_m", "center_azimuth_deg",
                                             "center_z_m", "mirrors")] for r in refs]
    for dynamic in (False, True):
        table = read_table(folder / ("dynamic.csv" if dynamic else "static_comparison.csv"))
        paths = read_table(folder / ("dynamic_series_temperatures.csv" if dynamic
                                     else "static_series_temperatures.csv"))
        by_state = {}
        for r in paths:
            key = ((r["scenario"], int(r["seconds"]), r["operating_state"]) if dynamic
                   else r["strategy"])
            by_state.setdefault(key, {})[r["panel"]] = [
                round(float(r[k]), 3) for k in ("heat_mw", "salt_inlet_c", "salt_outlet_c", "mass_flow_kg_s")]
        maps, masks, sectors = checked_arrays(folder, meta, layout, ids, dynamic=dynamic)
        if not dynamic:
            if [r["strategy"] for r in table] != ["aps", "center"]:
                raise ValueError("静态方案缺失或次序不符")
            packed["field"] = [[int(r["id"]), *(float(r[k]) for k in "xyz"), int(p)]
                               for r, p in zip(field, sectors)]
            reference_sectors = sectors
        elif not np.array_equal(sectors, reference_sectors):
            raise ValueError("两种模式的扇区划分不一致")
        if len(table) != len(maps) or len(table) != len(masks):
            raise ValueError("回放时间轴与热流网格或投入状态不同步")
        previous_frame = {}
        for i, row in enumerate(table):
            if dynamic:
                seconds = int(row["seconds"])
                if (row["scenario"] not in ("moving", "sudden") or row["panel"] != table[0]["panel"]
                        or seconds != len(packed[row["scenario"]]) * meta["dt_s"]
                        or datetime.fromisoformat(row["local_time"]) != start + timedelta(seconds=seconds)):
                    raise ValueError("回放时间或调度扇区不一致")
                record = dict(sec=int(row["seconds"]), label=row["local_time"][11:19],
                              panel=meta["panels"].index(row["panel"]), cloud=row["cloud_active"] == "True",
                              **{k: round(float(row[k]), 6) for k in (
                                  "sun_el_deg", "sun_az_deg", "sky_dni_w_m2", "transmittance",
                                  "cloud_x", "cloud_y", "cloud_radius", "cloud_edge", "cloud_transmittance",
                                  "azimuth_deg", "z_m", "requested_a_kg_s", "requested_b_kg_s")})
                packed[row["scenario"]].append(record)
            else:
                record = dict(sec=0, label=meta["time"][11:19], cloud=False,
                              panel=0, sky_dni_w_m2=meta["dni"], transmittance=1,
                              sun_el_deg=meta["sun_el_deg"], sun_az_deg=meta["sun_az_deg"])
                packed["static"].append(record)
            for j, name in enumerate(("static", "dynamic") if dynamic else (row["strategy"],)):
                prefix = name + "_" if dynamic else ""
                key = (row["scenario"], record["sec"], name) if dynamic else name
                q = maps[i, j] if dynamic else maps[i]
                mask = masks[i, j] if dynamic else masks[i]
                offline = int(row[prefix + "defocused_mirrors" if dynamic else "defocused"])
                if len(ids) - np.unpackbits(mask, count=len(ids)).sum() != offline:
                    raise ValueError("散焦镜数与逐镜投入状态不一致")
                state = dict(power=float(row[prefix + "mw" if dynamic else "absorbed_mw"]),
                             off=offline, ratio=float(row[prefix + "fine_afd_ratio"]),
                             peak=float(row[prefix + "peak_kw_m2"]),
                             feasible=row[prefix + "joint_pass"] == "True",
                             heat=encoded(np.clip(np.rint(q / 1000), 0, 65535).astype("<u2")),
                             on=encoded(mask), circuit=[by_state[key][p] for p in meta["panels"]])
                if dynamic:
                    # Count actual changes by mirror ID. Net defocus is smaller if mirrors return in the same step.
                    if record["sec"] == 0:
                        removed = restored = 0
                    else:
                        previous = masks[previous_frame[row["scenario"]], j]
                        restored = int(np.unpackbits(mask & ~previous, count=len(ids)).sum())
                        removed = int(np.unpackbits(previous & ~mask, count=len(ids)).sum())
                    if removed + restored != int(row[prefix+"mask_changes"]):
                        raise ValueError("投撤镜数量与逐镜状态变化不一致")
                    state.update(removed=removed, restored=restored)
                    state["interval_peak"] = float(row[prefix+"interval_peak_c"])
                    state["peak_offset"] = float(row[prefix+"peak_offset_s"])
                    state["peak_branch"] = row[prefix+"peak_branch"]
                    state["worst_peak"] = float(row[prefix+"inventory_peak_c"])
                    state["worst_mass"] = float(row[prefix+"peak_inventory_kg"])
                    state["worst_branch"] = row[prefix+"inventory_peak_branch"]
                    state["worst_offset"] = float(row[prefix+"inventory_peak_offset_s"])
                record[name] = state
            if dynamic:
                previous_frame[row["scenario"]] = i
    if any(len(packed[k]) != meta["duration_s"] // meta["dt_s"] + 1 for k in ("moving", "sudden")):
        raise ValueError("移动云或骤散回放缺帧")
    return packed


def build_html(folder=DEFAULT, *, server=False, layout=LAYOUT):
    data = load_hami_data(folder, layout)
    data["server"] = server
    assets = folder / "blender"
    manifest = assets / "render.json"
    if manifest.exists():
        info = json.loads(manifest.read_text(encoding="utf-8"))
        if info["digest"] == result_digest(folder, REPLAY_FILES) and info["count"] == len(data["moving"]):
            # Serve one frame at a time locally and embed all frames when offline.
            def frame_url(scenario, camera, i):
                name = f"{scenario}/{camera}-{i+1:03d}.webp"
                if server:
                    return f'/blender/{info["digest"]}/{name}'
                return "data:image/webp;base64," + base64.b64encode((assets / name).read_bytes()).decode("ascii")

            data["renders"] = {
                scenario: {
                    camera: [frame_url(scenario, camera, i) for i in range(info["count"])]
                    for camera in ("field", "receiver")
                } for scenario in ("moving", "sudden")
            }
    case_json = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    html = (ASSETS / "app.html").read_text(encoding="utf-8")
    for marker, filename in [("/*CSS*/", "theme.css"), ("/*SCENE*/", "scene.js"), ("/*APS*/", "app.js")]:
        html = html.replace(marker, (ASSETS / filename).read_text(encoding="utf-8"))
    return html.replace("/*DATA*/", case_json)


def export(folder=DEFAULT, *, layout=LAYOUT):
    path = folder / "Hami-APS.html"
    path.write_text(build_html(folder, layout=layout), encoding="utf-8")
    return path


def validate_request(data):
    if not isinstance(data, dict) or data.keys() != {"time", "dni", "panel"} or isinstance(data["dni"], bool):
        raise ValueError("仅支持指定时刻、DNI 和调度扇区的 APS 工况")
    dt = datetime.strptime(data["time"], "%Y-%m-%dT%H:%M")
    dni = float(data["dni"])
    panel = data["panel"]
    if panel not in PANELS or not 0 < dni <= 1500 or not 5 <= dt.hour <= 22:
        raise ValueError("请选择有效工况、日间时刻及目标管屏")
    return dt.strftime("%Y-%m-%d %H:%M"), dni, panel


def ensure_layout():
    if not LAYOUT.is_file():
        print("正在从哈密一期提资表导入镜位与 KKS 编码…", flush=True)
        subprocess.run([sys.executable, str(ROOT / "scripts" / "adapt_hami.py")], cwd=ROOT, check=True)


def open_project(port=None):
    """Launch Hami even before the first run, without overwriting a partial study."""
    port = 8765 if port is None else port
    if port:
        conn = HTTPConnection("127.0.0.1", port, timeout=1.5)
        try:
            conn.request("GET", "/status")
            response = conn.getresponse()
            if response.status == 200 and response.getheader("X-Hami-APS") == "1":
                webbrowser.open(f"http://127.0.0.1:{port}/")
                return
        except (OSError, HTTPException):
            pass
        finally:
            conn.close()
    ensure_layout()
    folder = DEFAULT
    if not (folder / "replay.npz").is_file():
        if any((folder / name).exists() for name in STATIC_FILES):
            # Keep a static-only or interrupted run intact.
            folder = folder / "runs" / "initial"
        if not (folder / "replay.npz").is_file():
            print("正在生成首组静态瞄准点与云影调度结果…", flush=True)
            subprocess.run([sys.executable, "-u", "-m", "cspaps.hami_study",
                            "--output", str(folder)], cwd=ROOT, check=True)
            export(folder)
    serve(port=port, launch=True, folder=folder)


def serve(port=8765, launch=False, folder=DEFAULT):
    """A single local UI with a background APS solver. Never serve arbitrary paths."""
    folder = folder.resolve()
    lock = threading.Lock()
    job = {"running": False, "message": "", "revision": 0, "folder": folder}

    @lru_cache(maxsize=1)
    def document(source, revision):
        return build_html(source, server=True).encode()

    def compute(params):
        stamp, dni, panel = params
        out = folder / "runs" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        try:
            out.mkdir(parents=True, exist_ok=True)
            cmd = [sys.executable, "-u", "-m", "cspaps.hami_study",
                   "--time", stamp, "--dni", str(dni), "--panel", panel, "--output", str(out)]
            with subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True, encoding="utf-8",
                                  env={**os.environ, "PYTHONIOENCODING": "utf-8"}) as proc, (
                                      out / "run.log").open("w", encoding="utf-8") as log:
                for line in proc.stdout:
                    log.write(line)
                    parts = line.split()
                    if parts and parts[0] in ("moving", "sudden"):
                        stage = "移动云影" if parts[0] == "moving" else "突发云散"
                        with lock:
                            job["message"] = f"正在计算{stage} · {parts[1]} s"
                if proc.wait() != 0:
                    log.flush()
                    last_line = (out / "run.log").read_text(encoding="utf-8").strip().splitlines()[-1:]
                    msg = last_line[0].split(": ", 1)[-1] if last_line else "请检查输入工况"
                    raise ValueError(f"求解未完成，保留上次结果。{msg[:125]}")
            export(out)
            with lock:
                job.update(folder=out, revision=job["revision"] + 1, message="求解完成", running=False)
        except Exception as exc:
            with lock:
                job.update(running=False, message=str(exc))

    from .hami_v4.server import Twin
    from .hami_v4.spec import OUT as twin_out
    from .hami_v4.resources import limit
    limit()
    twin_out.mkdir(parents=True, exist_ok=True)

    class Handler(Twin, BaseHTTPRequestHandler):
        def respond(self, payload, kind="application/json", code=200):
            content = payload if isinstance(payload, bytes) else json.dumps(payload, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", kind if kind.startswith("image/") else kind + "; charset=utf-8")
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-store")
            if self.path == "/status" and folder == DEFAULT:
                self.send_header("X-Hami-APS", "1")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(content)

        def do_GET(self):
            page = urlparse(self.path).path
            if (page == "/" and folder == DEFAULT or page in ("/afd","/twin")
                    or page.startswith(("/afd/","/twin/"))):
                return self.twin_get()
            with lock:
                status = dict(job)
            source = status.pop("folder")
            if page in ("/","/classic"):
                self.respond(document(source, status["revision"]), "text/html")
            elif page == "/status":
                self.respond(status)
            elif page == "/snapshot":
                self.respond(build_html(source).encode(), "text/html")
            elif match := re.fullmatch(r"/blender/([a-f0-9]{64})/((?:moving|sudden)/(?:field|receiver)-[0-9]{3}\.webp)", page):
                digest, image = match.groups()
                path = source / "blender" / image
                if not path.is_file() or digest != result_digest(source, REPLAY_FILES):
                    self.send_error(404)
                else:
                    self.respond(path.read_bytes(), "image/webp")
            elif page == "/favicon.ico":
                self.respond(b"", "image/x-icon", 204)
            else:
                self.send_error(404)

        def do_POST(self):
            if self.path.startswith(("/afd/","/twin/")):
                return self.twin_post()
            local = {f"localhost:{port}", f"127.0.0.1:{port}"}
            if (self.path != "/run" or self.headers.get("Host") not in local or
                    self.headers.get("Origin") != "http://" + self.headers.get("Host", "") or
                    self.headers.get_content_type() != "application/json"):
                return self.send_error(403)
            try:
                size = int(self.headers["Content-Length"])
                if not 0 < size < 1024:
                    raise ValueError("无效输入")
                params = validate_request(json.loads(self.rfile.read(size)))
            except (TypeError, ValueError, KeyError, OverflowError):
                return self.respond({"message": "请检查输入的工况和 DNI"}, code=400)
            with lock:
                if job["running"]:
                    return self.respond({"message": "已有一次求解在运行"}, code=409)
                job.update(running=True, message="正在求解静态瞄准点")
                revision = job["revision"]
            threading.Thread(target=compute, args=(params,), daemon=True).start()
            self.respond({"revision": revision}, code=202)

    document(folder, 0)
    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as httpd:
        port = httpd.server_port
        print(f"哈密 APS · http://127.0.0.1:{port}", flush=True)
        if launch:
            webbrowser.open(f"http://127.0.0.1:{port}")
        httpd.serve_forever()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--folder", type=Path, default=DEFAULT)
    parser.add_argument("--export", action="store_true")
    parser.add_argument("--open", action="store_true")
    args = parser.parse_args()
    if args.export:
        print(export(args.folder))
    elif args.open and args.folder.resolve() == DEFAULT:
        open_project(args.port)
    else:
        serve(args.port, args.open, args.folder)


if __name__ == "__main__":
    main()
