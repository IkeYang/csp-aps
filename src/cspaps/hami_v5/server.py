"""Loopback engineering console. Baseline V4 service is left untouched."""

from __future__ import annotations

import argparse
import gzip
import logging
import mimetypes
import os
import secrets
import signal
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

from ..hami_v4.spec import ROOT
from . import afd, assets, catalog, daily
from .contract import strict_json
from .journal import raw
from .model import BASE_START, DAY_ID
from .runtime import Monitor
from .studio import Studio

WEB = Path(__file__).resolve().parents[1] / "data/twin5"
OUT = Path(os.environ.get("HAMI_V5_OUT", ROOT / "results/hami_v5")).expanduser().resolve()
LOG = logging.getLogger("hami.v5.web")


class Server(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 32

    def __init__(self, port, monitor, studio, days):
        super().__init__(("127.0.0.1", port), Handler)
        self.monitor = monitor
        self.studio = studio
        self.days = days
        self.key = secrets.token_urlsafe(28)
        self.hosts = {f"127.0.0.1:{self.server_port}", f"localhost:{self.server_port}"}
        self.limits = threading.BoundedSemaphore(24)

    def process_request(self, request, address):
        if not self.limits.acquire(blocking=False):
            request.close()
            return
        try:
            super().process_request(request, address)
        except BaseException:
            self.limits.release()
            raise

    def process_request_thread(self, request, address):
        try:
            super().process_request_thread(request, address)
        finally:
            self.limits.release()


class Handler(BaseHTTPRequestHandler):
    def setup(self):
        super().setup()
        self.connection.settimeout(12.0)

    def log_message(self, fmt, *args):
        LOG.debug(fmt, *args)

    def _reply(self, code, data, kind, *, cache="no-store", headers=None, compress=False):
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Cache-Control", cache)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Frame-Options", "SAMEORIGIN")
        self.send_header("Content-Security-Policy",
                         "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
                         "img-src 'self' data: blob:; media-src 'self' blob:; object-src 'none'; "
                         "base-uri 'none'; form-action 'self'; frame-ancestors 'self'")
        if compress and "gzip" in self.headers.get("Accept-Encoding", "").lower() and len(data) > 16384:
            data = gzip.compress(data, compresslevel=2, mtime=0)
            self.send_header("Content-Encoding", "gzip")
            self.send_header("Vary", "Accept-Encoding")
        self.send_header("Content-Length", str(len(data)))
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    def _json(self, data, code=200):
        self._reply(code, raw(data).encode("utf-8"), "application/json; charset=utf-8", compress=True)

    def _check_host(self):
        if self.headers.get("Host") not in self.server.hosts:
            raise PermissionError("仅支持本机值班台")

    @staticmethod
    def _source(qs):
        source = qs.get("source", ["virtual"])[0]
        if source not in ("virtual", "file"):
            raise ValueError("未知数据源")
        return source

    def _get(self):
        self._check_host()
        request = urlsplit(self.path)
        path = unquote(request.path)
        qs = parse_qs(request.query, max_num_fields=12)
        m = self.server.monitor
        if path in ("/", "/ui"):
            return self._asset(WEB / "index.html")
        if path == "/machinery.js":
            return self._reply(200, assets.browser_library(), "text/javascript; charset=utf-8")
        if path == "/scales.js":
            return self._reply(200,b"const HamiColorBook="+(WEB/"scales.json").read_bytes()+b";",
                               "text/javascript; charset=utf-8")
        if path in ("/console.css","/evidence-ui.js","/compare-ui.js","/app.js", "/style.css", "/field5.js", "/scene5.js", "/icons.svg", "/cases-ui.js", "/render-ui.js",
                    "/workspaces.js", "/plots.js", "/afd-ui.js", "/afd.css", "/dni-ui.js", "/dni.css"):
            return self._asset(WEB / path[1:])
        if path == "/favicon.ico":
            return self._reply(204, b"", "image/x-icon")
        if path == "/api/v5/studies":
            return self._json(dict(items=self.server.studies.listing()))
        if path.startswith("/api/v5/studies/"):
            route=path.removeprefix("/api/v5/studies/").split("/")
            if len(route)==1:
                return self._json(self.server.studies.load(route[0]))
            if len(route)==2 and route[1]=="comparison.zip":
                return self._stream(self.server.studies.load(route[0],True),"study-"+route[0]+".zip")
            raise ValueError("无效的研究记录")
        if path == "/api/v5/evidence":
            from .evidence import report
            return self._json(report(m.model, getattr(self.server,"source_audit",None)))
        if path == "/api/v5/afd/options":
            return self._json(afd.options())
        if path == "/api/v5/afd/jobs":
            return self._json(dict(items=self.server.days.listing(trials=True)))
        if path == "/api/v5/cases":
            return self._json(catalog.index(self.server.days.listing(trials=True)))
        if path.startswith("/api/v5/cases/"):
            route = path.removeprefix("/api/v5/cases/").split("/")
            if len(route) == 1:
                return self._json(catalog.info(route[0], self.server.days.trials))
            if len(route) == 2 and route[1] == "frame":
                return self._json(catalog.frame(route[0], qs.get("branch", ["aps"])[0],
                                                float(qs.get("time", [0])[0]), qs.get("side", ["after"])[0],
                                                trials=self.server.days.trials,
                                                anchor_second=float(qs["anchor"][0]) if "anchor" in qs else None))
            if len(route) == 2 and route[1] == "timeline":
                cell = qs.get("cell", [None])[0]
                return self._json(catalog.timeline(route[0], qs.get("branch", ["aps"])[0],
                                                   int(cell) if cell is not None else None, self.server.days.trials,
                                                   qs.get("panel", [None])[0]))
        if path == "/api/v5/clips":
            return self._json(dict(window=m.capture.window(m.status()["virtual"]["session"]),
                                   items=m.capture.listing()))
        if path.startswith("/api/v5/clips/"):
            route = path.removeprefix("/api/v5/clips/").split("/")
            if len(route) == 1:
                return self._json(m.capture.info(route[0]))
            if len(route) == 2 and route[1] == "frame":
                return self._json(m.capture.scene(route[0]).display(float(qs.get("time", [0])[0])))
        if path == "/api/v5/render/capabilities":
            from .film_options import renderer_info
            return self._json(renderer_info())
        if path == "/api/v5/render/jobs":
            return self._json(dict(items=self.server.studio.listing()))
        if path.startswith("/api/v5/render/jobs/"):
            route = path.removeprefix("/api/v5/render/jobs/").split("/")
            if len(route) == 2:
                name = route[1]
                return self._stream(self.server.studio.asset(*route), name if name.endswith((".csv", ".blend")) else None)
        if path == "/api/v5/render/archive":
            return self._json(dict(items=catalog.case_films()))
        if path.startswith("/api/v5/render/archive/"):
            route = path.removeprefix("/api/v5/render/archive/").split("/")
            if len(route) == 3 and route[2] in ("engineering.mp4", "show.mp4", "storyboard.jpg", "editable.blend", "frames.csv"):
                from ..hami_v4.movie import asset
                catalog.find_run(route[0])
                return self._stream(asset(*route), route[-1] if route[-1].endswith((".blend", ".csv")) else None)
        if path == "/api/v5/status":
            return self._json(m.status())
        if path == "/api/v5/current":
            return self._json(m.current(self._source(qs)))
        if path == "/api/v5/history":
            source = self._source(qs)
            frame = m.current(source)
            return self._json(dict(source=source, session=frame["session"],
                                   samples=m.journal.history(source, frame["session"], int(qs.get("n", [90])[0]),
                                                             trend=qs.get("trend") == ["1"])))
        if path == "/api/v5/actions.csv":
            from .journal import export_commands
            source = self._source(qs)
            snapshot = m.current(source)
            if source != "virtual" or snapshot.get("quality") != "good":
                raise ValueError("仅在线虚拟采样可导出当前会话逐镜动作证据")
            content = export_commands(m.journal.batches(source,snapshot["session"],limit=30),
                        **{k:qs[k][0] for k in ("mirror","stage","kind") if k in qs})
            return self._reply(200,content,"text/csv; charset=utf-8",
                               headers={"Content-Disposition":'attachment; filename="virtual-evidence.csv"'})
        if path == "/api/v5/actions/frame":
            snapshot = m.current("virtual")
            if (self._source(qs) != "virtual" or snapshot["quality"] != "good" or
                    snapshot["session"] != qs.get("session", [""])[0] or m.model is None):
                raise ValueError("事件采样不可验证，限当前会话的虚拟场景")
            return self._json(m.capture.observation(snapshot["session"], float(qs["time"][0]), m.model.geometry()))
        if path == "/api/v5/actions":
            source = self._source(qs)
            snapshot = m.current(source)
            session = None if qs.get("scope", ["current"])[0] == "all" else snapshot["session"]
            return self._json(dict(source=source, session=session, batches=m.journal.batches(source, session)))
        if path == "/api/v5/events":
            source = self._source(qs)
            value = m.current(source)
            return self._json(dict(source=source, session=value["session"],
                                   events=m.journal.log(source, value["session"])))
        if path == "/api/v5/config":
            return self._json(dict(token=self.server.key, readOnly=True, simulationCommands=True,
                                   file=m.status()["file"]["path"], otherPort=8765))
        if path == "/api/v5/layout":
            if m.model is None:
                return self._json(dict(error="后台正在验证基础镜位与日计划"), 503)
            return self._json(m.model.geometry())
        if path == "/api/v5/days":
            model = m.model
            defaults = None if model is None else dict(
                date=str(model.midnight.date()), dni=model.cfg["dni"], **afd.settings(model.cfg),
                mode=model.cfg["mode"], flow=model.cfg["flow"],
                buffer=model.info["margin"]["target"], unavailable=model.cfg["unavailable"],
            )
            return self._json(dict(active=m.day_name, items=daily.archives(), jobs=self.server.days.listing(), defaults=defaults))
        if path in ("/api/v5/day", "/api/v5/day.csv", "/api/v5/schedule.zip"):
            identifier = qs.get("id", [m.day_name])[0]
            if path.endswith("/day"):
                value = daily.info(identifier)
                from .events import LEAD
                active = identifier == m.day_name
                model = m.model if active else None
                return self._json(dict(value, active=active,
                    conflicts=getattr(model, "schedule_notes", None), effectiveEnd=model.civil(model.cutoff) if model else None,
                    leadSeconds=LEAD,
                    actualOptics=model.geometry().get("optics") if model else None))
            schedule = path.endswith(".zip")
            return self._stream(daily.download(identifier, schedule), "Hami-schedule.zip" if schedule else "Hami-day.csv")
        if path == "/api/v5/scene":
            return self._json(m.scene(qs.get("id", [""])[0]))
        if path == "/api/v5/preview":
            return self._json(m.preview(qs.get("id", [""])[0], qs.get("branch", ["hold"])[0],
                                        int(qs.get("offset", [30])[0])))
        raise FileNotFoundError("资源不存在")

    def _asset(self, file, download=None):
        data = file.read_bytes()
        mime = mimetypes.guess_type(file)[0] or "application/octet-stream"
        if mime.startswith("text/") or mime.endswith("javascript"):
            mime += "; charset=utf-8"
        extra = {"Content-Disposition": f'attachment; filename="{download}"'} if download else None
        self._reply(200, data, mime, headers=extra, compress=not download)

    def _stream(self, file, download=None):
        import re
        file = Path(file)
        size = file.stat().st_size
        start, end = 0, size - 1
        part = self.headers.get("Range")
        if part:
            match = re.fullmatch(r"bytes=([0-9]{0,16})-([0-9]{0,16})", part)
            if not match or not (match[1] or match[2]):
                self._reply(416, b"", "text/plain", headers={"Content-Range": f"bytes */{size}"})
                return
            if not match[1]:
                start = max(0, size - int(match[2]))
            else:
                start = int(match[1])
                if match[2]:
                    end = min(end, int(match[2]))
            if start >= size or start > end:
                self._reply(416, b"", "text/plain", headers={"Content-Range": f"bytes */{size}"})
                return
        self.send_response(206 if part else 200)
        self.send_header("Content-Type", mimetypes.guess_type(file)[0] or "application/octet-stream")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "private, max-age=60")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        if part:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        if download:
            self.send_header("Content-Disposition", f'attachment; filename="{download}"')
        self.end_headers()
        if self.command == "HEAD":
            return
        with file.open("rb") as handle:
            handle.seek(start)
            remaining = end - start + 1
            while remaining:
                data = handle.read(min(remaining, 256 * 1024))
                if not data:
                    return
                self.wfile.write(data)
                remaining -= len(data)

    def do_GET(self):
        try:
            self._get()
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            return
        except FileNotFoundError:
            self._json(dict(error="资源不存在"), 404)
        except PermissionError as exc:
            self._json(dict(error=str(exc)), 403)
        except (ValueError, KeyError, TypeError) as exc:
            self._json(dict(error=str(exc)), 409)
        except OSError:
            LOG.exception("HTTP request failed")
            self._json(dict(error="本地服务暂不可用"), 503)

    do_HEAD = do_GET

    def do_POST(self):
        try:
            self._check_host()
            origin = self.headers.get("Origin")
            if origin and origin != "http://" + self.headers.get("Host", ""):
                raise PermissionError("拒绝跨来源写操作")
            token = self.headers.get("X-Hami-Console", "")
            if not secrets.compare_digest(token, self.server.key):
                raise PermissionError("需要本机控制台会话")
            if self.headers.get_content_type() != "application/json":
                raise ValueError("虚拟试验仅接收 JSON")
            path = urlsplit(self.path).path
            size = int(self.headers.get("Content-Length", 0))
            if not 1 <= size <= (512*1024 if path=="/api/v5/afd/preflight" else 16384):
                raise ValueError("请求数据大小超出范围")
            data = strict_json(self.rfile.read(size))
            if path == "/api/v5/simulation":
                self._json(self.server.monitor.submit(data))
            elif path == "/api/v5/studies/cancel":
                self._json(self.server.studies.cancel(data))
            elif path == "/api/v5/studies":
                self._json(self.server.studies.submit(data,self.server.monitor.model),202)
            elif path == "/api/v5/afd/preflight":
                from .limits import preflight
                self._json(preflight(data))
            elif path == "/api/v5/afd/preview":
                self._json(afd.preview(data))
            elif path == "/api/v5/afd/jobs":
                self._json(self.server.days.submit_trial(data), 202)
            elif path == "/api/v5/day/jobs":
                if self.server.monitor.model is None:
                    raise ValueError("后台尚在校验工程镜位")
                self._json(self.server.days.submit(data, self.server.monitor.model), 202)
            elif path == "/api/v5/render/preview":
                self._json(self.server.studio.preview(data))
            elif path == "/api/v5/render/jobs":
                self._json(self.server.studio.submit(data), 202)
            elif path == "/api/v5/render/control":
                self._json(self.server.studio.control(data), 202)
            elif path == "/api/v5/clips":
                self._json(self.server.monitor.capture.save(data), 201)
            else:
                self._json(dict(error="没有此操作接口"), 404)
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            return
        except PermissionError as exc:
            self._json(dict(error=str(exc)), 403)
        except (ValueError, KeyError, TypeError) as exc:
            self._json(dict(error=str(exc)), 400)
        except FileNotFoundError:
            self._json(dict(error="所选资源已不存在，请刷新列表"), 404)
        except (MemoryError, OSError) as exc:
            LOG.warning("Local operation unavailable: %s", exc)
            self._json(dict(error="本机资源暂不可用，运行采样仍独立进行"), 503)



def start_type(value):
    try:
        fields = [int(p) for p in value.split(":")]
        h, m, s = (fields + [0])[:3]
        if len(fields) not in (2, 3) or not (0 <= h < 24 and 0 <= m < 60 and 0 <= s < 60):
            raise ValueError()
        return h * 3600 + m * 60 + s
    except ValueError as exc:
        raise argparse.ArgumentTypeError("请使用有效的 HH:MM[:SS] 北京时间") from exc


def main():
    p = argparse.ArgumentParser(description="哈密一期 V5 · 实时数字孪生（本机仿真和只读）")
    p.add_argument("--synthetic",action="store_true",help="仅在独立目录生成并加载无现场资料的合成示例")
    p.add_argument("--study",type=Path,help="可选的本地同工况封存结果目录")
    p.add_argument("--source-audit",type=Path,default=os.getenv("HAMI_V5_AUDIT"),help="独立测绘核查结果 source-audit.json")
    p.add_argument("--port", type=int, default=8766)
    p.add_argument("--state", type=Path, default=OUT / "runtime")
    p.add_argument("--feed-file", type=Path, default=os.getenv("HAMI_V5_FEED_FILE"))
    p.add_argument("--day", default=DAY_ID)
    p.add_argument("--start", type=start_type, default=BASE_START)
    p.add_argument("--optical-threads", type=int, choices=range(1, 5), default=3)
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--local-render", action="store_true", help="无需用户 systemd，保留进程限额")
    args = p.parse_args()
    if args.synthetic and not os.getenv("HAMI_V5_SYNTHETIC"):
        p.error("合成示例请使用 python -m cspaps.hami_v5 --synthetic")
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(name)s %(levelname)s %(message)s")
    m = Monitor(args.state.resolve(), args.feed_file, args.day, args.start, args.optical_threads)
    studio = Studio(args.state.resolve(), m.capture, use_systemd=not args.local_render)
    days = daily.DailyJobs(args.state.resolve(), scoped=not args.local_render)
    server = Server(args.port, m, studio, days)
    from .research import Studies
    server.studies = Studies(args.state.resolve(),args.study,model=lambda: m.model)
    server.source_audit = args.source_audit
    m.launch()
    studio.launch()
    print(f"Hami V5 on http://localhost:{server.server_port}/", flush=True)
    signal.signal(signal.SIGTERM, lambda *_: threading.Thread(target=server.shutdown, daemon=True).start())
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        server.studies.close()
        studio.close()
        m.close()
