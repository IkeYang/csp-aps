"""Local-only V4 console. Solver and render queues have independent budgets."""

from __future__ import annotations

import json
import mimetypes
import re
import threading
import time
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from ..hami import SERIES_PATHS
from ..hami_v3.afd import ALL, BOOK
from ..hami_v3.jobs import page
from ..hami_v3.server import V3
from .archive import folder_for, new_id, run, safe_id, standalone, verified
from .day import run_day, schedule_margin
from .legacy import available, import_run
from .resources import available_gib, ensure_capacity, limit
from .spec import (
    DEFAULT,
    OUT,
    PUMPS,
    ROOT,
    STATUS,
    VERSION,
    WEATHER,
    WEB,
    case,
    clean,
    digest,
    normalize,
    raw,
    read,
)

CASES = (
    "A",
    "B",
    "C",
    "D",
    "E-time",
    "E-space",
    "short",
    "clear",
    "G",
    "combined",
    "P-025",
    "P-1",
    "P-2",
    "P-5",
    "P-15",
    "W-near",
    "W-all",
    "W-guard",
)
DAY_FILES = {"day.csv", "intervals.csv", "clock.csv", "input.json", "result.json", "corrections.csv"}
RUN_FILES = {
    "scene.json",
    "scene.json.gz",
    "comparison.csv",
    "mirrors.csv",
    "actions.csv",
    "motion.csv",
    "sweep.csv",
    "timeline.csv",
    "candidates.csv",
    "decisions.csv",
    "input.json",
    "mirror_actions.csv.gz",
    "inventory.csv",
}


def document(offline=None):
    boot = dict(
        offline=offline,
        version=VERSION,
        defaults=DEFAULT,
        cases={k: case(k) for k in CASES},
        book=BOOK,
        panels=ALL,
        paths=SERIES_PATHS,
        status=STATUS,
        pumps=PUMPS,
        weather=WEATHER,
    )
    html = (WEB / "index.html").read_text(encoding="utf-8")
    for mark, name in (
        ("STYLE", "style.css"),
        ("SCENE", "scene.js"),
        ("APP", "app.js"),
        ("STUDY", "study.js"),
        ("PACED", "paced.js"),
        ("SLEW", "slew.js"),
        ("CINEMA", "cinema.js"),
        ("EXECUTION", "execution.js"),
    ):
        if "/*" + mark + "*/" not in html:
            continue
        html = html.replace("/*" + mark + "*/", (WEB / name).read_text(encoding="utf8"))
    return html.replace("/*BOOT*/", raw(boot).replace("<", r"\u003c"))


def bridge():
    """Only modify the live V3 view; keep old signed HTML exports intact."""
    html = page()
    return html.replace(
        'id="classic" href="/">三维控制台', 'id="classic" href="/">V4 三维控制台'
    ).replace(
        "set('runID',r.experiment",
        """$('classic').href='/?v3='+encodeURIComponent(r.experiment);
        $('classic').textContent='在三维中打开本次计算 ↗';
        set('runID',r.experiment""",
    )


def history():
    from .refine import reviewed

    rows = []
    for p in (OUT / "runs").glob("*/manifest.json"):
        try:
            meta = read(p)
            if meta["id"] != p.parent.name or meta["version"] != VERSION:
                continue
            summary = meta["summary"]["aps"]
            report = reviewed(meta) if meta["origin"] == "V4" else None
            assessment = report["stats"]["aps"] if report else summary
            cfg = meta["cfg"]
            rows.append(
                dict(
                    id=meta["id"],
                    scenario_id=meta["scenario_id"],
                    code=meta["code"],
                    origin=meta["origin"],
                    case=meta.get("case"),
                    time=cfg["time"],
                    created=meta["created"],
                    weather=cfg["weather"],
                    pump=cfg["pump"],
                    pump_period=cfg.get("pump_period"),
                    passed=assessment["passed"],
                    refined=bool(report),
                    motion_source=meta.get("motion", {}).get("source"),
                    motion_sha=meta.get("motion", {}).get("source_sha"),
                    valid=summary["valid"],
                    energy=summary["energy"],
                    min_left=assessment["min_left"],
                    dt=cfg.get("dt"),
                )
            )
        except (ValueError, KeyError, OSError):
            continue
    days = []
    for p in sorted((OUT / "days").glob("*/result.json"), reverse=True):
        try:
            data = get_day(p.parent.name)
            days.append(
                dict(
                    id=p.parent.name,
                    date=data["date"],
                    scenario=data["cfg"]["scenario"],
                    unresolved=data["unresolved"],
                    count=len(data["rows"]),
                    target=data.get("margin", {}).get("target", 0.0),
                )
            )
        except (ValueError, KeyError, OSError):
            continue
    rows.sort(key=lambda r: r["created"], reverse=True)
    choice = next((x for x in rows if x["case"] == "B" and x["origin"] == "V4"), None)
    showcase = {}
    if (OUT / "showcase.json").is_file():
        ids = {row["id"] for row in rows}
        showcase = {k: v for k, v in read(OUT / "showcase.json").items() if v in ids}
        pin = showcase.get("B")
        choice = next((x for x in rows if x["id"] == pin), choice)
    for book in ("expanded.json", "sampler.json"):
        if not (OUT / book).is_file():
            continue
        ids = {row["id"] for row in rows}
        for k, v in read(OUT / book).items():
            if k in CASES and v in ids:
                meta = read(folder_for(v) / "manifest.json")
                if meta["cfg"] == normalize(case(k))[0]:
                    showcase[k] = v
    # Curated timing and motion replays need both the parent run and its exact archived scene.
    book = ROOT / "cases/hami_v4/release.json"
    curated = read(book).get("timed", {}) if book.is_file() else {}
    ids = {row["id"] for row in rows}
    for key, feature in (("M", "motion"), ("T", "pacing")):
        showcase.pop(key,None)
        identifier = curated.get(key)
        if identifier not in ids:
            continue
        try:
            ref = read(folder_for(identifier) / "manifest.json")[feature]
            if (
                ref["source"] in ids
                and ref["source_sha"]
                == read(folder_for(ref["source"]) / "manifest.json")["files"]["scene.json"]
            ):
                showcase[key] = identifier
        except (KeyError, ValueError, OSError):
            continue
    return dict(
        rows=rows, days=days, showcase=showcase, default=(choice or (rows[0] if rows else {})).get("id")
    )


def get_day(key, *, details=False):
    root = OUT / "days" / safe_id(key)
    data = read(root / "result.json")
    if data["day_id"] != key or digest(data["rows"]) != data["digest"]:
        raise ValueError("日计划摘要不匹配")
    if details and "margin" not in data and (root / "intervals.csv").is_file():
        import pandas as pd

        checks = pd.read_csv(root / "intervals.csv", float_precision="round_trip").to_dict("records")
        data["margin"] = schedule_margin(data["rows"], checks, 0)
    return data


def solver(kind, request, notify, identifier):
    if kind == "batch":
        from .batch import perform

        return perform(request, notify, identifier=identifier)["id"]
    if kind == "run":
        cfg = request.get("cfg")
        ref = request.get("ref")
        if ref:
            day = get_day(ref["id"])
            row = next((r for r in day["rows"] if r["token"] == ref["token"]), None)
            if row is None:
                raise ValueError("日计划点不在归档中")
            cfg, sc = normalize(cfg)
            if cfg["time"] != row["time"] or cfg["dni"] != row["dni"] or sc.id != row["scenario_id"]:
                raise ValueError("输入与日计划不一致，请重新选择计划点")
            from .day import load_reference

            plan = load_reference(cfg, sc, row, notify)
            return run(cfg, notify, identifier=identifier, reference=plan)["id"]
        return run(cfg, notify, identifier=identifier)["id"]
    if kind == "day":
        return run_day(request["cfg"], notify, name=identifier, buffer=request.get("buffer", 0))["day_id"]
    if kind == "refine":
        from .refine import check

        check(request["id"], notify, expected=request["sha"])
        return identifier
    if kind == "execute":
        from .execution import evaluate

        return evaluate(
            request["id"], request["params"], notify, expected=request["sha"], identifier=identifier
        )["trial"]
    if kind == "pace":
        from .paced import evaluate

        return evaluate(
            request["id"], request["trial"], notify, expected=request["sha"], identifier=identifier
        )["pace"]
    if kind == "slew":
        from .slew import create

        return create(request["id"], notify, identifier=identifier, expected=request["sha"])["id"]
    if kind == "timeline":
        from .timed_scene import create

        return create(
            request["id"],
            request["trial"],
            request["pace"],
            notify,
            expected=request["sha"],
            identifier=identifier,
        )["id"]
    if kind == "import":
        return import_run(request["id"], notify, identifier=identifier)["id"]
    if kind == "render":
        from .movie import render

        return render(request, notify, identifier=identifier)
    raise ValueError("未知操作")


class Queue:
    def __init__(self):
        self.lock = threading.Lock()
        self.resource = None
        self.jobs = {}

    def start(self, kind, data):
        with self.lock:
            if self.resource:
                raise BlockingIOError("当前队列已有任务，请等待完成")
            prefix = {
                "run": "V4",
                "batch": "BATCH",
                "day": "DAY",
                "import": "V3",
                "render": "FILM",
                "refine": "REFINE",
                "execute": "EXEC",
                "pace": "PACE",
                "timeline": "V4P",
                "slew": "V4M",
            }[kind]
            identifier = new_id(prefix)
            self.resource = identifier
            self.jobs[identifier] = dict(
                job=identifier,
                running=True,
                message="核对本次输入",
                kind=kind,
                start=time.time(),
                result=None,
            )
            if len(self.jobs) > 100:
                self.jobs.pop(next(iter(self.jobs)))

        def task():
            def notify(label):
                with self.lock:
                    self.jobs[identifier]["message"] = label

            try:
                result = solver(kind, data, notify, identifier)
                state = dict(message="已归档", result=result, failed=False)
            except Exception as exc:
                traceback.print_exc()
                state = dict(message=str(exc) or "任务未完成", failed=True)
            with self.lock:
                self.jobs[identifier].update(state, running=False, end=time.time())
                self.resource = None

        threading.Thread(target=task, daemon=True, name=kind).start()
        return identifier

    def get(self, job):
        with self.lock:
            return dict(self.jobs.get(job, {}))


COMPUTE = Queue()
VIDEO = Queue()


class Twin(V3):
    def send_twin(self, data, kind="application/json", status=200, name=None, extra=None):
        data = (
            data
            if isinstance(data, bytes)
            else (data if isinstance(data, str) else raw(clean(data))).encode("utf-8")
        )
        self.send_response(status)
        self.send_header(
            "Content-Type",
            kind + ("; charset=utf-8" if kind.startswith(("text/", "application/json")) else ""),
        )
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "SAMEORIGIN")
        if name:
            self.send_header("Content-Disposition", 'attachment; filename="' + name + '"')
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(data)

    def serve_asset(self, path, download=None):
        # Seekable playback without loading full-resolution films into RAM.
        size = path.stat().st_size
        r = self.headers.get("Range", "")
        match = re.fullmatch(r"bytes=(\d+)-(\d*)", r)
        start, end = 0, size - 1
        if match:
            start = int(match[1])
            if match[2]:
                end = min(end, int(match[2]))
            if start > end:
                return self.send_error(416)
        self.send_response(206 if match else 200)
        if match:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Type", mimetypes.guess_type(str(path))[0] or "application/octet-stream")
        self.send_header("Content-Length", str(end - start + 1))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        if download:
            self.send_header("Content-Disposition", 'attachment; filename="' + download + '"')
        self.end_headers()
        with path.open("rb") as stream:
            stream.seek(start)
            rem = end - start + 1
            while rem > 0:
                data = stream.read(min(1024 * 256, rem))
                if not data:
                    break
                self.wfile.write(data)
                rem -= len(data)

    def local(self, post=False):
        port = self.server.server_port
        host = self.headers.get("Host")
        return host in (f"127.0.0.1:{port}", f"localhost:{port}") and (
            not post or self.headers.get("Origin") == "http://" + host
        )

    def twin_get(self):
        if not self.local():
            return self.send_error(403)
        path = urlparse(self.path).path.rstrip("/")
        try:
            if path in ("", "/twin"):
                return self.send_twin(document(), "text/html")
            if path == "/afd":
                return self.send_twin(bridge(), "text/html")
            if path.startswith("/afd/"):
                return self.v3_get()
            if path == "/favicon.ico":
                return self.send_twin(b"", "image/x-icon", 204)
            if path == "/twin/history":
                return self.send_twin(history())
            if path == "/twin/batches":
                from .batch import load_batch

                batches = []
                for file in sorted((OUT / "batches").glob("BATCH-*/result.json"), reverse=True):
                    try:
                        item = load_batch(file.parent.name)
                        batches.append(
                            dict(
                                id=item["id"],
                                method=item["method"],
                                created=item["created"],
                                count=len(item["rows"]),
                                total=item["total"],
                                complete=item["complete"],
                            )
                        )
                    except (ValueError, KeyError, OSError):
                        continue
                return self.send_twin(batches)
            if m := re.fullmatch(r"/twin/batch/([^/]+)(/afd_comparison\.csv|/result\.json)?", path):
                from .batch import load_batch

                identifier = safe_id(m[1])
                value = load_batch(identifier)
                if m[2]:
                    if not value["complete"]:
                        raise ValueError("批次尚未完成")
                    name = m[2][1:]
                    return self.serve_asset(OUT / "batches" / identifier / name, identifier + "-" + name)
                value["running"] = COMPUTE.resource == identifier
                value["message"] = COMPUTE.get(identifier).get("message", "")
                return self.send_twin(value)
            if path == "/twin/legacy":
                return self.send_twin(available())
            if path == "/twin/status":
                from .movie import active_job

                return self.send_twin(
                    dict(
                        version=VERSION,
                        compute=COMPUTE.resource,
                        render=VIDEO.resource or active_job(),
                        available_gib=available_gib(),
                    )
                )
            if m := re.fullmatch(
                r"/twin/(job|manifest|day|scene|offline|films|refinement|execution)/([^/]+)", path
            ):
                category, identifier = m[1], safe_id(m[2])
                if category == "job":
                    entry = (VIDEO if identifier.startswith("FILM-") else COMPUTE).get(identifier)
                    if not entry:
                        raise ValueError("任务不存在或本地服务已重启")
                    return self.send_twin(entry)
                if category == "day":
                    return self.send_twin(get_day(identifier, details=True))
                root = folder_for(identifier)
                meta = read(root / "manifest.json")
                if meta["id"] != identifier or meta["version"] != VERSION:
                    raise ValueError("运行版本不一致")
                if category == "manifest":
                    return self.send_twin(meta)
                if category == "execution":
                    from .execution import available as trials

                    q = parse_qs(urlparse(self.path).query)
                    focus = safe_id(q["trial"][0]) if "trial" in q else None
                    pins = {focus: safe_id(q["pace"][0])} if "pace" in q else None
                    return self.send_twin(
                        trials(identifier, meta["files"]["scene.json"], focus=focus, pace_ids=pins)
                    )
                if category == "refinement":
                    from .refine import reviewed

                    return self.send_twin(reviewed(meta))
                if category == "scene":
                    payload = verified(root, "scene.json.gz").read_bytes()
                    return self.send_twin(
                        payload,
                        "application/gzip",
                        extra={
                            "X-Scene-Sha": meta["files"]["scene.json"],
                            "X-Scenario-Id": meta["scenario_id"],
                            "X-Run-Id": identifier,
                        },
                    )
                if category == "offline":
                    ensure_capacity(root, 0.5)
                    return self.send_twin(
                        standalone(root), "text/html", name=identifier + "-offline.html"
                    )
                from .movie import films

                return self.send_twin(films(identifier))
            if m := re.fullmatch(
                r"/twin/execute/([^/]+)/([^/]+)/(members.csv.gz|samples.csv|packets.csv|branches.csv)",
                path,
            ):
                from .execution import load_result

                run, trial, name = safe_id(m[1]), safe_id(m[2]), m[3]
                meta = read(folder_for(run) / "manifest.json")
                result = load_result(run, meta["files"]["scene.json"], trial)
                if name not in result["files"]:
                    raise ValueError("未知分批文件")
                return self.serve_asset(OUT / "execution" / run / trial / name, trial + "-" + name)
            if m := re.fullmatch(r"/twin/pace/([^/]+)/([^/]+)/([^/]+)/([a-zA-Z0-9._-]+)", path):
                from .execution import load_result
                from .paced import directory, load_paced

                run, trial, pace, name = safe_id(m[1]), safe_id(m[2]), safe_id(m[3]), m[4]
                meta = read(folder_for(run) / "manifest.json")
                ref = load_result(run, meta["files"]["scene.json"], trial)
                result = load_paced(ref, pace)
                if name not in result["files"]:
                    raise ValueError("未知重排文件")
                return self.serve_asset(directory(run, trial) / pace / name, pace + "-" + name)
            if m := re.fullmatch(r"/twin/download/([^/]+)/([a-zA-Z0-9._-]+)", path):
                identifier, name = safe_id(m[1]), m[2]
                if identifier.startswith("DAY-") and name == "schedule.zip":
                    from .day_export import schedule_zip

                    file = schedule_zip(identifier)
                elif identifier.startswith("DAY-") and name in DAY_FILES:
                    get_day(identifier)
                    file = OUT / "days" / identifier / name
                elif name in RUN_FILES or name == "manifest.json":
                    root = folder_for(identifier)
                    file = verified(root, name) if name != "manifest.json" else root / name
                else:
                    raise ValueError("该文件不在导出清单中")
                return self.serve_asset(file, identifier + "-" + name)
            if m := re.fullmatch(r"/twin/clock/([^/]+)/([^/]+)", path):
                from .movie import playback

                return self.send_twin(playback(safe_id(m[1]), safe_id(m[2])))
            if m := re.fullmatch(r"/twin/film/([^/]+)/([^/]+)/([a-zA-Z0-9._-]+)", path):
                from .movie import asset

                file = asset(safe_id(m[1]), safe_id(m[2]), m[3])
                return self.serve_asset(
                    file, None if file.suffix in (".mp4", ".png", ".jpg") else m[2] + "-" + m[3]
                )
            self.send_error(404)
        except (BrokenPipeError, ConnectionResetError):
            return
        except (ValueError, FileNotFoundError, KeyError, OSError, MemoryError) as exc:
            self.send_twin(dict(message=str(exc)), status=404)

    def twin_post(self):
        if not self.local(True):
            return self.send_error(403)
        if self.path.startswith("/afd/"):
            return self.v3_post()
        try:
            size = int(self.headers.get("Content-Length", 0))
            if self.headers.get_content_type() != "application/json" or not 0 < size < 4_000_000:
                raise ValueError("请提交 JSON 场景数据")
            data = json.loads(self.rfile.read(size))
            if not isinstance(data, dict):
                raise ValueError("场景参数格式错误")
            raw(data)
            if self.path == "/twin/preview":
                cfg, sc = normalize(data["cfg"])
                return self.send_twin(
                    dict(config_digest=digest(cfg), scenario=sc.info, check=sc.check, work=sc.work)
                )
            if self.path == "/twin/profile":
                from .batch import preview

                return self.send_twin(preview(data))
            if self.path == "/twin/batch":
                from .batch import scenarios

                scenarios(data)
            if self.path == "/twin/pause":
                from .movie import pause

                return self.send_twin(pause(data))
            if not (
                m := re.fullmatch(
                    r"/twin/(run|batch|day|import|render|refine|execute|pace|timeline|slew)", self.path
                )
            ):
                return self.send_error(404)
            ensure_capacity(OUT, 2.0)
            kind = m[1]
            if kind == "render":
                from .movie import active_job

                busy = active_job()
                if busy:
                    raise BlockingIOError("有离线渲染任务运行中，请等待或暂停 " + busy)
            job = (VIDEO if kind == "render" else COMPUTE).start(kind, data)
            self.send_twin(dict(job=job), status=202)
        except BlockingIOError as exc:
            self.send_twin(dict(message=str(exc)), status=409)
        except (
            ValueError,
            KeyError,
            MemoryError,
            OSError,
            TypeError,
            OverflowError,
            IndexError,
            TimeoutError,
        ) as exc:
            self.send_twin(dict(message=str(exc)), status=400)


class Handler(Twin, BaseHTTPRequestHandler):
    def do_GET(self):
        self.twin_get()

    def do_POST(self):
        self.twin_post()


def serve(port=8765, launch=False):
    limit()
    OUT.mkdir(exist_ok=True, parents=True)
    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        url = f"http://localhost:{server.server_port}/"
        print(f"哈密一期 APS 4.0 · {url}", flush=True)
        if launch:
            webbrowser.open(url)
        server.serve_forever()
