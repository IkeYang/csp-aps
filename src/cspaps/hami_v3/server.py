"""Loopback-only V3 UI, embedded by the existing Hami server or standalone."""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import re
import threading
from urllib.parse import urlparse

from .jobs import RUNS, FILES, batch, page, scenario_preview, history, run_path, read, sha
from .common import json_safe


class V3:
    lock=threading.Lock()
    state={"running":False,"label":"","ids":[]}

    @classmethod
    def do_job(cls,request):
        def progress(i,n,eid):
            with cls.lock:
                cls.state.update(label=f"正在计算 {i} / {n} · {eid}")
        try:
            rows=batch(request,progress=progress)
            errors=sum("error" in r for r in rows)
            with cls.lock:
                cls.state.update(label=f"已完成 {len(rows)} 项，计算失败 {errors} 项",running=False,
                                 ids=[r["experiment"] for r in rows])
        except Exception as e:
            with cls.lock:
                cls.state.update(label=str(e),running=False,ids=[])

    def v3_reply(self,data,kind="application/json",code=200,download=None):
        if not isinstance(data,bytes):
            data=json.dumps(data,ensure_ascii=False,default=json_safe,allow_nan=False).encode()
        self.send_response(code)
        self.send_header("Content-Type",kind+"; charset=utf-8")
        self.send_header("Content-Length",str(len(data)))
        self.send_header("Cache-Control","no-store")
        self.send_header("X-Content-Type-Options","nosniff")
        if download:
            self.send_header("Content-Disposition",'attachment; filename="'+download+'"')
        self.end_headers()
        self.wfile.write(data)

    def v3_get(self):
        route=urlparse(self.path).path.rstrip("/")
        try:
            if route=="/afd":
                return self.v3_reply(page().encode(),"text/html")
            if route=="/afd/status":
                with self.lock:
                    copy=dict(self.state)
                return self.v3_reply(copy)
            if route=="/afd/history":
                return self.v3_reply(history())
            if route=="/afd/demo":
                return self.v3_reply(read(RUNS.parent/"static"/"B-S3-P0"/"result.json"))
            if route=="/afd/study":
                self.send_response(302)
                self.send_header("Location","/afd/study/report.html")
                self.end_headers()
                return
            if route=="/afd/study/report.html":
                return self.v3_reply((RUNS.parent/"report.html").read_bytes(),"text/html")
            match=re.fullmatch(r"/afd/study/((?:(?:figures|validation)/)?[a-zA-Z0-9_.-]+\.(?:csv(?:\.gz)?|png|pdf|json|md|log)|(?:static|replays|replays_extended)/[a-zA-Z0-9_-]+/replay\.html)",route)
            if match:
                path=RUNS.parent/match[1]
                mime={".png":"image/png",".pdf":"application/pdf",".html":"text/html",
                      ".csv":"text/csv",".gz":"application/gzip",".md":"text/plain",".log":"text/plain",".json":"application/json"}[path.suffix]
                if path.suffix in (".csv", ".gz"):
                    import shutil
                    with path.open("rb") as stream:
                        self.send_response(200)
                        self.send_header("Content-Type",mime)
                        self.send_header("Content-Disposition",'attachment; filename="'+path.name+'"')
                        self.send_header("Content-Length",str(path.stat().st_size))
                        self.send_header("Cache-Control","no-store")
                        self.send_header("X-Content-Type-Options","nosniff")
                        self.end_headers()
                        return shutil.copyfileobj(stream, self.wfile)
                return self.v3_reply(path.read_bytes(),mime)
            match=re.fullmatch(r"/afd/result/([^/]+)/([^/]+)",route)
            if match:
                eid,name=match.groups()
                path=run_path(eid)
                if name=="afd_comparison.csv":
                    return self.v3_reply((path.parent/name).read_bytes(),"text/csv",download=eid+"-"+name)
                if name not in (*FILES,"result.json"):
                    raise ValueError("未知导出文件")
                if name!="failure.json" and (not (path/"checksums.json").is_file() or
                        sha(path/name)!=read(path/"checksums.json").get(name)):
                    raise ValueError("结果未完成或内容校验失败")
                mime="application/json" if name.endswith(".json") else "text/html" if name.endswith(".html") else (
                    "application/gzip" if name.endswith(".gz") else "text/csv")
                return self.v3_reply((path/name).read_bytes(),mime,
                                     download=None if name=="result.json" else eid+"-"+name)
            self.send_error(404)
        except (ValueError,FileNotFoundError) as e:
            self.v3_reply({"message":str(e)},code=404)

    def v3_post(self):
        port=self.server.server_port
        host=self.headers.get("Host")
        if host not in {f"127.0.0.1:{port}",f"localhost:{port}"} or self.headers.get("Origin")!="http://"+host:
            return self.send_error(403)
        try:
            size=int(self.headers["Content-Length"])
            if not 0<size<4_000_000 or self.headers.get_content_type()!="application/json":
                raise ValueError("请输入有效的场景数据")
            request=json.loads(self.rfile.read(size))
            json.dumps(request,allow_nan=False)
            if self.path=="/afd/preview":
                return self.v3_reply(scenario_preview(request["spec"],request["panel"],request["u"],request.get("state")))
            if self.path!="/afd/run":
                return self.send_error(404)
            with self.lock:
                if self.state["running"]:
                    return self.v3_reply({"message":"计算任务正在进行"},code=409)
                self.state.update(running=True,ids=[],label="正在冻结输入")
            threading.Thread(target=self.do_job,args=(request,),daemon=True).start()
            self.v3_reply({"ok":True},code=202)
        except (ValueError,KeyError,TypeError,IndexError,OverflowError) as e:
            self.v3_reply({"message":str(e)},code=400)


def serve(port):
    class Handler(V3,BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path=="/":
                self.send_response(302)
                self.send_header("Location","/afd")
                self.end_headers()
                return
            self.v3_get()

        def do_POST(self):
            self.v3_post()

    with ThreadingHTTPServer(("127.0.0.1",port),Handler) as server:
        print(f"哈密 APS · http://localhost:{server.server_port}/afd",flush=True)
        server.serve_forever()
