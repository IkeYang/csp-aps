"""Embed the complete local time series beside the screening cut, with no network calls."""

import csv
import json
import shutil
import zipfile
from pathlib import Path
from build import NAME
from evidence import (
    DEMO,
    FPS,
    HALT,
    TITLES,
    VAL,
    OUT,
    NOTE,
    Results,
    VERSIONS,
    check,
    close,
    read,
    rows,
    sha,
)

SRC = Path(__file__).parent
KEYS = [("A", "hold"), ("B", "hold"), ("B", "aps"), ("B", "conservative"), ("G", "hold"), ("G", "aps")]
NAMES = ["A 恒流保持", "B 慢泵保持", "B 动态 APS", "B 模拟预撤", "G 保持原单", "G 联合筛查"]
FIELDS = ["n", "power", "flow", "fd", "afd", "left", "low", "a", "b"]
TEXT = [
    "同一片云、同一份起始镜单。先只改变泵响应，再比较慢泵下的三种策略。",
    "云影向东经过镜场。镜子即使被云遮住也可以继续在投，收到的辐照会降低。",
    "A 路流量保持 426.8 kg/s。整段事件中 13,731 面镜都没有额外动作，光学和两路出口温度均通过研究筛查。",
    "这是第 75 秒发布的预报。保持原单预计在第 111.824 秒触线，等第 104 秒云散才发出 8 秒指令就晚了。",
    "左右分别为慢泵下的保持与 APS。先请求撤出 E1 的 125 面镜，光斑按第 83 秒生效，回执再晚 0.2 秒。",
    "同一时刻比较保持原单与提前撤镜。图中的云影、镜面外观和采样光束是示意，热流来自全场光学计算。",
    "白框固定在 E1 同一格。先看泵改变了多少允许值，再看撤镜后入射量下降多少。下方可以切换比较组。",
    "A 路从 E1 依次流经 E4，交叉进入 W5，最后从 W8 流出。第 163 秒 W8 达到峰温，仍需同时复核 E8。",
    "保持原单未通过。六分钟内，动态 APS 的最低在投镜数比模拟预撤多 633 面，多吸收 0.5237 MWh 热量。",
    "B 按 2,000 kg/屏选镜，在较小的两档库存下超温。G 改用 250 面及另一组时刻，五档库存与三个时间步均通过。",
    "现场复盘需要同一次事件的天气、镜控与泵阀记录。尚无核准局部 AFD，也未验证投撤时的真实扫掠轨迹。",
]


def tracks(r):
    table = {}
    traces = rows(VAL / "independent/same_cell.csv")
    with (DEMO / "同格读数.csv").open("w", encoding="utf-8-sig", newline="") as file:
        keys = [
            "run",
            "scene_sha",
            "strategy",
            "branch",
            "t_s",
            "side",
            "grid",
            "cell",
            "plan",
            "count",
            "power_mw",
            "flow_a_kg_s",
            "fd_kw_m2",
            "afd_kw_m2",
            "check_left_kw_m2",
            "min_left_kw_m2",
            "w8_c",
            "e8_c",
            "notice",
        ]
        wr = csv.writer(file)
        wr.writerow(keys)
        for k, (c, b) in enumerate(KEYS):
            run = VERSIONS[c][0]
            series = []
            src = [z for z in traces if z["id"] == run and z["branch"] == b]
            timeline = [z for z in rows(OUT / "runs" / run / "timeline.csv") if z["branch"] == b]
            check(len(src) == len(timeline), "同格导出缺记录")
            for z, q in zip(timeline, src):
                t = float(z["t"])
                check(
                    z["side"] == q["side"]
                    and t == float(q["t_s"])
                    and z["plan"] == q["plan"]
                    and close(z["min_check"], q["min_all"])
                    and close(z["W8_out_c"], q["out_a"]),
                    "同格曲线错配",
                )
                data = [int(z["count"])] + [
                    float(q[n])
                    for n in ("power_mw", "flow_a", "fd", "afd", "check_left", "min_all", "out_a", "out_b")
                ]
                if z["side"] == "after":
                    check(
                        all(close(r.point(c, b, t)[field], a) for field, a in zip(FIELDS, data)),
                        "归档数字不一致",
                    )
                series.append([t, *data])
                wr.writerow(
                    [run, r.sigs[c], NAMES[k], b, t, z["side"], "768×192", 43032, z["plan"], *data, NOTE]
                )
            check(all(u[0] <= v[0] for u, v in zip(series, series[1:])), "时钟错序")
            table[k] = series
    return table


def publish():
    result = Results()
    names = read(DEMO / "来源.json")
    verified = read(VAL / "briefing/verified.json")
    check(
        names["output"] == verified["sha"] == sha(DEMO / (NAME + ".mp4")) and verified["passed"],
        "缺已验证的影片",
    )
    check(names["source_hashes"] == result.filehashes, "上游源已变化")
    payload = dict(
        names=NAMES,
        ids=VERSIONS,
        sigs=result.sigs,
        clock=[r.get("sim_s") for r in result.log],
        tracks=tracks(result),
        inventory=[[kg, result.peak("B", kg), result.peak("G", kg)] for kg in sorted(result.inv["G"])],
        chapters=[[*a, b] for a, b in zip(TITLES, TEXT, strict=True)],
        freeze=HALT / FPS,
        filenames={"video": NAME + ".mp4"},
    )
    # A clean cover has no independent event clock, only the running video shows timing.
    from design import Canvas, MINT, FG, SUN, photo

    cover = Canvas(photo(result.image_path("B", 1)).copy())
    cover.darken(0, (0, 235), (0.25, 212), (0.52, 20), (1, 0))
    cover.darken(1, (0, 96), (0.3, 0), (0.66, 0), (1, 192))
    cover.text(94, 284, "哈密一期   /   智能镜场调度", 33, MINT, "bold")
    cover.rect(94, 350, 90, 5, SUN)
    cover.text(84, 483, "云散之前", 139, FG, "bold")
    cover.text(94, 648, "同一片云，何时要提前调镜？", 43, FG, "bold")
    cover.text(94, 942, "三种运行策略      /      100 秒工程复盘", 30, FG)
    cover.im.save(DEMO / "poster.jpg", quality=95)
    page = (SRC / "template.html").read_text(encoding="utf8")
    page = page.replace("/*THEME*/", (SRC / "screen.css").read_text(encoding="utf8"))
    page = page.replace("/*SCRIPT*/", (SRC / "screen.js").read_text(encoding="utf8"))
    page = page.replace(
        "/*JSON*/",
        json.dumps(payload, separators=(",", ":"), ensure_ascii=False, allow_nan=False).replace(
            "<", "\\u003c"
        ),
    )
    (DEMO / "index.html").write_text(page, encoding="utf-8")
    for f in ("verified.json", "raw_frames.json"):
        shutil.copyfile(VAL / "briefing" / f, DEMO / f)
    proof = DEMO / "source"
    proof.mkdir(exist_ok=True)
    for f in SRC.iterdir():
        if f.is_file() and f.suffix in {".js", ".py", ".cjs", ".html", ".css", ".md"}:
            shutil.copyfile(f, (DEMO if f.name == "README.md" else proof) / f.name)
    print("离线联映页", DEMO / "index.html")


def pack():
    from cspaps.hami_v4.resources import ensure_capacity

    ensure_capacity(OUT, 1)
    validate = read(VAL / "briefing/browser.json")
    check(validate["passed"] and validate["page_sha"] == sha(DEMO / "index.html"), "请先验证当前交互页")
    shutil.copyfile(VAL / "briefing/browser.json", DEMO / "browser.json")
    dst = DEMO.parent / "云散之前-同云对照.zip"
    all_files = sorted(f for f in DEMO.rglob("*") if f.is_file() and f.name != "SHA256SUMS")
    (DEMO / "SHA256SUMS").write_text(
        "".join(f"{sha(f)}  {f.relative_to(DEMO)}\n" for f in all_files), encoding="utf-8"
    )
    with zipfile.ZipFile(dst.with_suffix(".tmp"), "w", compression=zipfile.ZIP_DEFLATED) as z:
        for f in all_files + [DEMO / "SHA256SUMS"]:
            z.write(
                f,
                "同云对照/" + str(f.relative_to(DEMO)),
                zipfile.ZIP_STORED if f.suffix == ".mp4" else zipfile.ZIP_DEFLATED,
            )
    with zipfile.ZipFile(dst.with_suffix(".tmp")) as z:
        check(z.testzip() is None, "压缩包校验失败")
    dst.with_suffix(".tmp").replace(dst)
    dst.with_suffix(".sha256").write_text(f"{sha(dst)}  {dst.name}\n", encoding="utf-8")
    print(dst, dst.stat().st_size)


if __name__ == "__main__":
    import sys

    if "--pack" in sys.argv:
        pack()
    else:
        publish()
