"""Read the pinned A, B and G results. Only use explicitly timed, signed simulation output."""

import csv
import gzip
import json
from functools import lru_cache

import numpy as np
from cspaps.hami_v4.spec import NOTE, OUT, ROOT, sha

DEMO = OUT / "delivery" / "briefing"
VAL = OUT / "validation"
FPS = 24
LENGTH = 100
VERSIONS = {
    "A": ("V4-20261219-001906-fe7c3a", "FILM-20261219-004303-0b742b"),
    "B": ("V4-20261219-001933-247ad2", "FILM-20261219-002045-ebbe12"),
    "G": ("V4-20261219-002158-346d88", "FILM-20261219-005750-ca5bf8"),
}
# The edit briefly stops the receiver at the first simultaneous sample at 112 s.
FREEZE = 1134
HALT = 40 * FPS + FREEZE - 841
TITLES = [
    (0, "云散之前"),
    (10, "同一片云"),
    (22, "恒流保持"),
    (32, "慢泵预警"),
    (40, "提前撤镜"),
    (48, "云散恢复"),
    (HALT / FPS, "同格复核"),
    (65, "串联温升"),
    (75, "三种策略"),
    (85, "盐库存敏感性"),
    (95, "结论"),
]


def check(ok, error):
    if not ok:
        raise ValueError(error)


def read(p):
    return json.loads(p.read_bytes())


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def close(a, b):
    return abs(float(a) - float(b)) < 1e-6


def edit(i):
    if not 0 <= i < LENGTH * FPS:
        raise IndexError(i)
    if i < 528:
        return "B", i + 1
    if i < 768:
        return "A", i - 528 + 121
    if i < 960:
        return "B", 841  # freeze the original issue time while reviewing the forecast
    if i < HALT:
        return "B", 841 + i - 960
    if i < HALT + 240:
        return "B", FREEZE
    if i < 1800:
        return "B", 841 + i - 1200
    if i < 2040:
        return "B", None
    if i < 2280:
        return "G", None
    return "G", 1321 + i - 2280


class Results:
    def __init__(self):
        self.ref = {}
        self.clocks = {}
        self.tracks = {}
        self.sigs = {}
        self.reviews = {}
        self.config = {}
        self.folders = {}
        self.inv = {}
        self.filehashes = {}
        self.log = []
        self.calibration = {}
        self.location = read(VAL / "independent/point.json")
        check(self.location["cell"] == 43032 and self.location["panel"] == "E1", "审计位置不符")

        def store(path, expected=None):
            h = sha(path)
            check(expected is None or expected == h, "摘要不一致 " + str(path))
            self.filehashes[path.relative_to(OUT).as_posix()] = h

        for p in (
            VAL / "independent/same_cell.csv",
            VAL / "independent/point.json",
            VAL / "independent/issue75.csv",
            OUT / "delivery/reviewed.csv",
        ):
            store(p)
        binding = read(ROOT / "cases/hami_v4/release.json")
        mapping = read(OUT / "showcase.json")
        same = rows(VAL / "independent/same_cell.csv")
        all_review = rows(OUT / "delivery/reviewed.csv")
        for code, (run, film) in VERSIONS.items():
            check(binding["films"][code] == film and mapping[code] == run, "工况固定版本不符")
            base = OUT / "runs" / run
            folder = OUT / "films" / run / film
            self.folders[code] = folder
            manifest = read(base / "manifest.json")
            sig = manifest["files"]["scene.json"]
            self.sigs[code] = sig
            store(base / "manifest.json")
            for name in ("scene.json", "timeline.csv", "comparison.csv", "input.json", "decisions.csv"):
                store(base / name, manifest["files"][name])
            self.config[code] = read(base / "input.json")["cfg"]
            meta = read(folder / "status.json")
            check(
                meta["sha"] == sig and meta["fps"] == FPS and meta["run"] == run and meta["id"] == film,
                "影片不一致",
            )
            store(folder / "clock.json", meta["clock_sha256"])
            self.clocks[code] = read(folder / "clock.json")
            for k, row in enumerate(self.clocks[code], 1):
                check(
                    row["run_id"] == run and row["sha"] == sig and row["frame"] == k and row["valid"],
                    "影片帧不一致",
                )
            comps = {r["mode"]: r for r in rows(base / "comparison.csv")}
            for item in all_review:
                if item["id"] != run:
                    continue
                key = code, item["branch"]
                item0 = comps[key[1]]
                check(
                    item["scene_sha"] == sig and item["notice"] == NOTE and item["valid"] == "True",
                    "复核来源不符",
                )
                check(close(item["energy_mwh_th"], item0["energy"]), "能量不一致")
                self.reviews[key] = item
                self.ref[key] = item0
            points = {}
            for q in same:
                if q["id"] == run and q["side"] == "after":
                    check(
                        q["grid"] == "768×192"
                        and q["panel"] == "E1"
                        and close(q["height_m"], self.location["z_m"])
                        and close(q["az_deg"], self.location["az_deg"]),
                        "位置不一致",
                    )
                    points[q["branch"], float(q["t_s"])] = q
            for z in rows(base / "timeline.csv"):
                if z["side"] != "after":
                    continue
                b = z["branch"]
                t = float(z["t"])
                if (b, t) not in points:
                    continue
                q = points[b, t]
                check(
                    q["plan"] == z["plan"]
                    and close(q["flow_a"], z["flow_A"])
                    and close(q["out_a"], z["W8_out_c"])
                    and close(q["power_mw"], z["power_mw"])
                    and close(q["min_all"], z["min_check"]),
                    "帧和审计时钟不一致",
                )
                check(close(float(q["afd"]) * 0.95 - float(q["fd"]), q["check_left"]), "同格余量不一致")
                self.tracks.setdefault((code, b), {})[t] = dict(
                    plan=q["plan"],
                    n=int(z["count"]),
                    flow=float(q["flow_a"]),
                    power=float(q["power_mw"]),
                    a=float(q["out_a"]),
                    b=float(q["out_b"]),
                    fd=float(q["fd"]),
                    afd=float(q["afd"]),
                    left=float(q["check_left"]),
                    low=float(q["min_all"]),
                )
            path = OUT / "refinements" / run / "samples.csv"
            store(path)
            self.inv[code] = {}
            samples = rows(path)
            for x in samples:
                if x["branch"] == "aps":
                    check(
                        x["scene_sha"] == sig and x["valid"] == "True" and x["truncated"] == "False",
                        "库存试算不完整",
                    )
                    self.inv[code].setdefault(int(float(x["kg"])), []).append(x)
            self.calibration[code] = sorted({float(x["dt"]) for x in samples})
        self.keyframes()
        order = rows(OUT / "runs" / VERSIONS["B"][0] / "decisions.csv")
        self.decision = next(r for r in order if r["branch"] == "aps" and float(r["issue_s"]) == 75)
        check(
            self.decision["proposal"] == "cut125"
            and float(self.decision["expected_effect"]) == 83
            and close(self.decision["forecast_crossing"], self.ref["B", "hold"]["first"]),
            "决策已变化",
        )
        self.forecast = [r for r in rows(VAL / "independent/issue75.csv") if r["mode"] == "hold"]
        check(
            [float(r["valid_s"]) for r in self.forecast] == list(range(75, 256))
            and all(
                r["id"] == VERSIONS["B"][0] and int(r["issued"]) == 75 and r["panel"] == "E1"
                for r in self.forecast
            ),
            "非第75秒预报",
        )
        self.cross = float(self.decision["forecast_crossing"])
        self.gain = float(self.reviews["B", "aps"]["gain_mwh_th"])
        self.more = int(self.reviews["B", "aps"]["min_online"]) - int(
            self.reviews["B", "conservative"]["min_online"]
        )
        check(
            self.more == 633
            and close(
                self.gain,
                float(self.ref["B", "aps"]["energy"]) - float(self.ref["B", "conservative"]["energy"]),
            ),
            "收益不一致",
        )
        heat = VAL / "receiver/B112.csv.gz"
        ref = read(heat.parent / "source.json")
        check(ref["scene"] == self.sigs["B"] and ref["time_s"] == 112, "展开图错配")
        store(heat, ref["files"][heat.name])
        with gzip.open(heat, "rt", encoding="utf-8-sig") as file:
            values = np.loadtxt(file, delimiter=",", skiprows=1, usecols=(0, 8, 13))
        check(np.array_equal(values[:, 0], np.arange(768 * 192)), "展开图索引不完整")
        self.maps = {}
        for j, branch in enumerate(("hold", "aps"), 1):
            a = values[:, j].reshape(192, 768)
            check(
                close(a.ravel()[43032], self.point("B", branch, 112)["left"])
                and close(np.min(a), self.point("B", branch, 112)["low"]),
                "展开图数值不一致",
            )
            check(np.count_nonzero(a < 0) == (17 if j == 1 else 0), "越线格数不一致")
            self.maps[branch] = a

    def point(self, c, b, t):
        return self.tracks[c, b][t]

    def keyframes(self):
        diff = {k for k, v in self.config["A"].items() if v != self.config["B"][k]}
        check(diff == {"pump", "pump_delay", "up", "down"}, "两组输入差异超出泵响应")
        b = self.config["B"]
        check(
            b["inventory"] == 2000
            and b["delay"] == 8
            and b["tail"] == 360
            and b["dt"] == 1
            and b["scope"] == "E1",
            "工况不符",
        )
        for c in "ABG":
            check(self.point(c, "aps", 0)["plan"] == self.point("A", "aps", 0)["plan"], "初始镜单不同")
            check(self.reviews[c, "aps"]["passed"] == "True", "APS 未通过")
            check(sorted(self.inv[c]) == [1500, 1750, 2000, 2250, 2500], "库存档位不符")
        for t in range(361):
            check(self.point("A", "hold", t) == self.point("A", "aps", t), "恒流出现额外动作")
            for tag in ("fd", "power", "plan", "n"):
                check(self.point("A", "hold", t)[tag] == self.point("B", "hold", t)[tag], "同云对照不一致")
        check(
            self.reviews["B", "hold"]["passed"] == "False"
            and self.reviews["B", "conservative"]["passed"] == "True",
            "对照资格不符",
        )
        for code in ("B", "G"):
            check(self.reviews[code, "aps"]["comparison_allowed"] == "True", "复核未授权比较")
        check(
            all(len(x) == 3 and all(r["passed"] == "True" for r in x) for x in self.inv["G"].values()),
            "G 未通过",
        )
        check(
            [k for k in sorted(self.inv["B"]) if not self.passed("B", k)] == [1500, 1750], "B 库存结论变化"
        )
        for i in range(LENGTH * FPS):
            code, n = edit(i)
            record = {
                "frame": i + 1,
                "s": round(i / FPS, 7),
                "case": code,
                "run": VERSIONS[code][0],
                "scene_sha": self.sigs[code],
            }
            if n:
                r = self.clocks[code][n - 1]
                t = r["sim_s"]
                check(r["branch"] == "aps", "非主画面")
                pair = r.get("reference")
                for tag, frame in (("aps", n), ("hold", pair)):
                    if not frame:
                        continue
                    a = self.clocks[code][frame - 1]
                    pt = self.point(code, tag, t)
                    check(
                        a["branch"] == tag
                        and a["sim_s"] == t
                        and a["plan"] == pt["plan"]
                        and a["online"] == pt["n"]
                        and close(a["margin"], pt["low"])
                        and close(a["mw"], pt["power"])
                        and close(a["a"], pt["a"])
                        and close(a["b"], pt["b"]),
                        "影片帧与逐秒表不一致",
                    )
                if 960 <= i < 1560:
                    check(bool(pair), "缺少同步保持镜单画面")
                record.update(clip=VERSIONS[code][1], raw=n, hold_raw=pair, sim_s=t, plan=r["plan"])
            self.log.append(record)
        check(self.log[HALT]["sim_s"] == 112 and self.log[768]["sim_s"] == 75, "预报或定格时钟不一致")

    def peak(self, c, kg):
        return max(max(float(v["peak_a"]), float(v["peak_b"])) for v in self.inv[c][kg])

    def passed(self, c, kg):
        return all(v["passed"] == "True" for v in self.inv[c][kg])

    @lru_cache(maxsize=24)
    def image_path(self, c, n):
        return self.folders[c] / "raw" / f"{n:06d}.png"
