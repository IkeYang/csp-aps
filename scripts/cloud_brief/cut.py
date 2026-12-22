"""Storyboard. A / B compare pump response, B compares strategies, G retests inventories."""

from PIL import Image
from design import (
    BG,
    DIM,
    FG,
    LINE,
    MINT,
    PANEL,
    SKY,
    SOFT,
    SUN,
    WARN,
    Canvas,
    ease,
    heatmap,
    metric,
    photo,
)
from evidence import FPS, HALT


class Cut:
    def __init__(self, r):
        self.r = r
        self.tiles = {b: heatmap(a) for b, a in r.maps.items()}
        self.series = {
            (c, k): [(t, p[k]) for t, p in f.items()]
            for c, f in r.tracks.items()
            for k in ("power", "flow", "a", "b", "low")
        }
        self.forecast = [(float(v["valid_s"]), float(v["left"])) for v in r.forecast]

    def render(self, i):
        r = self.r
        key = r.log[i]
        t = key.get("sim_s")
        code = key["case"]

        def frame():
            return photo(r.image_path(code, key["raw"]))

        sec = i / FPS
        if t is not None:
            v = r.point(code, "aps", t)
            u = r.point(code, "hold", t)
        if i < 240:
            g = Canvas(frame().copy())
            g.darken(0, (0, 235), (0.25, 212), (0.52, 20), (1, 0))
            g.darken(1, (0, 118), (0.3, 0), (0.66, 0), (1, 192))
            p = ease((sec % 5) * 1.5)
            if i < 120:
                g.text(94, 291, "哈密一期   /   智能镜场调度", 33, MINT, "bold")
                g.rect(94, 350, 90 * p, 5, SUN)
                g.text(84, 483 + (1 - p) * 24, "云散之前", 139, FG, "bold", opacity=p)
                g.text(
                    94, 648, "同一片云，何时要提前调镜？", 43, FG, "bold", opacity=ease((sec - 0.65) * 1.9)
                )
            else:
                g.text(94, 278, "两次仿真，同一份晴空镜单", 36, MINT, "bold")
                X = g.text(88, 442, f"{v['n']:,}", 155, FG, "num", opacity=p)
                g.text(X + 22, 478, "面在投", 42, FG, "bold", opacity=p)
                g.text(95, 603, "改变熔盐泵的响应方式", 44, FG, "bold")
                g.text(95, 682, "观察同一处受热面还能承受多少热流", 31, DIM)
            g.frame(i, "吸热器数字孪生    /    镜场与光路示意", t)
        elif i < 528:
            g = Canvas(frame().copy())
            g.darken(0, (0, 232), (0.245, 211), (0.50, 28), (0.78, 0))
            g.darken(1, (0, 120), (0.13, 5), (0.81, 0), (1, 196))
            g.text(88, 180, "相同的天气与起点", 30, MINT, "bold")
            g.tex(88, 278, "云影进入镜场" if i < 384 else "光照减弱，慢泵开始降流", 53)
            g.metric(90, 407, "全场吸收光功率", f"{v['power']:.2f}", "MW", FG, 68)
            g.metric(90, 610, "恒流时的 A 路流量", f"{r.point('A', 'aps', t)['flow']:.1f}", "kg/s", SKY, 56)
            g.metric(90, 770, "慢泵时的 A 路流量", f"{v['flow']:.1f}", "kg/s", SUN, 56)
            g.tex(88, 950, "此时两组都没有撤镜，遮云只让部分镜子接收的辐照减弱。", 31)
            g.frame(i, "共用云影    /    向东移动 9 m/s", t)
        elif i < 768:
            g = Canvas()
            g.im.paste(frame().resize((1192, 671), Image.Resampling.LANCZOS), (84, 212))
            g.text(84, 158, "恒流下，整段云事件可以保持原镜单", 50, FG, "bold")
            g.tex(1340, 226, "A 路流量恒定", 31, SKY)
            g.text(1340, 300, f"{v['flow']:.1f} kg/s", 56, FG, "num")
            g.metric(1340, 445, "全场最小复核余量", metric(v["low"]), "kW/m²", MINT, 67)
            g.metric(1340, 645, "W8 出口盐温", f"{v['a']:.2f}", "°C", FG, 67)
            g.text(1340, 850, "E8 出口盐温", 26, DIM)
            g.text(1822, 850, f"{v['b']:.2f} °C", 34, FG, "small", "r")
            g.text(88, 945, "六分钟复盘结果", 30, SKY, "bold")
            g.text(
                365,
                945,
                f"13,731 面始终在投。两路都通过筛查，整圈最小复核余量为 {float(r.reviews['A', 'aps']['min_left_kw_m2']):+.2f} kW/m²。",
                30,
                FG,
                "base",
                mx=1460,
            )
            g.frame(i, "A    /    恒定流量    /    0 面额外动作", t)
        elif i < 960:
            g = Canvas()
            # Original archived publication, not the retrospective simulation timeline.
            g.title("慢泵   /   第 75 秒发布的预测", "如果等到云散再发令，来得及吗？", sec - 32)
            g.text(90, 340, "E1 指定格的复核余量   ·   保持原镜单   ·   kW/m²", 29, DIM, "bold")
            g.rect(86, 390, 1100, 429, PANEL)
            x, y, w, h = 183, 436, 936, 302
            end = 75 + 65 * ease((sec - 32.25) / 3.3)
            g.chart(
                (x, y, w, h),
                [(self.forecast, SUN)],
                (75, 140),
                (-25, 370),
                [0, 100, 200, 300],
                end=end,
                limit=0,
                x_ticks=[75, 90, 104, 112, 130, 140],
            )
            if end >= 112:
                X = x + w * 37 / 65
                Y = y + (370 + 1.857085) / 395 * h
                g.line(X, Y, X, Y - 178, WARN, 3)
                g.dot(X, Y, 9, WARN)
                g.text(X + 21, Y - 161, "第 112 秒", 25, FG, "bold")
                g.text(X + 21, Y - 101, metric(self.forecast[37][1]), 45, WARN, "num")
            g.metric(1254, 414, "预计首次触及复核线", f"{r.cross:.3f}", "s", SUN, 65)
            g.line(1254, 569, 1826, 569, LINE)
            g.metric(1254, 625, "从第 104 秒云散算起", f"{r.cross - 104:.3f}", "s", FG, 65)
            g.text(1254, 790, "模拟请求到生效需 8 秒", 34, WARN, "bold")
            g.text(
                90,
                898,
                "可用时间少于 8 秒，需提前干预。图中放大了 180 秒预测窗口内最先触线的时段。",
                32,
                FG,
                "bold",
                opacity=ease((sec - 35.3) * 2),
            )
            g.text(
                90, 958, "云散从第 104 秒持续到第 112 秒。模拟泵延迟 9 秒，增流上限为 0.55 kg/s²。", 25, DIM
            )
            g.frame(i, "B    /    保持原镜单的预测    /    云散前决策", 75)
        elif HALT <= i < HALT + 240:
            g = Canvas()
            self.audit(g, i)
            g.frame(i, "B    /    第 112 秒定格    /    E1 同格对照", 112)
        elif i < 1560:
            g = Canvas()
            compare = photo(r.image_path(code, key["hold_raw"]))
            for j, (im, pt, color, header) in enumerate(
                ((compare, u, SUN, "保持原镜单"), (frame(), v, MINT, "提前干预"))
            ):
                x = 84 + 886 * j
                g.im.paste(
                    im.crop((400, 100, 1520, 980)).resize((864, 679), Image.Resampling.LANCZOS), (x, 212)
                )
                g.label(x, 158, color, header, 34)
                g.text(x + 864, 158, f"{pt['n']:,} 面在投", 33, FG, "bold", "r")
                g.rect(x, 779, 864, 112, PANEL)
                g.text(x + 26, 835, "E1 同格复核余量", 27, DIM)
                g.text(x + 710, 835, metric(pt["left"]), 52, color if pt["left"] >= 0 else WARN, "num", "r")
                g.text(x + 838, 841, "kW/m²", 26, DIM, "base", "r")
            msg = (
                "第 75 秒请求撤出 125 面。动作生效之前，两侧镜单和热流保持一致。"
                if t < 83
                else "第 83 秒撤镜生效。右侧仍有 13,606 面在投。"
                if t < 104
                else "太阳辐照恢复时，保持原镜单的 E1 局部热流越过复核线。"
                if t >= 112
                else "云影消散，热流开始恢复。两侧使用同一时刻的分路流量。"
            )
            g.text(88, 945, msg, 32, FG, "bold")
            g.frame(i, "B    /    慢泵    /    双视窗同步回放", t)
        elif i < 1800:
            g = Canvas(frame().copy())
            g.darken(0, (0, 241), (0.36, 220), (0.66, 116), (1, 56))
            g.darken(1, (0, 100), (0.2, 0), (0.65, 0), (1, 190))
            g.text(90, 190, "云散以后，还要等下游温峰", 51, FG, "bold")
            g.route(90, 303, t)
            g.rect(86, 384, 1008, 442, BG)
            g.text(115, 436, "W8 出口盐温    /    °C", 30, FG, "bold")
            g.text(1054, 436, "筛查线 565 °C", 25, WARN, "bold", "r")
            g.chart(
                (194, 491, 840, 250),
                [(self.series[("B", b), "a"], col) for b, col in [("hold", SUN), ("aps", MINT)]],
                (115, 270),
                (539, 572),
                [540, 550, 560, 570],
                min(270, t),
                565,
                t,
                [120, 150, 180, 210, 240, 270],
            )
            for j, (p, txt, c) in enumerate(((u, "保持原镜单", SUN), (v, "提前干预", MINT))):
                x = 1150 + j * 367
                g.rect(x, 384, 316, 442, BG)
                g.label(x + 23, 438, c, txt, 28)
                g.text(x + 23, 541, "W8  /  A 路", 24, DIM)
                g.text(x + 22, 605, f"{p['a']:.2f} °C", 43, WARN if p["a"] > 565 else FG, "num")
                g.text(x + 23, 695, "E8  /  B 路", 24, DIM)
                g.text(x + 22, 756, f"{p['b']:.2f} °C", 43, FG, "num")
            if t < 163:
                msg = "熔盐流过 E4 后交叉进入 W5，最终从 W8 流出。两路分别取峰，不能只看混合出口。"
            else:
                msg = "保持原单时 W8 在第 163 秒达到 569.07 °C。提前干预后的峰值为 564.91 °C。"
            g.text(88, 935, msg, 33, FG, "bold")
            g.frame(i, "B    /    双盐路逐屏传热    /    单屏库存 2,000 kg", t)
        elif i < 2040:
            g = Canvas()
            self.compare(g, i)
            g.frame(i, "B    /    三种策略    /    相同的 360 秒事件")
        elif i < 2280:
            g = Canvas()
            self.uncertainty(g, i)
            g.frame(i, "B 与 G    /    盐库存敏感性    /    固定各自的调度指令")
        else:
            g = Canvas(frame().copy())
            g.darken(0, (0, 236), (0.39, 185), (0.8, 35), (1, 5))
            g.darken(1, (0, 115), (0.4, 0), (1, 188))
            g.text(95, 288, "下一步    /    现场事件复盘", 33, MINT, "bold")
            g.text(90, 444, "先取一场完整的云散记录", 73, FG, "bold")
            g.text(95, 599, "对齐云图、镜控回执、分路流量与盐温", 37, FG)
            g.text(95, 685, "用厂方限值和实测动作重新核对每一格", 37, FG)
            g.text(95, 909, "全片采用工程模型与模拟对照。现场可保留的镜数仍待验证。", 29, DIM, "bold")
            g.frame(i, "G    /    镜场恢复    /    离线研究", t)
        return g.im

    def audit(self, g, i):
        r = self.r
        t = (i - HALT) / FPS
        if t < 4:
            g.title("同一片云，同一镜单，同一个位置", "光照已经恢复，泵的响应改变了复核线")
            g.text(
                90,
                340,
                "E1    /    方位 11.484°    /    标高 196.772 m    /    热流与余量均为 kW/m²",
                28,
                DIM,
            )
            for x, h in (
                (100, "泵状态"),
                (540, "A 路流量  kg/s"),
                (860, "入射 FD"),
                (1150, "原始 AFD"),
                (1480, "复核线"),
                (1810, "复核余量"),
            ):
                g.text(x, 470, h, 28, DIM, "bold", "l" if x == 100 else "r")
            g.line(90, 516, 1830, 516, LINE)
            for j, (code, cap, c) in enumerate([("A", "恒流", SKY), ("B", "慢泵", SUN)]):
                pt = r.point(code, "hold", 112)
                y = 592 + j * 155
                if j == 1:
                    g.rect(87, y - 72, 1742, 144, PANEL)
                g.label(104, y, c, cap, 36)
                for x, num in (
                    (540, pt["flow"]),
                    (860, pt["fd"]),
                    (1150, pt["afd"]),
                    (1480, pt["afd"] * 0.95),
                ):
                    g.text(x, y, f"{num:,.2f}", 53, FG, "num", "r")
                g.text(1810, y, metric(pt["left"]), 60, MINT if pt["left"] > 0 else WARN, "num", "r")
            g.text(92, 912, "复核余量 = 0.95 × AFD − FD", 36, FG, "bold")
            g.text(1830, 912, "慢泵下低于模拟 AFD，但未保住 5% 的预留。", 30, SUN, "bold", "r")
        else:
            delta = r.point("B", "hold", 112)["fd"] - r.point("B", "aps", 112)["fd"]
            g.text(86, 164, f"两种镜单在白框内的入射热流相差 {delta:.2f} kW/m²", 49, FG, "bold")
            g.text(
                88,
                245,
                "E1 局部展开    /    全宽 48 列 × 20 行    /    白框选中同一格    /    复核余量，单位 kW/m²",
                26,
                DIM,
            )
            for x, c, k in ((1332, WARN, "越线"), (1485, SUN, "近边界"), (1666, MINT, "余量较大")):
                g.label(x, 245, c, k, 25)
            for j, (b, name, c) in enumerate((("hold", "原单保持", SUN), ("aps", "提前撤镜", MINT))):
                p = r.point("B", b, 112)
                x = 96 + 910 * j
                g.label(x, 332, c, name, 32)
                g.text(
                    x + 768,
                    332,
                    f"同格 {metric(p['left'])}",
                    34,
                    WARN if p["left"] < 0 else MINT,
                    "bold",
                    "r",
                )
                g.im.paste(self.tiles[b], (x, 385))
                g.text(
                    x,
                    885,
                    f"全场越线格数    {int((r.maps[b] < 0).sum())}",
                    30,
                    WARN if j == 0 else MINT,
                    "bold",
                )
                g.text(x + 768, 885, f"全场最小余量    {metric(p['low'])}", 30, FG, "bold", "r")
            g.text(90, 959, "复核覆盖 16 屏。干预后的全场最紧位置移至 W3，仍有 11.35 kW/m² 余量。", 26, DIM)

    def compare(self, g, i):
        r = self.r
        t = i / FPS - 75
        g.title(
            "慢泵   /   每屏 2,000 kg   /   模拟保守策略提前撤出 E1 在投镜的 60%",
            "只在全过程通过的策略之间比较吸收热量",
            t,
        )
        heads = [
            (104, "策略"),
            (618, "最低在投镜数"),
            (995, "最高出口盐温 °C"),
            (1410, "吸收热量 MWh（热）"),
            (1808, "模型复核"),
        ]
        for x, s in heads:
            g.text(x, 372, s, 29, DIM, "bold", "l" if x == 104 else "r")
        for j, (b, name, c) in enumerate(
            (("hold", "保持原单", SUN), ("conservative", "模拟预撤", SKY), ("aps", "动态 APS", MINT))
        ):
            a = r.reviews["B", b]
            y = 482 + j * 110
            if j == 2:
                g.rect(85, y - 52, 1748, 108, PANEL)
            g.line(86, y - 55, 1832, y - 55, LINE)
            g.label(109, y, c, name, 34)
            g.text(618, y, f"{int(a['min_online']):,}", 42, FG, "num", "r")
            g.text(995, y, f"{float(a['peak_c']):.3f}", 42, WARN if j == 0 else FG, "num", "r")
            g.text(1410, y, f"{float(a['energy_mwh_th']):.6f}", 42, SOFT if j == 0 else FG, "num", "r")
            g.text(1808, y, "超限，剔除" if j == 0 else "通过", 33, WARN if j == 0 else MINT, "bold", "r")
        g.line(86, 761, 1832, 761, LINE)
        op = ease((t - 1.6) * 1.3)
        g.text(90, 856, "相比模拟预撤", 32, FG, "bold", opacity=op)
        g.text(390, 856, "最低在投多", 31, DIM, opacity=op)
        g.text(597, 856, f"{r.more}", 73, MINT, "num", opacity=op)
        g.text(752, 856, "面", 30, DIM, opacity=op)
        g.text(948, 856, "六分钟多吸收", 31, DIM, opacity=op)
        g.text(1194, 856, f"{r.gain:.4f}", 73, MINT, "num", opacity=op)
        g.text(1470, 856, "MWh（热）", 31, DIM, opacity=op)
        g.text(90, 958, "保持原单的热量仅供诊断。比较使用未舍入结果，模拟预撤尚无现场记录校准。", 26, DIM)

    def uncertainty(self, g, i):
        r = self.r
        t = i / FPS - 85
        g.title("模型边界   /   同一事件，逐档复核", "盐库存不确定时，只撤 125 面还够吗？", t)
        g.text(90, 340, "取每档各积分步长和两路出口的最高温度    /    °C", 28, DIM)
        g.label(1020, 340, SUN, "B    撤 125 面", 28)
        g.label(1300, 340, MINT, "G    撤 250 面", 28)
        g.label(1580, 340, WARN, "筛查线 565", 28)
        x, y, w, h = 183, 428, 1573, 310
        g.chart((x, y, w, h), [], (1500, 2500), (559, 569), [560, 562, 564, 566, 568], limit=565)
        for k, kg in enumerate(sorted(r.inv["B"])):
            X = x + k * w / 4
            g.text(X, y + h + 43, f"{kg:,} kg/屏", 24, DIM, "bold", "c")
            yb = y + (569 - r.peak("B", kg)) * h / 10
            yg = y + (569 - r.peak("G", kg)) * h / 10
            g.line(X, yb, X, yg, SOFT, 4)
            for letter, Y, c in (("B", yb, SUN), ("G", yg, MINT)):
                p = r.peak(letter, kg)
                g.dot(X, Y, 10, c)
                g.text(
                    X,
                    Y + (-37 if letter == "B" else 38),
                    f"{p:.2f}",
                    30,
                    c if r.passed(letter, kg) else WARN,
                    "num",
                    "c",
                )
        g.text(
            87,
            879,
            "B 在较小的两档库存下超温。G 重新安排投撤时刻，五档库存和三种步长共 15 组均通过。",
            32,
            FG,
            "bold",
            mx=1750,
        )
        g.text(
            87,
            956,
            "G 的最不利出口峰值为 564.212 °C。两组分别采用各自的时间步，结果不能直接相减来估计单次撤镜的效果。",
            25,
            DIM,
            mx=1740,
        )
