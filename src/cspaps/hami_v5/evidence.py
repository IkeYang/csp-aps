"""Local research provenance. A local match never certifies an instrument or drawing."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from ..hami import PANEL_NAMES, SALT_CP_J_KG_K, SERIES_PATHS
from ..hami_v3.common import CASE, sha
from ..hami_v4.spec import HORIZON, PERIOD, clean, digest, read
from .events import LEAD, TRAVEL

VERSION = "hami-evidence/1"
DESIGN = "哈密50MW聚光集热系统建模数据 · 46bd6bd2d99e"
STATES = dict(
    research="研究假设",
    candidate="候选",
    conflict="冲突",
    missing="缺失",
    expired="过期",
    calibrated="已校准",
    approved="已核准",
    design="设计提资",
    sample="合成示例",
)
LOADS = (
    (25, 89, 213.4),
    (40, 143, 341.4),
    (50, 178, 426.8),
    (60, 214, 512.1),
    (70, 249, 597.5),
    (80, 285, 719.4),
    (90, 320, 768.2),
    (100, 356, 853.6),
)
GAPS = (
    ("竣工与测量", "竣工镜表、双 KKS 版本、当日可用清单、气象站坐标、测控点、塔基与端板偏移"),
    ("光学标定", "近中远场实测光斑质心、宽度、峰值、截获率、反射率与清洁度，标定和留出样本分开"),
    ("受热器", "每屏管数、节距、管排、上下行、集箱、偏流、涂层、壁温测点和换热边界"),
    ("热应力与疲劳", "材料随温度曲线、约束、蠕变与疲劳准则、独立正向复核和实测壁温"),
    ("正式 AFD", "签发文件、版本与有效域、面积和热状态口径、插值规范及可信签发验证器"),
    ("动作与气象", "设备速限、加减速、延迟、到位和光斑回执、鱼眼图像、云距、时钟同步、DNI、自观测、BCS 校准"),
)


def check_layout(model, file):
    """Match signed runtime inputs to the independent survey export by ID, never row order."""
    snapshot = model.s
    path = Path(file)
    item = read(path)
    expected = path.with_name("expected.csv")
    if (
        item.get("schema") != "hami-source-audit/1"
        or item.get("crosswalkSha256") != sha(CASE.with_name("kks_map.csv"))
        or item.get("expectedSha256") != sha(expected)
    ):
        raise ValueError("核查文件与双 KKS 或独立坐标文件版本不一致")
    if (
        any(item.get(k) for k in ("invalid", "unknownStatus", "missingOrRepeatedKKS", "repeatedLocations"))
        or not item["identity"]
        or any(item["identity"].values())
    ):
        raise ValueError("身份冲突或缺少双 KKS 对照记录")
    with expected.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    points = {row["id"]: [float(row[k]) for k in "xyz"] for row in rows}
    ids = [str(i) for i in snapshot.model.field.ids]
    if len(points) != len(rows) or len(ids) != len(points) or set(ids) != set(points):
        raise ValueError("工作簿转换和在用镜号不一致")
    delta = np.asarray([points[i] for i in ids]) - snapshot.model.field.xyz
    xy = np.linalg.norm(delta[:, :2], axis=1).max()
    z = np.abs(delta[:, 2]).max()
    if not np.isfinite(delta).all() or xy > 7.1e-7 or z > 5.1e-7:
        raise ValueError("工作簿转换与在用转心不一致")
    cad = item.get("cad", {})
    cad_ok = bool(cad) and not any(
        cad.get(k) for k in ("missing", "extra", "coordinateMismatch", "unmatchedController")
    )
    return dict(
        status="candidate" if cad_ok else "conflict",
        matched=len(points),
        horizontalMaxM=xy,
        verticalMaxM=z,
        cadMatched=cad.get("matched"),
        cadCoordinatesAgree=cad_ok,
        secondReader=cad.get("secondReader"),
        repeatedLabels=len(cad.get("repeated", {})),
        sourceSha256=sha(path),
        **{
            k: item[k]
            for k in (
                "raw",
                "statusCounts",
                "design",
                "candidate",
                "delta",
                "datum",
                "base",
                "northDegrees",
                "offset",
                "sensitivity",
                "workbook",
                "drawing",
                "expectedSha256",
                "crosswalkSha256",
                "nearestTowerM",
                "minSpacingM",
                "below965",
                "roundTripMaxM",
                "weatherStations",
                "fieldAvailability",
            )
        },
    )


def report(model, source_file=None):
    from .runtime import INTERVAL

    sample = bool(model and model.geometry()["dataset"] == "synthetic")
    if sample:
        layout = dict(status="sample", reason="固定种子生成，仅核验软件行为")
    elif model is None or not source_file:
        layout = dict(status="missing", reason="未载入日计划或未提供独立测绘核查文件 --source-audit")
    else:
        try:
            layout = check_layout(model, source_file)
        except (ValueError, KeyError, TypeError, OSError) as exc:
            layout = dict(status="conflict", reason=str(exc))
    rows = []

    def add(label, value, unit, basis, conversion, module, status="design", source=DESIGN):
        rows.append(
            dict(
                label=label,
                value=value,
                unit=unit,
                basis=basis,
                source=source,
                version=source,
                validFrom=None,
                validUntil=None,
                conversion=conversion,
                status=status,
                module=module,
            )
        )

    add(
        "镜表",
        layout.get("statusCounts"),
        "面",
        "按原序号及双 KKS",
        "移走留档，待定不投，不填空",
        "镜场",
        layout["status"],
        layout.get("workbook", "未绑定工作簿"),
    )
    if "delta" in layout:
        add(
            "设计数量差",
            layout["delta"],
            "面",
            "设计说明 14 366",
            "候选数减设计数，保留全部候选",
            "镜场",
            "conflict" if layout["delta"] else "candidate",
        )
    add(
        "平面基准",
        layout.get("base", [416501.5, 4831770.0])[:2],
        "m",
        "北京 1954，三度带，中央经线 96°E",
        "平移至塔心，东、北、上。地方 B=1001.5 A=770",
        "坐标转换",
        "research",
        "adapt_hami / 1",
    )
    add(
        "格网北偏角",
        layout.get("northDegrees", -0.712612495),
        "°",
        "北起顺时针",
        "近似转至真北，仅在导入时旋转",
        "坐标转换",
        "research",
        "adapt_hami / 1",
    )
    add(
        "转心高程",
        [layout.get("base", [0, 0, 713.9787])[2], layout.get("offset", 4.62)],
        "m",
        "1985 高程，塔基代理与端板偏移",
        "端板 + 偏移 − 塔基，已有 z 不叠加",
        "坐标转换",
        "research",
        "adapt_hami / 1",
    )
    add("禁布半径与最小间距", [125, 9.65], "m", "水平距离", "异常逐项保留", "镜场")
    add(
        "反射面",
        [8.89, 48.5],
        "m / m²",
        "五边形外接直径与有效面积",
        "10 块直角三角片和中间片，间隙 10 mm，玻璃 4 mm",
        "光学与显示",
    )
    add("反射比与斜率", [0.93, 1.6], "1 / mrad", "斜率暂按每轴法向标准差", "反射光斜率标准差取两倍", "光学")
    add(
        "清洁度、跟踪误差、吸收率",
        [0.97, 0, 0.95],
        "1 / mrad / 1",
        "斜距聚焦，未标定",
        "光学等面积矩形，停放暂按水平，联合光线采样",
        "光学",
        "research",
        "case.yaml / joint-rect/1",
    )
    add(
        "吸热中心、直径、受热高",
        [200, 14.15, 15.69],
        "m",
        "塔基相对高程",
        "受热范围 192.155–207.845 m，16 屏",
        "光学与显示",
    )
    add(
        "受热面积",
        [16 * 2.79 * 15.69, np.pi * 14.15 * 15.69],
        "m²",
        "平屏与圆柱近似",
        "采用圆柱面积积分，附加检查点不参与面积",
        "光学",
        "research",
    )
    add("结构高、塔影直径", [18.690, 25], "m", "包络与塔身", "结构区不计受热面积", "遮挡与显示")
    add(
        "N06625 管外径、壁厚、内径",
        [42.2, 1.65, 38.9],
        "mm",
        "内径推算",
        "外径减两倍壁厚，不用纹理推管数",
        "热模型",
    )
    add("发电等级与热负荷", [50, 356], "MWe / MWth", "额定", "电与热分列，不换算收益", "热模型")
    add("额定流量与进出口", [853.6, 290, 565], "kg/s / ℃ / ℃", "额定设计点", "565 ℃ 仅作研究筛查", "热模型")
    add("80% 工况", 719.4, "kg/s", "原表第 6 行", "与额定比例不一致，未改值，未插值", "热模型", "conflict")
    add(
        "等效定比热",
        SALT_CP_J_KG_K,
        "J/(kg K)",
        "按额定点反推",
        "356 MW ÷ 853.6 ÷ 275，未计外损和缓冲罐收益",
        "热模型",
        "research",
    )
    add(
        "换侧串联",
        SERIES_PATHS,
        "屏",
        "北侧分流，四屏后交叉",
        "按焓和流量串联，不按镜数分配",
        "热模型",
        "candidate",
    )
    add(
        "提前量与转向时间",
        [LEAD, TRAVEL],
        "s",
        "虚拟执行",
        "五次角度插值，新增和撤出按到位切换",
        "动作",
        "research",
        "events / 1",
    )
    add(
        "采样、起报、前视",
        [INTERVAL, PERIOD, HORIZON],
        "s",
        "北京时间，确定性模拟",
        "无实测预测精度结论",
        "监视",
        "research",
        "V5",
    )
    runtime = None
    if model:
        runtime = dict(
            day=model.day,
            plan=model.info["digest"],
            snapshot=model.s.signature,
            layoutId=model.geometry()["layoutId"],
            count=model.s.n,
            available=int(model.s.available.sum()),
            layoutSha256=model.s.meta["layout_sha256"],
            loadOptics=model.cfg.get("optics", "legacy"),
            monitorOptics=model.geometry()["optics"],
            afd=model.sc.info,
            source="合成示例" if sample else "候选布置，待竣工核对",
        )
        add(
            "分路流量与每屏库存",
            [*model.flow, model.inventory],
            "kg/s / kg",
            "A、B 分路与单屏混合单元",
            "额定等分时每路 426.8 kg/s、178 MW",
            "热模型",
            "research",
            model.day,
        )
        add(
            "复核线与求解线",
            [model.sc.check, model.sc.work],
            "1",
            "入射面，AFD × 系数",
            "只折减一次",
            "监视",
            "research",
            model.sc.id,
        )
    for name, missing in GAPS:
        add(name, None, "—", "未取得可验证资料", missing, "工程核对", "missing", "待厂方与设计院补充")
    payload = clean(
        dict(
            schema=VERSION,
            states=STATES,
            layout=layout,
            runtime=runtime,
            panels=PANEL_NAMES,
            paths=SERIES_PATHS,
            rows=rows,
            approved=False,
            loads=[
                dict(
                    percent=p,
                    powerMW=q,
                    flowKgS=m,
                    inletC=290,
                    outletC=565,
                    status="conflict" if p == 80 else "design",
                )
                for p, q, m in LOADS
            ],
            missing=[dict(name=k, need=v) for k, v in GAPS],
            notice="全部为研究或候选依据。未提供厂家限值、现场判据及控制权限。",
        )
    )
    return dict(payload, sha256=digest(payload))
