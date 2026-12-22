"""Versioned, pointwise incident AFD in kW/m². Every solver and audit calls this module."""
from __future__ import annotations

import csv
import io
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from .common import BRANCH, NAMES, NOTE, ROOT, location

PRESETS_FILE = ROOT/"cases"/"hami_v3"/"afd_presets.yaml"
if not PRESETS_FILE.is_file():
    PRESETS_FILE = Path(__file__).resolve().parents[1]/"data/twin5/afd_presets.yaml"
BOOK = yaml.safe_load(PRESETS_FILE.read_text(encoding="utf8"))
DEFAULT = BOOK["defaults"]
VERSION = BOOK["version"]
ALL = tuple(map(str, NAMES))
MODES = ("off_fixed", "temperature", "flow", "combined")


def preset(code="S3-P0", **values):
    if not isinstance(code, str) or len(code.split("-")) != 2:
        raise ValueError("未知预设编号")
    level, shape = code.split("-")
    if level not in BOOK["severity"] or shape not in BOOK["profiles"]:
        raise ValueError("未知档位或曲线编号")
    return {**DEFAULT, "severity":level, "profile":shape, **values}


def finite(x, name, lo=None, hi=None):
    if isinstance(x, bool):
        raise ValueError(f"{name} 需要数值")
    try:
        x = float(x)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"{name} 需要数值") from exc
    if not np.isfinite(x) or (lo is not None and x < lo) or (hi is not None and x > hi):
        raise ValueError(f"{name} 超出有效范围")
    return x


def profile(p, u, beta):
    xi = 2*np.asarray(u,dtype=float)-1
    if np.any(np.abs(xi)>1) or not np.isfinite(xi).all():
        raise ValueError("相对高度超出 [0,1]")
    if p == "P0":
        return np.ones_like(xi)
    if p in ("P1","P2"):
        return 1+(1 if p=="P1" else -1)*beta*xi
    if p in ("P3","P4"):
        return 1+(1 if p=="P3" else -1)*beta*.5*(1-3*xi**2)
    raise ValueError("曲线编号无效")


def physical_factor(p, beta, bands):
    """Integrate polynomial with fixed physical width on valid height bands, independently of mesh."""
    data=np.asarray(bands, dtype=float)
    if data.ndim!=2 or data.shape[1]!=3 or data.shape[0]==0:
        raise ValueError("受热面积分段需要起始高度、终止高度和宽度三列")
    u, v, widths = data.T
    if (not np.isfinite([u,v,widths]).all() or np.any((v<=u)|(u<0)|(v>1)|(widths<=0))
            or np.any(u[1:]<v[:-1])):
        raise ValueError("有效受热面分段应有序、互不重叠且宽度为正")
    f = (profile(p,u,beta)+4*profile(p,(u+v)/2,beta)+profile(p,v,beta))/6
    return float(np.average(f,weights=widths*(v-u)))


def parse_table(text, panels, *, include_flags=False):
    if not isinstance(text,str):
        raise ValueError("缺少输入 CSV 内容")
    reader = csv.DictReader(io.StringIO(text.lstrip("\ufeff")))
    if not {"panel","u","value","type","unit"}.issubset(reader.fieldnames or []):
        raise ValueError("CSV 必须声明 panel,u,value,type,unit")
    if len(set(reader.fieldnames)) != len(reader.fieldnames):
        raise ValueError("CSV 不能有重复列名")
    table = {p:[] for p in panels}
    columns = set(reader.fieldnames) - {"panel", "u", "value", "type", "unit", "forbidden", "zero_capacity"}
    if columns:
        raise ValueError("不支持这些限值维度或字段 " + ", ".join(sorted(columns)))
    flags = {p:[] for p in panels}
    kinds = set()
    for line,row in enumerate(reader,2):
        if None in row:
            raise ValueError(f"CSV 第 {line} 行列数超出表头")
        p = row["panel"]
        kind = row["type"]
        kinds.add(kind)
        if p not in table or kind not in ("absolute","shape") or len(kinds)!=1:
            raise ValueError(f"CSV 第 {line} 行屏号或类型不符")
        if row["unit"] != ("kW/m2" if kind=="absolute" else "1"):
            raise ValueError(f"CSV 第 {line} 行单位与类型不匹配")
        u = finite(row["u"],f"第 {line} 行高度",0,1)
        x = finite(row["value"],f"第 {line} 行限值",0)
        flag = (row.get("forbidden") or "false").lower()
        zero = (row.get("zero_capacity") or "false").lower()
        forbidden, capacity = flag in {"true","1"}, zero in {"true","1"}
        if (not {flag,zero} <= {"true","1","false","0"} or (x==0) != (forbidden or capacity)
                or (forbidden and capacity)):
            raise ValueError(f"CSV 第 {line} 行零限值须显式区分禁照或零容量")
        flags[p].append(forbidden)
        if table[p] and u<=table[p][-1][0]:
            raise ValueError(f"CSV 第 {line} 行 {p} 高度必须严格递增")
        table[p].append((u,x))
    for p, data in table.items():
        if len(data)<2 or data[0][0]!=0 or data[-1][0]!=1:
            raise ValueError(f"{p} 缺少屏底或屏顶")
    return (kinds.pop(), table, flags) if include_flags else (kinds.pop(), table)


def incident_basis(values, basis, alpha, area_basis="receiver_surface"):
    arr = np.asarray(values, dtype=float)
    if area_basis!="receiver_surface" or not np.isfinite(arr).all() or (arr<0).any():
        raise ValueError("限值无效或缺少几何面积映射")
    if basis=="incident":
        return arr
    if basis!="absorbed" or np.any(np.asarray(alpha)<=0) or not np.isfinite(alpha).all() or np.any(np.asarray(alpha)>1):
        raise ValueError("限值口径或吸收率无效")
    return arr / alpha


def resolve(spec):
    if isinstance(spec,str):
        spec = preset(spec)
    if not isinstance(spec,dict):
        raise ValueError("场景必须为配置或预设编号")
    if spec == {"schema":"hami-legacy-0.9","incident_afd_kw_m2":1000}:
        spec=preset(migration="hami-legacy-0.9 → S3-P0")
    required = set(DEFAULT)
    missing = required - set(spec)
    if missing:
        raise ValueError("缺少场景字段 "+", ".join(sorted(missing)))
    extra = set(spec)-required-{"mean_kw","csv","thermal","name","migration","bands"}
    if extra:
        raise ValueError("未知场景字段 "+", ".join(sorted(extra)))
    code = str(spec["severity"])+"-"+str(spec["profile"])
    preset(code)
    if spec["preset_version"]!=VERSION:
        raise ValueError("预设版本不匹配")
    if spec["unit"]!="kW/m2" or spec["basis"]!="incident":
        raise ValueError("场景只接受同受热面积的入射 kW/m2")
    if spec["source"]=="approved":
        raise ValueError("厂方核准表不可用，缺少有效域及签发文件")
    if spec["source"] not in ("synthetic","custom","csv"):
        raise ValueError("未知限值来源")
    if spec["state_modifier"] not in MODES or spec["initial_state"] not in ("recompute_static","fixed_old"):
        raise ValueError("未知热状态或初态来源")
    from copy import deepcopy
    cfg = deepcopy(spec)
    for k,maximum in (("beta",.2),("margin",.99),("solver_reserve",.99)):
        cfg[k] = finite(spec[k],k,0,maximum)
    if cfg["margin"]+cfg["solver_reserve"]>=1:
        raise ValueError("两项裕度之和必须小于 1")
    scope = spec["scope"]
    if scope == "all_panels":
        scope = list(ALL)
    elif isinstance(scope,str):
        scope = [scope]
    if not isinstance(scope,(list,tuple)) or not scope or any(p not in ALL for p in scope) or len(scope)!=len(set(scope)):
        raise ValueError("应用屏集合无效")
    panels = tuple(p for p in ALL if p in scope)
    cfg["scope"] = list(panels) if panels!=ALL else "all_panels"
    bg = preset(spec["background"])
    level = BOOK["severity"][spec["severity"]]
    if "mean_kw" in spec and spec["source"] not in ("custom","csv"):
        raise ValueError("修改平均值时请另存为自定义")
    mean = finite(cfg.get("mean_kw",level),"L₀",1.e-8)
    if "name" in cfg and (not isinstance(cfg["name"],str) or len(cfg["name"])>96):
        raise ValueError("自定义名称过长")
    if not isinstance(cfg.get("thermal",{}),dict) or set(cfg.get("thermal",{}))-set(BOOK["thermal"]):
        raise ValueError("未知温度或流量参数")
    t = {k:finite(v,k) for k,v in {**BOOK["thermal"],**cfg.get("thermal",{})}.items()}
    if not (0<=t["a"]<1 and 0<=t["b"]<1 and t["flow_ref"]>0 and 0<t["r_min"]<t["r_max"]
            and t["t_min"]<t["t_max"] and 1<=t["iterations"]<=60 and t["iterations"].is_integer()
            and min(t["tol_temperature_c"],t["tol_limit_kw"])>0):
        raise ValueError("热状态参数无效")
    t["iterations"]=int(t["iterations"])
    cfg["thermal"]=t
    kind, table, digest, flags = "", {}, "", {}
    if spec["source"]=="csv":
        kind,table,flags = parse_table(spec.get("csv"),panels,include_flags=True)
        digest = hashlib.sha256(spec["csv"].encode()).hexdigest()
    elif "csv" in spec:
        raise ValueError("CSV 数据须明确选择 csv 来源")
    factors = np.ones(16)
    if "bands" in spec and (not isinstance(spec["bands"],dict) or not set(spec["bands"])<=set(panels) or table):
        raise ValueError("受热面积分段必须与解析曲线和作用屏一致")
    for i,p in enumerate(ALL):
        if p in cfg.get("bands",{}):
            factors[i]=physical_factor(cfg["profile"],cfg["beta"],cfg["bands"][p])
        if kind=="shape" and p in table:
            x,y = np.asarray(table[p]).T
            factors[i]=np.sum((y[:-1]+y[1:])*.5*np.diff(x))
            if factors[i]<=0:
                raise ValueError("无量纲形状面积积分须大于零")
    raw = json.dumps(cfg,sort_keys=True,ensure_ascii=False,allow_nan=False)
    cid=hashlib.sha256((raw+json.dumps(BOOK,sort_keys=True)).encode()).hexdigest()[:16]
    return Scenario(cfg,code,cid,panels,bg,mean,factors,table,kind,digest,flags)


@dataclass(frozen=True)
class Scenario:
    cfg: dict
    code: str
    id: str
    panels: tuple
    bg: dict
    level: float
    factors: np.ndarray
    table: dict
    kind: str
    digest: str
    flags: dict

    @property
    def check(self):
        return 1-self.cfg["margin"]

    @property
    def work(self):
        return self.check-self.cfg["solver_reserve"]

    @property
    def modifier(self):
        return self.cfg["state_modifier"]

    @property
    def info(self):
        return dict(id=self.id,code=self.code,config=self.cfg,panels=self.panels,
                    L0=None if self.kind=="absolute" else self.level,area_basis="receiver_surface",
                    unit="kW/m2",basis="incident",version=VERSION,factors=self.factors,
                    source=self.cfg["source"],table_type=self.kind,sha256=self.digest,notice=NOTE,
                    domain=dict(u=[0,1],panel=list(ALL),state=self.cfg["thermal"]),
                    temperature_proxy="mean of panel inlet and outlet",flow_basis="branch",
                    interpolation="屏内分段线性" if self.table else "逐屏解析函数",
                    unsupported=["tube","lateral","direction","history"],
                    check=self.check, work=self.work, approved=False, approval="正式限值未就绪",
                    protocol="incident-afd/2", signedBy=None, validUntil=None)

    def forbidden(self, panel, u):
        """Both endpoints flagged => whole segment. A lone vertex is a point."""
        panel,u = np.broadcast_arrays(np.asarray(panel),np.asarray(u,float))
        result = np.zeros(panel.shape, dtype=bool)
        for name, flags in self.flags.items():
            mask = panel == ALL.index(name)
            x = np.asarray(self.table[name])[:,0]
            result[mask] = np.interp(u[mask],x,flags) == 1.
        return result

    def shape(self, panel, u):
        panel,u = np.broadcast_arrays(np.asarray(panel),np.asarray(u,float))
        if panel.dtype.kind not in "iu" or np.any((panel<0)|(panel>=16)):
            raise ValueError("管屏索引无效")
        if (not np.isfinite(u).all()) or np.any((u<0)|(u>1)):
            raise ValueError("相对高度超出有效屏面")
        if self.panels==ALL and not self.table:
            return self.level*profile(self.cfg["profile"],u,self.cfg["beta"])/self.factors[panel]
        out = BOOK["severity"][self.bg["severity"]]*profile(self.bg["profile"],u,self.bg["beta"])
        out = np.asarray(out).copy()
        for name in self.panels:
            k=ALL.index(name)
            select=panel==k
            if self.table:
                x,y=np.asarray(self.table[name]).T
                y0=np.interp(u[select],x,y)
                out[select]=y0 if self.kind=="absolute" else y0*self.level/self.factors[k]
            else:
                out[select]=self.level*profile(self.cfg["profile"],u[select],self.cfg["beta"])/self.factors[k]
        return out

    def correction_array(self,temp,flow):
        """Return panel multipliers and validity. Trailing axes are 16 screens and two trains."""
        t = self.cfg["thermal"]
        theta = (np.asarray(temp,float)-t["t_min"])/(t["t_max"]-t["t_min"])
        r = np.asarray(flow,float)[...,BRANCH]/t["flow_ref"]
        if self.modifier=="off_fixed":
            shp=np.broadcast_shapes(theta.shape,r.shape)
            return np.ones(shp),np.ones(shp,bool)
        ok = np.isfinite(theta) & np.isfinite(r) & (theta>=0) & (theta<=1) & (r>=t["r_min"]) & (r<=t["r_max"])
        dt = 1-t["a"]*theta if self.modifier in ("temperature","combined") else np.ones(16)
        dm = 1-t["b"]*(1-r) if self.modifier in ("flow","combined") else np.ones(16)
        target=np.isin(NAMES,self.panels)
        # The unmodified background has no synthetic state domain of its own.
        ok=ok|(~target)
        multiplier=np.where(target,dt*dm,1.)
        return np.where(ok,multiplier,np.nan),ok

    def correction(self, temp=None, flow=None):
        if self.modifier=="off_fixed":
            return np.ones(16)
        if temp is None or flow is None:
            raise ValueError("热状态缺失，只能预览基础曲线")
        multiplier,ok=self.correction_array(np.broadcast_to(np.asarray(temp,float),(16,)),
                                            np.broadcast_to(np.asarray(flow,float),(2,)))
        if not ok.all():
            raise ValueError("热状态超出模拟有效域 "+",".join(NAMES[~ok]))
        return multiplier

    def query(self,panel,u,*,temp=None,flow=None,tube=None,lateral=None,direction=None,history=None):
        """Temperature is panel-mean °C. Flow is per branch. Unused fields await approved tables."""
        result = dict(source=self.cfg["source"], basis="incident",unit="kW/m2",version=VERSION,
                      area="receiver_surface",domain=self.info["domain"],dominant="research/"+self.modifier,
                      scope=self.panels,background=self.cfg["background"],scenario_id=self.id)
        try:
            if any(x is not None for x in (tube, lateral, direction, history)):
                raise ValueError("本版不支持管号、横向位置、盐流方向或历史状态维度")
            p = ALL.index(panel) if isinstance(panel,str) else np.asarray(panel)
            base = self.shape(p,u)
            if np.ndim(p)==0 and ALL[int(p)] not in self.panels:
                result.update(dominant="background/"+self.cfg["background"],source="synthetic")
                value=base
            elif temp is not None and flow is not None and np.ndim(p)==0:
                d, valid=self.correction_array(np.broadcast_to(np.asarray(temp,float),(16,)),
                                                np.broadcast_to(np.asarray(flow,float),(2,)))
                if not valid[p]:
                    raise ValueError("热状态超出模拟有效域 "+ALL[int(p)])
                value=base*d[p]
            else:
                value=base*self.correction(temp,flow)[p]
        except ValueError as error:
            return dict(**result,valid=False,reason=str(error),limit=None)
        blocked = self.forbidden(p,u)
        return dict(**result,valid=True,limit=value,work=value*self.work,check=value*self.check,
                    forbidden=blocked,zero_capacity=(value == 0) & ~blocked, approved=False)

    def grid(self, g, rec, temp=None, flow=None):
        return self.shape(g.panel,(g.cell_z-rec.bottom)/rec.height)*self.correction(temp,flow)[g.panel]

    def summary(self, p, temp=None, flow=None, n=101):
        points = np.linspace(0,1,n)
        if self.table and ALL[p] in self.table:
            points=np.unique(np.r_[points,np.array(self.table[ALL[p]])[:,0]])
        y = self.shape(p,points)
        local = ALL[p] in self.panels
        is_base = local and self.modifier!="off_fixed" and (temp is None or flow is None)
        scale=1. if is_base or not local else self.correction(temp,flow)[p]
        y *= scale
        if self.table and ALL[p] in self.table:
            avg = np.sum((y[:-1]+y[1:])*.5*np.diff(points))
        elif ALL[p] in self.panels:
            avg = self.level*scale
        else:
            avg = BOOK["severity"][self.bg["severity"]]
        return dict(panel=ALL[p],mean=float(avg),minimum=float(y.min()),maximum=float(y.max()),
                    base_only=is_base,u=points.tolist(),L=y.tolist(),work=(y*self.work).tolist(),
                    check=(y*self.check).tolist())


def metrics(q, limits, scenario, *, forbidden=None):
    q,limits=np.asarray(q,dtype=float),np.asarray(limits,dtype=float)
    if q.shape!=limits.shape or not q.size or not np.isfinite(q).all() or not np.isfinite(limits).all():
        raise ValueError("通量和限值形状、覆盖或数值错误")
    if np.any(q<0) or np.any(limits<0):
        raise ValueError("负通量或限值")
    ratio = np.divide(q,limits,where=limits>0,out=np.full(q.shape,np.nan))
    work = scenario.work*limits
    check = scenario.check*limits
    blocked = np.zeros(q.shape,bool) if forbidden is None else np.broadcast_to(forbidden, q.shape)
    if np.any(blocked & (limits != 0)):
        raise ValueError("禁照标识与容量冲突")
    return dict(q=q,L=limits,work=work,check=check,afd_ratio=ratio,
                raw_left=limits-q, afd_touch=q==limits, check_touch=q==check, work_touch=q==work,
                zero_capacity=(limits==0)&~blocked, no_light=blocked,
                work_ratio=ratio/scenario.work,check_ratio=ratio/scenario.check,
                work_left=work-q,left=check-q,forbidden=blocked&(q>0),
                work_over=q>work,check_over=q>check,afd_over=q>limits)


def audit(q, limits, scenario, grid=None, sec=0.):
    flags = None
    if grid is not None and scenario.table:
        if hasattr(grid, "u"):
            height = grid.u
        else:
            step = grid.z[1] - grid.z[0]
            height = (grid.cell_z - grid.z[0]+.5*step)/(step*len(grid.z))
        flags = scenario.forbidden(grid.panel,height) & (np.asarray(limits) == 0.)
    data = metrics(q,limits,scenario,forbidden=flags)
    result = dict(work_pass=not data["work_over"].any(),check_pass=not data["check_over"].any(),
                  afd_pass=not data["afd_over"].any(),forbidden=int(data["forbidden"].sum()),
                  check_violations=int(data["check_over"].sum()), sec=float(sec),
                  zero_incident=int((data["zero_capacity"] & (data["q"]>0)).sum()))
    for label in ("q","afd_ratio","work_ratio","check_ratio","work_left","left","raw_left"):
        arr=data[label].ravel()
        if np.isnan(arr).all():
            result[label]=None
            continue
        i=int(np.nanargmin(arr) if label.endswith("left") else np.nanargmax(arr))
        result[label]=float(arr[i])
        where=location(grid,i) if grid is not None else dict(cell=i)
        result.update({label+"_"+k:v for k,v in where.items()})
    return result


def line_example():
    scene=resolve("S3-P1")
    l=scene.shape([0,0],[0,1])
    m=metrics([860.,1000.],l,scene)
    return [dict(u=u,**{k:arr[u].item() for k,arr in m.items()},scenario=scene.code,notice=NOTE)
            for u in (0,1)]
