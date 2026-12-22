"""Hami template-day model, independent weather clocks and shared optical frames.

The V4 salt paths and footprint kernels remain unchanged. Ground DNI is per
mirror. The monitored display grid and the independent forecast audit grids
are explicit. The template day is replayed as a new *virtual* day each midnight.
"""

from __future__ import annotations

import io
import json
import math
from dataclasses import dataclass, replace
from functools import cached_property, lru_cache
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from .. import sun
from ..hami import Beams, PANEL_NAMES, PATH_INDEX, SERIES_PATHS, salt_temperatures
from ..hami_v3.common import heat, incident, key, means, sha
from ..hami_v4.archive import landscape, safe_id
from ..hami_v4.day_export import SCHEMA as DAY_SCHEMA
from ..hami_v4.exchange import encoded
from ..hami_v4.plans import beams, static_snapshot
from ..hami_v4.sky import make_sky
from ..hami_v4.spec import OUT as V4_OUT, clean, digest, normalize
from .afd import panel_states
from .ground import distribution
from .terrain import terrain_view

DAY_ID = "DAY-20261219-010636-684dee"
DAY_SECONDS = 86400
MODEL_NAME = "V4 光学与双盐路 / V5 连续时钟"
BASE_START = 10 * 3600 + 45 * 60
POWER_BASIS = "受热面吸收光功率，非发电功率"
WEATHER_LABELS = dict(clear="晴空", short="短时云遮", wide="大范围云遮", local="局部云遮",
                      break_="突发云散", broken="连续碎云", custom="自定义云影")


def delayed_target(history, start, delay):
    """Available command at the left endpoint of a thermal integration step."""
    when = start - delay
    newer = None
    for at, target in reversed(history):
        if at <= when:
            lower = np.asarray(target, dtype=float)
            if newer is None or at == when:
                return lower
            upper_t, upper = newer
            return lower + (np.asarray(upper) - lower) * ((when-at)/(upper_t-at))
        newer = at, target
    return np.asarray(history[0][1], dtype=float)


def attach_day(identifier=DAY_ID, root=V4_OUT):
    """Load the sealed applied plan, including every advanced switch."""
    folder = Path(root) / "days" / safe_id(identifier)
    target = folder / "schedule.zip"
    seal = json.loads((folder / "schedule.sha.json").read_text(encoding="utf-8"))
    if sha(target) != seal["sha256"]:
        raise ValueError("日计划压缩包摘要不匹配")
    with ZipFile(target) as pack:
        manifest = json.loads(pack.read("manifest.json"))
        info = json.loads(pack.read("result.json"))
        payload = pack.read("schedule.npz")
    import hashlib
    if (manifest["schema"] != DAY_SCHEMA or manifest["day_id"] != identifier
        or info["day_id"] != identifier or not info["accepted"]
        or digest(info["rows"]) != info["digest"]
        or manifest["source"] != seal["source"]
        or digest(dict(result=info, format=DAY_SCHEMA)) != seal["source"]
        or hashlib.sha256(payload).hexdigest() != manifest["npz_sha256"]):
        raise ValueError("V4 日计划的编号或已复核状态不匹配")
    cfg, sc = normalize(info["cfg"])
    s = static_snapshot(cfg)
    if sc.id != info["scenario_id"] or sc.id != manifest["scenario_id"]:
        raise ValueError("日计划 AFD 与热工配置不一致")
    with np.load(io.BytesIO(payload), allow_pickle=False) as z:
        arr = {k: z[k] for k in ("day_id", "scenario_id", "time", "plan_id", "kks", "sector",
                                  "mirror_id", "xyz", "available", "on", "pose", "dni")}
    rows, n = info["rows"], s.n
    if (
        len(rows) != manifest["steps"] or n != manifest["mirrors"]
        or str(arr["day_id"]) != identifier or str(arr["scenario_id"]) != sc.id
        or not all(np.array_equal(arr[k], a) for k, a in (
            ("kks", s.kks), ("sector", np.asarray(PANEL_NAMES)[s.sector]),
            ("mirror_id", s.model.field.ids), ("xyz", s.model.field.xyz), ("available", s.available),
            ("time", [r["time"] for r in rows]), ("plan_id", [r["plan_id"] for r in rows]),
            ("dni", [r["dni"] for r in rows]),
        ))
        or arr["on"].shape != (len(rows), n) or arr["on"].dtype != np.bool_
        or arr["pose"].shape != (len(rows), n, 2) or not np.isfinite(arr["pose"]).all()
        or np.any(arr["on"] & ~s.available)
        or not all(key(p, o) == r["plan_id"] and int(o.sum()) == r["online"]
                   for p, o, r in zip(arr["pose"], arr["on"], rows))
    ):
        raise ValueError("基准镜号、投入掩码或瞄准点与日计划不一致")
    return s, cfg, sc, info, arr


@dataclass(frozen=True)
class Control:
    id: str
    pose: np.ndarray
    on: np.ndarray
    slot: int | None

    @classmethod
    def new(cls, pose, on, slot=None):
        return cls(key(pose, on), pose, on, slot)


@dataclass(frozen=True)
class Weather:
    sky: object
    since: float
    pump: str
    settings: dict
    version: int

    def phase_at(self, sec, issue=None):
        p = float(sec) - self.since
        if p < 0 or p > self.sky.knots[-1] or self.settings["weather"] == "clear":
            return None
        return float(self.sky.phase(p) if issue is None else self.sky.forecast_phase(p, issue - self.since))

    def sample(self, sec, issue=None):
        n = self.sky.trans.shape[1]
        phase = self.phase_at(sec, issue)
        if phase is None:
            return np.ones(n), [[], []], 0.0
        a, f = self.sky.interval(phase)
        cells = []
        for z in (a, a + 1):
            cells.append([list(map(float, row)) for row in self.sky.cells[z]])
        return self.sky.at(phase), cells, float(f)


@dataclass
class Optics:
    seconds: float
    vector: np.ndarray
    dni: float
    transmission: np.ndarray
    clouds: list
    fraction: float
    photons: object
    q: tuple
    heat_mw: np.ndarray
    clear_mw: np.ndarray
    ctrl: Control


class DayModel:
    def __init__(self, day=DAY_ID, start=BASE_START, *, root=V4_OUT):
        self.s, self.cfg, self.sc, self.info, pack = attach_day(day, root)
        self.root, self.day = Path(root), day
        self.midnight = pd.Timestamp(self.info["rows"][0]["time"]).normalize()
        self.start = int(start)
        self.switches = np.array([(pd.Timestamp(v) - self.midnight).total_seconds() for v in pack["time"]])
        self.controls = tuple(Control(r["plan_id"], p, o, i) for i, (r, p, o) in
                              enumerate(zip(self.info["rows"], pack["pose"], pack["on"])))
        self.standby = Control.new(self.controls[0].pose, np.zeros(self.s.n, dtype=bool))
        self.rec = self.s.model.rec
        self.shapes = tuple(self.sc.shape(g.panel, (g.cell_z - self.rec.bottom) / self.rec.height)
                            for g in self.s.grids)
        self.flow = np.array(self.cfg["flow"])
        self.inventory = float(self.cfg["inventory"])
        elevation, _ = self.sun_at(np.array([(pd.Timestamp(self.cfg["time"]) - self.midnight).total_seconds()]))
        self.dni_scale = self.cfg["dni"] / float(sun.dni_meinel(elevation[0], self.s.model.case.site.elevation_m))

    def civil(self, sec):
        return (self.midnight + pd.Timedelta(float(sec) % DAY_SECONDS, unit="s")).isoformat(timespec="milliseconds")

    def day_index(self, sec):
        return math.floor(sec / DAY_SECONDS) + 1

    def sun_at(self, sec):
        local = np.asarray(sec, dtype=float) % DAY_SECONDS
        times = pd.DatetimeIndex(self.midnight + pd.to_timedelta(local, unit="s"))
        return sun.solar_position(times, self.s.model.case.site)

    @cached_property
    def _cached_solar(self):
        return lru_cache(maxsize=1024)(self._solar)

    def solar(self, sec):
        return self._cached_solar(float(sec) % DAY_SECONDS)

    def _solar(self, sec):
        el, az = self.sun_at(np.array([sec]))
        vector = sun.sun_vector(el[0], az[0])
        dni = float(sun.dni_meinel(el[0], self.s.model.case.site.elevation_m) * self.dni_scale) if el[0] > 0 else 0.0
        return vector, dni

    def window(self, seconds):
        # Comparisons against numpy scalar boundaries produce numpy.bool_,
        # which leaks through standby frames into JSON responses.
        return bool(self.switches[0] <= seconds % DAY_SECONDS <= self.switches[-1])

    def target(self, seconds):
        local = seconds % DAY_SECONDS
        i = int(np.searchsorted(self.switches, local, side="right")) - 1
        if not self.window(seconds):
            return self.standby
        return self.controls[min(i, len(self.controls) - 1)]

    def next_control(self, seconds):
        local = seconds % DAY_SECONDS
        day = math.floor(seconds / DAY_SECONDS) * DAY_SECONDS
        i = int(np.searchsorted(self.switches, local, side="right"))
        if local <= self.switches[-1] and i == len(self.controls):
            return day + self.switches[-1] + 1, self.standby
        if i == len(self.controls):
            return day + DAY_SECONDS + self.switches[0], self.controls[0]
        return day + self.switches[i], self.controls[i]

    def weather(self, settings=None, since=0.0, version=0):
        spec = dict(settings or {})
        cfg, _ = normalize({**self.cfg, "weather": "clear", "pump": "normal", "early": 0.0, **spec})
        return Weather(make_sky(self.s, cfg), since, cfg["pump"], {
            k: cfg[k] for k in ("weather", "pump", "cloud", "early", "up", "down", "pump_delay")
        }, version)

    def optical(self, seconds, control, weather, levels=(0,), *, issue=None, solar=None, clear_heat=True, projector=None, exact=False):
        vector, dni = self.solar(seconds) if solar is None else solar
        tr, clouds, u = weather.sample(seconds, issue)
        if levels[0] != 0:
            raise ValueError("每步须计算运行网格以推进盐路")
        b = beams(self.s, control.pose, vector=vector, dni=dni)
        shaded = bool(np.any((tr < 1.0 - 1e-12) & control.on))
        tinted = Beams(b.aim, b.t, b.sigma, b.power * tr) if shaded else b
        def response(photons, grid_levels):
            if projector is not None and not exact:
                return projector.project(photons, control.on, grid_levels)
            if np.any(control.on):
                return tuple(incident(photons, self.s.grids[i], control.on) for i in grid_levels)
            return tuple(np.zeros(len(self.s.grids[i].panel)) for i in grid_levels)
        qs = response(tinted, levels)
        watts = heat(qs[0], self.s.grids[0])
        clear = heat(response(b, (0,))[0], self.s.grids[0]) if clear_heat and shaded else watts
        return Optics(seconds, vector, dni, tr, clouds, u, b, qs, watts, clear, control)

    def variant(self, reference, control, levels, *, projector=None):
        """Use exact linearity under a fixed sun/cloud, changing only moved mirrors."""
        old = reference.ctrl
        if old.id == control.id:
            return reference
        moving = np.any(control.pose != old.pose, axis=1)
        old_delta = old.on & (~control.on | moving)
        new_delta = control.on & (~old.on | moving)
        change = old_delta | new_delta
        if not np.any(change):
            return replace(reference, ctrl=control)
        base = reference.photons
        new = beams(self.s, control.pose, vector=reference.vector, dni=reference.dni)
        def response(b, mask, grid_levels, cloudy):
            ix = np.flatnonzero(mask)
            p = b.power[ix] * reference.transmission[ix] if cloudy else b.power[ix]
            part = Beams(b.aim[ix], b.t[ix], b.sigma[ix], p)
            if projector is not None:
                return projector.project(part, np.ones(len(ix), dtype=bool), grid_levels)
            return tuple(incident(part, self.s.grids[i]) if len(ix) else
                         np.zeros(len(self.s.grids[i].panel)) for i in grid_levels)
        outgoing = response(base, old_delta, levels, True)
        incoming = response(new, new_delta, levels, True)
        qs = tuple(np.maximum(0, q - d + a) for q, d, a in zip(reference.q, outgoing, incoming))
        watts = heat(qs[0], self.s.grids[0])
        if np.any((reference.transmission < 1 - 1e-12) & (old.on | control.on)):
            changed_clear = response(new, new_delta, (0,), False)[0] - response(base, old_delta, (0,), False)[0]
            clear = np.maximum(0., reference.clear_mw + heat(changed_clear, self.s.grids[0]))
        else:
            clear = watts
        return Optics(reference.seconds, reference.vector, reference.dni, reference.transmission, reference.clouds,
                      reference.fraction, new, qs, watts, clear, control)

    def factor(self, temp, flow):
        return self.sc.correction_array(means(temp), flow)

    def limit(self, temp, flow, level=0):
        factor, valid = self.factor(temp, flow)
        return self.shapes[level] * factor[self.s.grids[level].panel], valid

    def initial_thermal(self, optical):
        return salt_temperatures(optical.heat_mw, self.flow)

    def geometry(self):
        return self._geometry

    @cached_property
    def _geometry(self):
        # Layout/terrain/receiver geometry are identical in live and archived
        # views. Terrain beyond measured pivots and tower cladding are visual.
        far = terrain_view()
        layout_id = digest(dict(day=self.day, layout=self.s.signature, model=MODEL_NAME,
                                terrain=far["sha"] if far else None))
        return dict(id=layout_id, layoutId=layout_id, kks=self.s.kks.tolist(), ids=self.s.model.field.ids.tolist(),
                    sectorNames=list(PANEL_NAMES), panels=list(PANEL_NAMES),
                    paths={k: list(v) for k, v in SERIES_PATHS.items()},
                    xyz=encoded(self.s.model.field.xyz), sectors=encoded(self.s.sector, "u1"),
                    available=encoded(self.s.available, "u1"), terrain=landscape(self.s), farTerrain=far,
                    receiver=dict(radius=self.rec.radius, bottom=self.rec.bottom, height=self.rec.height),
                    grid=list(self.s.grids[0].shape), check=self.sc.check, model=MODEL_NAME,
                    simulationDate=self.midnight.date().isoformat(), mirrorCount=self.s.n)

    def plan_data(self):
        return clean({k: self.info[k] for k in (
            "day_id", "date", "scenario_id", "accepted", "rows", "margin", "reference_count",
            "unresolved", "repairs", "target_met", "notice"
        )})

    def setpoint(self, optics, weather):
        if weather.pump == "constant":
            return self.flow.copy()
        h = optics.heat_mw[PATH_INDEX].sum(axis=1)
        base = optics.clear_mw[PATH_INDEX].sum(axis=1)
        ratio = np.divide(h, base, out=np.ones(2), where=base > 0)
        return self.flow * np.clip(ratio, 0.25, 1.0)

    def view(self, optics, temp, flow, *, as_f32=True):
        afd, valid = self.limit(temp, flow)
        if not self.window(optics.seconds) or not valid.all():
            afd, valid = np.full_like(afd, np.nan), np.zeros_like(valid, dtype=bool)
        q = optics.q[0]
        margin = self.sc.check * afd - q
        low = int(np.nanargmin(margin)) if valid.all() else None
        g = self.s.grids[0]
        highlights = []
        for panel in range(16):
            local = q[g.panel == panel].reshape(g.shape[0], -1)
            lateral = np.abs(np.diff(local, axis=1))
            highlights.append(dict(panel=PANEL_NAMES[panel], absorbedMW=float(optics.heat_mw[panel]),
                                   peakFD=float(local.max()), spreadKw=float(lateral.max())))
        if not as_f32:
            return q, afd, valid, low, highlights
        return dict(
            grid=list(g.shape), fd=encoded(q, "<f4"), afd=encoded(afd, "<f4"),
            panelState=panel_states(dict(temp=temp, flow=flow, valid=valid.all()), SERIES_PATHS),
            on=encoded(optics.ctrl.on, "u1"), pose=encoded(optics.ctrl.pose, "<f4"),
            sigma=encoded(optics.photons.sigma, "<f4"), power=encoded(optics.photons.power, "<f4"),
            trans=encoded(optics.transmission, "<f4"), sun=optics.vector.tolist(), clouds=optics.clouds,
            ground=distribution(optics.dni, optics.transmission, optics.clouds, optics.fraction,
                                self.s.sector, optics.ctrl.on),
            phase=optics.fraction, low=low, hot=int(np.argmax(q)), limitValid=bool(valid.all()),
            panels=highlights,
        )
