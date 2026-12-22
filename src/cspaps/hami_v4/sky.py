"""Forecast/publication and physical cloud clocks. Ground DNI is piecewise linear at each mirror."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Sky:
    cfg: dict
    knots: np.ndarray
    trans: np.ndarray
    release: float
    end: float
    cells: list

    def phase(self, t, early=None):
        """Map physical times into forecast time. Early edge shortens a plateau, never the clear interval."""
        if early is None:
            early = self.cfg["early"]
        t = np.asarray(t, dtype=float)
        if self.cfg["weather"] in ("clear", "custom"):
            return t
        start = self.release - min(early, self.release * 0.4)
        width = min(6.0, self.release * 0.2)
        return t + (self.release - start) * np.clip((t - (start - width)) / width, 0.0, 1.0)

    def forecast_phase(self, t, issue):
        # Before the physical edge is observed, only the published cloud and the
        # explicitly selected hypothetical advance are known. A newly observed
        # change initializes a fresh forecast from that observation.
        predicted = self.phase(t, self.cfg["lookahead"])
        actual = self.phase(issue)
        if actual > issue + 1.0e-9:
            return np.asarray(t) + actual - issue
        return np.maximum(issue, predicted) if self.cfg["lookahead"] else predicted

    def interval(self, phase):
        a = np.clip(np.searchsorted(self.knots, phase, side="right") - 1, 0, len(self.knots) - 2)
        return a, np.clip((phase - self.knots[a]) / (self.knots[a + 1] - self.knots[a]), 0, 1)

    def at(self, phase):
        a, f = self.interval(phase)
        return self.trans[a] + f * (self.trans[a + 1] - self.trans[a])


def make_sky(s, cfg):
    weather = cfg["weather"]
    p = cfg["cloud"]
    # Each centre is the cloud footprint in the project's ENU plane. Heights
    # used by the viewer are purely illustrative. The knots define the weather.
    origin = np.array([p["x"], p["y"]])
    theta = np.radians(p["heading"])
    velocity = p["speed"] * np.array([np.sin(theta), np.cos(theta)])
    radius, depth = p["radius"], p["depth"]
    if weather == "clear":
        knots = [0.0, cfg["tail"]]
        release = end = 0
    elif weather == "short":
        knots = [0, 12, 16, 20, 24, 28, 32, 36, 39, 42, 45, 48, 54]
        release, end = 36, 48
    elif weather == "custom":
        knots = np.arange(0, cfg["tail"] + 1, 8, dtype=float).tolist()
        if knots[-1] < cfg["tail"]:
            knots.append(cfg["tail"])
        release, end = cfg["tail"] - 60, cfg["tail"] - 24
    elif weather == "broken":
        knots = list(range(0, 193, 6))
        release, end = 54, 192
    elif weather == "local":
        knots = list(range(0, 151, 6))
        release, end = 96, 150
    else:
        knots = [0, 12, 18, 24, 30, 36, 42, 48, 54, 60, 66, 72, 78, 84, 90, 96, 100, 104, 108, 112]
        release, end = 104, 112

    def shapes(t):
        center = origin + velocity * (t - 62)
        if weather == "clear":
            return []
        if weather == "short":
            center = origin + velocity * (t - 30) * 2.0
            strength = np.interp(t, [12, 24, 36, 48], [0, 1, 1, 0])
        elif weather == "wide":
            center = np.array([35.0, 375.0]) + velocity * (t - 62) * 0.6
            strength = np.interp(t, [12, 40, 104, 112], [0, 1, 1, 0])
            return [[*center, max(radius, 1390.0), depth * strength]]
        elif weather == "broken":
            return [
                [
                    *(origin + velocity * (t - u) * 1.5 + [0, dy]),
                    radius * r,
                    depth * np.interp(t, [u - 24, u - 6, u + 6, u + 24], [0, 1, 1, 0]),
                ]
                for u, dy, r in [(36, 50, 0.92), (96, -210, 1.15), (162, 110, 0.84)]
            ]
        elif weather == "local":
            strength = np.interp(t, [12, 42, 96, 150], [0, 1, 1, 0])
        elif weather == "custom":
            center = origin + velocity * t
            strength = np.interp(t, [0, 12, release, end], [0, 1, 1, 0])
        else:
            strength = np.interp(t, [12, 40, 104, 112], [0, 1, 1, 0])
        return [[*center, radius, depth * strength]]

    cells = [shapes(t) for t in knots]
    trans = transmission(s.model.field.xyz[:, :2], cells)
    return Sky(cfg, np.array(knots, float), trans, release, end, cells)


def transmission(xy, cells):
    res = np.ones((len(cells), len(xy)))
    for i, group in enumerate(cells):
        for x, y, r, d in group:
            u = np.clip((1 - np.linalg.norm(xy - [x, y], axis=1) / r) / 0.32, 0, 1)
            res[i] *= 1 - d * u * u * (3 - 2 * u)
    return res
