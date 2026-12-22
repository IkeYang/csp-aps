"""One action held in common across alternative salt inventories.

Rolling decisions are optional all-inventory checks. Regardless of that option, the
executed commands are independently replayed without re-optimizing the mirror list.
"""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from ..hami_v3.common import MASS
from .physics import simulate


def inventories(bank):
    ref = float(bank.cfg["inventory"])
    return [
        bank,
        *(
            SimpleNamespace(**{**vars(bank), "cfg": dict(bank.cfg, inventory=float(m))})
            for m in MASS
            if m != ref
        ),
    ]


class Window:
    """The same published weather is shared by every thermal hypothesis."""

    def __init__(self, models, observations, now, initial, pending, forecast, end):
        self.models, self.now, self.end, self.env = models, now, end, forecast
        past = [simulate(b, observations, 0, now, 0, initial, pending, details=False) for b in models]
        self.temp = [s.temp[-1].copy() for s in past]
        self.current = int(past[0].state[-1])
        self.valid = all(s.valid[-1] for s in past)
        self.witness = None

    def predict(self, events, *, details=False, start_action=None):
        state = self.current if start_action is None else start_action
        sims = [
            simulate(b, self.env, self.now, self.end, state, temp, events, details=details)
            for b, temp in zip(self.models, self.temp)
        ]
        if len(sims) == 1:
            return sims[0]
        # Forecast traces compare the same inventory before and after the
        # proposal. Extreme values in the score table are all-case bounds.
        first = min(
            range(len(sims)),
            key=lambda j: (
                sims[j].summary["first"] if sims[j].summary["first"] is not None else np.inf,
                sims[j].summary["min_left"],
            ),
        )
        if self.witness is None:
            self.witness = first
        score = dict(sims[first].summary)
        score.update(
            valid=all(s.summary["valid"] for s in sims),
            passed=all(s.summary["passed"] for s in sims),
            peak_a=max(s.summary["peak_a"] for s in sims),
            peak_b=max(s.summary["peak_b"] for s in sims),
            min_left=min(s.summary["min_left"] for s in sims),
            witness_kg=self.models[self.witness].cfg["inventory"],
            checked_kg=[b.cfg["inventory"] for b in self.models],
        )
        return replace(sims[self.witness], summary=score)


def tail_check(bank, sim, pending):
    end = bank.cfg["tail"]
    movement = np.max(np.abs(sim.temp[-1, :, -1] - sim.temp[np.searchsorted(sim.t, end - 30), :, -1]))
    truncated = (
        pending
        or np.any(sim.temp[-1, :, -1] > 565)
        or movement > 0.1
        or np.any(np.abs(sim.flow[-1] - bank.plan.flows) > 0.1)
        or sim.state[-1] != 0
        or not np.allclose(bank.sky.at(sim.phase[-1]), 1.0)
    )
    return bool(truncated), float(movement)


def replay(bank, obs, initial, events, pending, nominal):
    rows = []
    for j, b in enumerate(inventories(bank)):
        sim = nominal if j == 0 else simulate(b, obs, 0, b.cfg["tail"], 0, initial, events)
        if abs(sim.summary["energy"] - nominal.summary["energy"]) > 1e-8:
            raise ArithmeticError("固定镜单复核时吸收热量不一致")
        truncated, movement = tail_check(b, sim, pending)
        row = {
            k: sim.summary[k]
            for k in (
                "peak_a",
                "peak_b",
                "min_left",
                "first",
                "first_constraint",
                "optical_s",
                "temperature_s",
                "valid",
                "energy",
            )
        }
        row.update(
            kg=b.cfg["inventory"],
            nominal=j == 0,
            passed=sim.summary["passed"] and not truncated,
            tail_change_c=movement,
            truncated=truncated,
        )
        rows.append(row)
    return sorted(rows, key=lambda a: a["kg"])
