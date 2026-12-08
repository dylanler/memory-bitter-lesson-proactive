"""Oscillating Memory Value Index with Hysteresis.

Implements:
    V_i(t) = w_i * exp(-lambda * dt) + a_i * cos(omega_i * dt + phi_i)
with two-threshold hysteresis (theta_high, theta_low) to revive dormant
commitments in their target check-in windows while suppressing premature
and duplicate nagging.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from .benchmark import Event, StreamBenchmark


@dataclass
class OscillatingParams:
    decay_lambda: float = 0.0015
    amplitude_a: float = 0.90
    theta_high: float = 1.56
    theta_low: float = 1.15
    use_hysteresis: bool = True
    sql_verify_resolved: bool = True


@dataclass
class OscillatingItem:
    commitment_id: str
    entity: str
    created_hour: float
    due_hour: float
    weight_w: float
    omega: float
    phi: float
    text: str
    state: str = "DORMANT"  # DORMANT | FIRED_SUPPRESSED | RESOLVED
    fire_count: int = 0

    def value_at(self, t_hour: float, params: OscillatingParams) -> float:
        dt = t_hour - self.created_hour
        if dt < 0:
            return 0.0
        base = self.weight_w * math.exp(-params.decay_lambda * dt)
        osc = params.amplitude_a * math.cos(self.omega * dt + self.phi)
        return base + osc


class OscillatingMemoryIndex:
    """Maintains oscillating memory value curves for all commitments in a stream."""

    def __init__(self, stream: StreamBenchmark, params: Optional[OscillatingParams] = None):
        self.stream = stream
        self.params = params or OscillatingParams()
        self.items: Dict[str, OscillatingItem] = {}
        self.resolved_ids: set[str] = set()
        self._build()

    def _build(self) -> None:
        for e in self.stream.events:
            if e.event_type == "commitment_created" and e.due_hour is not None:
                delta_due = max(e.due_hour - e.ts_hour, 1.0)
                # phi = pi -> cos(pi) = -1 at creation (suppressed),
                # omega = pi / delta_due -> cos(2*pi) = +1 right at due_hour!
                omega = math.pi / delta_due
                phi = math.pi
                self.items[e.key] = OscillatingItem(
                    commitment_id=e.key,
                    entity=e.entity,
                    created_hour=e.ts_hour,
                    due_hour=e.due_hour,
                    weight_w=e.importance,
                    omega=omega,
                    phi=phi,
                    text=e.text,
                )
            elif e.event_type == "commitment_resolved":
                self.resolved_ids.add(e.key)

    def step_and_surface(self, t_hour: float) -> List[Tuple[OscillatingItem, float]]:
        """Evaluate V_i(t) for all items at t_hour, apply hysteresis, return surfaced items."""
        surfaced: List[Tuple[OscillatingItem, float]] = []
        p = self.params
        for item in self.items.values():
            v = item.value_at(t_hour, p)
            if p.use_hysteresis:
                if item.state == "FIRED_SUPPRESSED":
                    if v <= p.theta_low:
                        item.state = "DORMANT"
                    continue
                if v >= p.theta_high:
                    item.state = "FIRED_SUPPRESSED"
                    item.fire_count += 1
                    surfaced.append((item, v))
            else:
                if v >= p.theta_high:
                    item.fire_count += 1
                    surfaced.append((item, v))
        surfaced.sort(key=lambda pair: pair[1], reverse=True)
        return surfaced

    def is_resolved_in_log(self, commitment_id: str) -> bool:
        return commitment_id in self.resolved_ids

    def sample_trajectory(self, t_start: float, t_end: float, step: float = 2.0) -> Dict[str, List[Dict[str, float]]]:
        """Return V_i(t) trajectories for visualization / blog interactive explorer."""
        out: Dict[str, List[Dict[str, float]]] = {}
        t = t_start
        ts: List[float] = []
        while t <= t_end + 1e-9:
            ts.append(round(t, 2))
            t += step
        for cid, item in self.items.items():
            out[cid] = [
                {"t": tv, "v": round(item.value_at(tv, self.params), 4)}
                for tv in ts
            ]
        return out
