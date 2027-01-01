"""Heuristic revision of the shaft-roll gait from measured evidence.

The low-level loop sends a joint target every physics step. The heuristic layer
does not run at that rate. It looks at a window of completed gait cycles and
changes the stroke only when the measured shaft rotation has stalled.

Let :math:`\\Delta\\Psi_c` be the signed shaft-roll increment of cycle
:math:`c`, in radians. Over the latest :math:`W` cycles the window progress is

.. math:: \\Delta\\Psi_W = \\sum_{c=n-W+1}^{n} \\Delta\\Psi_c.

The gait is stalled when :math:`|\\Delta\\Psi_W|` falls below a threshold
:math:`\\Psi_{\\mathrm{stall}}`. The first revision deepens the unload, because
the measured stall came from the driving pad staying loaded on the return. If
the unload is already at its cap, the stroke is enlarged instead. Once the
accumulated roll reaches the finishing band, both parameters are replaced by
the smaller finishing stroke that was measured to carry the pen past two turns
without ejecting it.

A trial is abandoned when the pen leaves the retention set. The layer does not
invent a new contact mode after a drop.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class HeuristicConfig:
    window_cycles: int = 20
    stall_rad: float = float(np.radians(25.0))
    unload_step: float = 0.06
    stroke_step: float = 0.03
    maximum_unload: float = 0.28
    maximum_stroke: float = 0.20
    finish_after_turns: float = 1.95
    finish_stroke: float = 0.06
    finish_unload: float = 0.16


@dataclass(frozen=True)
class HeuristicDecision:
    stroke: float
    unload: float
    adapted: bool
    finishing: bool
    reason: str


def decide(
    *,
    roll_turns: float,
    window: list[float],
    stroke: float,
    unload: float,
    config: HeuristicConfig | None = None,
) -> HeuristicDecision:
    """Choose the next stroke and unload from the recent roll evidence."""
    config = HeuristicConfig() if config is None else config
    if abs(roll_turns) >= config.finish_after_turns:
        return HeuristicDecision(
            stroke=config.finish_stroke,
            unload=config.finish_unload,
            adapted=False,
            finishing=True,
            reason="finishing band",
        )
    if len(window) < config.window_cycles or abs(sum(window)) >= config.stall_rad:
        return HeuristicDecision(stroke, unload, False, False, "hold")
    if unload < config.maximum_unload:
        return HeuristicDecision(
            stroke,
            min(config.maximum_unload, unload + config.unload_step),
            True,
            False,
            "stall: deepen unload",
        )
    if stroke < config.maximum_stroke:
        return HeuristicDecision(
            min(config.maximum_stroke, stroke + config.stroke_step),
            unload,
            True,
            False,
            "stall: enlarge stroke",
        )
    return HeuristicDecision(stroke, unload, False, False, "stall: parameters capped")
