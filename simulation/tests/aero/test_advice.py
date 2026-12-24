"""What people are told before they fly with a correction."""

from dataclasses import replace

import numpy as np
import pytest
from test_model_shapes import arcas_robin, basic_finner, fin_set, rocket

from ember_sim.aero import AeroPoint
from ember_sim.aero.advice import KINDS, RECORD, SOLVERS, advice, kind

D = 0.1


def with_a_boattail(ahead: float):
    """Fins whose trailing edge stands ``ahead`` diameters ahead of a boat-tail one diameter long."""
    return rocket(3 * D, D, 8 * D, [fin_set(4, D, 0.5 * D, D, 0.5 * D, 0.5 * D, ahead=(1.0 + ahead) * D)], boattail=(D, 0.7 * D))


@pytest.mark.parametrize("g, expected", [
    (basic_finner(), "tube"), (arcas_robin(), "boattail"), (arcas_robin(fins=False), "bare"),
    (with_a_boattail(0.5), "boattail"), (with_a_boattail(1.5), "tube"),
])
def test_kind_of_a_rocket(g, expected):
    assert kind(g) == expected


def point(source: str, mach: float) -> AeroPoint:
    return AeroPoint(mach, np.radians(2.0), np.nan, 0.5, 2.0, source=source)


def test_advice_depends_on_solver_speed_and_kind():
    """Whoever flies fins on a boat-tail with a correction by the panel method is warned."""
    fine, bad = advice(basic_finner(), [point("panel", 0.3), point("panel", 0.8)]), advice(arcas_robin(), [point("panel", 0.3)])
    assert not fine["worse"] and "change little" in fine["text"] and fine["text"].count("wind tunnel") == 1
    assert bad["worse"] and "better without" in bad["text"] and "was 14% off" in bad["text"] and "and 24% and" in bad["text"]
    slow, fast = (advice(basic_finner(), [point("euler", m)]) for m in (0.5, 2.0))
    assert slow["worse"] and not fast["worse"] and "likely to help" in fast["text"]
    both = advice(basic_finner(), [point("euler", 0.5), point("euler", 2.0)])
    assert both["worse"] and both["text"] == f"{slow['text']} {fast['text']}"


def test_nothing_is_said_about_what_nobody_has_compared():
    assert advice(basic_finner(), [point("su2-rans", 0.5)]) is None and advice(basic_finner(), []) is None
    assert {key[0] for key in RECORD} == set(SOLVERS.values()) and {key[2] for key in RECORD} == set(KINDS)
