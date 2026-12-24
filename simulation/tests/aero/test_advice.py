"""What people are told before they fly with a correction."""

from dataclasses import replace

import numpy as np
import pytest
from cfd.cfd_shapes import basic_finner as real_finner
from test_model_shapes import arcas_robin, basic_finner, fin_set, rocket

from ember_sim.aero import AeroDatabase, AeroPoint, build_aero, static_coefficients
from ember_sim.aero.advice import KINDS, RECORD, SOLVERS, advice, kind
from ember_sim.aero.cfd import CfdCase, run_cfd
from ember_sim.aero.panel import panel_solve
from ember_sim.geometry.model import TriMesh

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


def off(model, g, mach: float, reynolds: float, slope: float, centre: float) -> np.ndarray:
    """Error in normal force and in its centre, diameters, both fitted from 0 to 4 degrees like the readings of a tunnel."""
    alpha = np.radians(np.linspace(0.0, 4.0, 5))
    c = static_coefficients(model, mach, alpha, reynolds=reynolds)
    force, moment = c["cn"] @ alpha, c["cm"] @ alpha
    return np.abs([force / (alpha @ alpha) / slope - 1.0, g.length / g.ref_diameter - moment / force - centre])


@pytest.mark.parametrize("g, solver, mach, reynolds, slope, centre", [
    (basic_finner(), "panel", 0.5, 7e5, 15.0, 8.14), (arcas_robin(), "panel", 0.6, 5.6e5, 11.05, 14.03),
    pytest.param(basic_finner(), "euler", 1.832, 7e5, 11.78, 7.87, marks=pytest.mark.slow),
], ids=["finner", "arcas", "finner-fast"])
def test_a_rocket_that_was_measured_bears_the_advice_out(g, solver, mach, reynolds, slope, centre):
    """Readings as in ``test_model_validation.py``."""
    alpha = np.radians(2.0)
    if solver == "panel":
        found = panel_solve(g, mach, alpha, resolution=1500)
    else:
        skin = real_finner()                    # with fins that are wedges, not plates
        found = run_cfd(replace(g, mesh=TriMesh(g.ref_diameter * skin.vertices, skin.faces)), CfdCase(mach, alpha, cells_per_diameter=12, reynolds=reynolds))
    d = AeroDatabase.for_geometry(g)
    d.points = [found.point()]
    alone, corrected = (off(m, g, mach, reynolds, slope, centre) for m in (build_aero(g), build_aero(g, database=d)))
    record, given = RECORD[SOLVERS[solver], mach > 1.0, kind(g)], advice(g, d.points)
    if given["worse"]:
        assert corrected[0] > alone[0] + 0.03 and corrected[1] > alone[1]
    elif record.corrected[0] < record.alone[0] - 0.03:
        assert corrected[0] < alone[0] and corrected[1] < alone[1]
    else:
        assert corrected[0] == pytest.approx(alone[0], abs=0.06)
