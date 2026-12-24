"""SU2 configuration files."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

from .case import FreeStream, Su2Case, Su2Options
from .meridian import AXIS, FAR
from .space import SYMMETRY

_LIMITED = 0.7          # from this Mach number on gradients are limited, since there may be shocks
_SHOCKS = 0.9           # beyond this one there are strong ones


@dataclass(frozen=True)
class Wall:
    """A solid boundary in the file SU2 reads."""

    marker: str
    patches: tuple[str, ...]    # the boundaries of the mesh it consists of
    roughness: float = 0.0      # equivalent sand grain, m
    counted: bool = True        # False for a sting, which does not belong to the vehicle


@dataclass(frozen=True)
class Reference:
    """What forces and moments are divided by, and where moments are taken. SI, flow axes."""

    area: float
    length: float
    aft_end: float              # x of the point that moments refer to


def su2_config(case: Su2Case, walls: Sequence[Wall], markers: Iterable[str], ref: Reference, options: Su2Options, *,
               iterations: int, careful: bool = False, mesh: str = "mesh.su2", history: str = "history",
               start: str | None = None, cfl: float | None = None) -> str:
    """Text of the configuration file.

    ``markers`` are all boundaries of the mesh. ``careful`` trades speed for stability; it is for
    flows that diverge otherwise. ``start`` is the name of a solution file to begin from, instead of
    the undisturbed stream, and ``cfl`` the CFL number that had been reached there, if it is known.
    SU2 writes ``history``.csv, ``restart.dat`` and ``forces_breakdown.dat``.
    """
    air = FreeStream.of(case)
    entries = {
        **_physics(case, air, ref),
        **_boundaries(case, walls, set(markers), options),
        **_numerics(case, careful, start is not None, cfl or 0.0),
        **_files(case, iterations, mesh, history, start),
        "REF_AREA": ref.area, "REF_LENGTH": ref.length,
        "REF_ORIGIN_MOMENT_X": ref.aft_end, "REF_ORIGIN_MOMENT_Y": 0.0, "REF_ORIGIN_MOMENT_Z": 0.0,
    }
    return "".join(f"{k}= {_text(v)}\n" for k, v in entries.items())


def _text(value: Any) -> str:
    if isinstance(value, bool):
        return "YES" if value else "NO"
    if isinstance(value, float):
        return f"{value:.10g}"
    if isinstance(value, (list, tuple)):
        return f"( {', '.join(_text(v) for v in value)} )"
    return str(value)


def _physics(case: Su2Case, air: FreeStream, ref: Reference) -> dict[str, Any]:
    """Equations, free stream and turbulence model.

    Both solvers work in units of the free-stream density and speed and metres, so that a solution of
    one flow is a good start for another at a similar Reynolds number.
    """
    out: dict[str, Any] = {"MATH_PROBLEM": "DIRECT", "SYSTEM_MEASUREMENTS": "SI"}
    equations = "RANS" if case.viscous else "EULER"
    if case.incompressible:
        out |= {
            "SOLVER": f"INC_{equations}", "INC_DENSITY_MODEL": "CONSTANT", "INC_ENERGY_EQUATION": False, "INC_NONDIM": "INITIAL_VALUES",
            "INC_DENSITY_INIT": air.density, "INC_VELOCITY_INIT": (air.speed * math.cos(case.alpha), 0.0, air.speed * math.sin(case.alpha)),
            "VISCOSITY_MODEL": "CONSTANT_VISCOSITY", "MU_CONSTANT": air.viscosity,
        }
    else:
        out |= {
            "SOLVER": equations, "MACH_NUMBER": air.mach, "AOA": math.degrees(case.alpha), "SIDESLIP_ANGLE": 0.0,
            "FREESTREAM_TEMPERATURE": air.temperature, "REF_DIMENSIONALIZATION": "FREESTREAM_VEL_EQ_ONE",
        }
        if case.viscous:
            out |= {"INIT_OPTION": "REYNOLDS", "REYNOLDS_NUMBER": air.reynolds(ref.length), "REYNOLDS_LENGTH": ref.length}
    if case.solver == "axisymmetric":
        out["AXISYMMETRIC"] = True
    if case.turbulence == "sst":
        # Little turbulence in the stream, but enough for the boundary layer to turn turbulent at the nose.
        out |= {"KIND_TURB_MODEL": "SST", "SST_OPTIONS": "V2003m", "FREESTREAM_TURBULENCEINTENSITY": 0.002, "FREESTREAM_TURB2LAMVISCRATIO": 1.0}
    elif case.turbulence == "sa":
        out |= {"KIND_TURB_MODEL": "SA", "SA_OPTIONS": "NONE"}
    return out


def _boundaries(case: Su2Case, walls: Sequence[Wall], markers: set[str], options: Su2Options) -> dict[str, Any]:
    names = [w.marker for w in walls]
    out: dict[str, Any] = {
        "MARKER_FAR": (FAR,), "MARKER_MONITORING": [w.marker for w in walls if w.counted], "MARKER_PLOTTING": names,
    }
    mirrors = sorted(markers & {AXIS, SYMMETRY})
    if mirrors:
        out["MARKER_SYM"] = mirrors
    if not case.viscous:
        return out | {"MARKER_EULER": names}
    out["MARKER_HEATFLUX"] = [v for n in names for v in (n, 0.0)]     # adiabatic
    if options.rough and case.turbulence == "sst":
        rough = [v for w in walls if w.roughness > 0.0 for v in (w.marker, w.roughness)]
        # Of SU2's rough-wall conditions Knopp's is the one that follows sand-grain data on this kind of
        # grid: within 3 percent of the plate friction of aero.drag from 5 to 200 um at Re = 1.4e7.
        out |= {"WALL_ROUGHNESS": rough, "KIND_ROUGHSST_MODEL": "LIMITER_KNOPP"} if rough else {}
    return out


def caveats(case: Su2Case, walls: Sequence[Wall], options: Su2Options) -> list[str]:
    """What SU2 8.5 does not do right in this combination of settings."""
    out = []
    if case.solver == "3d" and case.viscous:
        out.append(
            "viscous solutions in three dimensions have about a sixth too much drag, most of it at the base; "
            "use the axisymmetric solver for drag and this one for the effect of incidence"
        )
    if case.turbulence == "sa":
        if options.rough and any(w.roughness > 0.0 for w in walls):
            out.append("walls were taken as smooth, because SU2 crashes on rough ones with the SA model; use 'sst' to include roughness")
        if case.solver == "axisymmetric" and not case.incompressible:
            out.append("SU2's SA model lacks a convection term in axisymmetric flow, which lowers base drag by about a fifth; use 'sst'")
    return out


def _numerics(case: Su2Case, careful: bool, restarted: bool, reached: float) -> dict[str, Any]:
    """Second-order fluxes and implicit pseudo-time steps that grow as long as the linear systems converge."""
    # First and smallest CFL number, its growth per iteration, and the largest. Shocks have to find
    # their place before the steps may become long.
    low, growth, high = (1.0, 1.03, 100.0) if careful else (5.0, 1.05, 500.0) if case.mach > _SHOCKS else (5.0, 1.1, 2000.0)
    out: dict[str, Any] = {
        "NUM_METHOD_GRAD": "GREEN_GAUSS", "TIME_DISCRE_FLOW": "EULER_IMPLICIT",
        "CFL_NUMBER": min(max(10.0 * low, reached), high) if restarted else low, "CFL_ADAPT": True, "CFL_ADAPT_PARAM": (0.5, growth, low, high, 0.1),
        "LINEAR_SOLVER": "FGMRES", "LINEAR_SOLVER_PREC": "ILU", "LINEAR_SOLVER_ERROR": 0.05, "LINEAR_SOLVER_ITER": 20,
    }
    if case.solver == "3d" and case.viscous:
        # Thin prisms on a curved skin defeat upwind schemes: an edge along the skin rises through many
        # layers, so extrapolating the steep profile along it gives nonsense. A central scheme does not.
        # Its dissipation must be small, though, because on the tetrahedra behind the base it does not vanish in
        # smooth flow: 0.01 instead of 0.003 raised the base drag of a coarse mesh from 22 to 57 percent too high.
        out |= {"CONV_NUM_METHOD_FLOW": "JST", "MUSCL_FLOW": False, "JST_SENSOR_COEFF": (0.5, 0.02 if careful else 0.003)}
        if case.incompressible:
            # More dissipation in the matrix alone, as SU2 has by default in the compressible solver. Without it
            # the linear systems are so hard to solve that time steps stay ten times shorter.
            out["CENTRAL_INC_JACOBIAN_FIX_FACTOR"] = 4.0
    else:
        limiter = "BARTH_JESPERSEN" if careful else "VENKATAKRISHNAN_WANG" if case.mach >= _LIMITED else "NONE"
        out |= {
            "CONV_NUM_METHOD_FLOW": "FDS" if case.incompressible else "ROE", "MUSCL_FLOW": True, "SLOPE_LIMITER_FLOW": limiter,
            "VENKAT_LIMITER_COEFF": 0.05, "ENTROPY_FIX_COEFF": 0.1 if careful else 0.0,
        }
        if case.solver == "3d" and not careful:
            # Purely upwind extrapolation on tetrahedra is dissipative enough for the flow to separate from the
            # lee side of a body at incidence. At 4 deg that adds two thirds to the normal force of an
            # ogive-cylinder. With half of it central the total is within 7 percent of attached flow.
            out["MUSCL_KAPPA_FLOW"] = 0.5
    if case.viscous:
        # SU2 leaves the r-direction of the convection out of the SA model in axisymmetric flow. The
        # bounded form of the scheme, which exists for the incompressible solver, does not need it.
        bounded = case.turbulence == "sa" and case.incompressible
        out |= {"CONV_NUM_METHOD_TURB": "BOUNDED_SCALAR" if bounded else "SCALAR_UPWIND", "MUSCL_TURB": False, "TIME_DISCRE_TURB": "EULER_IMPLICIT"}
    return out


def _files(case: Su2Case, iterations: int, mesh: str, history: str, start: str | None) -> dict[str, Any]:
    out: dict[str, Any] = {
        "ITER": iterations, "CONV_FIELD": ("FORCE_X",) if case.alpha == 0.0 else ("FORCE_X", "FORCE_Z"),
        "CONV_STARTITER": 100, "CONV_CAUCHY_ELEMS": 100, "CONV_CAUCHY_EPS": 1e-7,
        "MESH_FILENAME": mesh, "MESH_FORMAT": "SU2", "RESTART_SOL": start is not None,
        "CONV_FILENAME": history, "TABULAR_FORMAT": "CSV", "HISTORY_OUTPUT": ("ITER", "RMS_RES", "AERO_COEFF", "CFL_NUMBER"),
        "OUTPUT_FILES": ("RESTART",), "OUTPUT_WRT_FREQ": 250, "RESTART_FILENAME": "restart.dat", "WRT_RESTART_COMPACT": False,
        "VOLUME_OUTPUT": ("COORDINATES", "SOLUTION", "PRIMITIVE"), "WRT_FORCES_BREAKDOWN": True,
        "SCREEN_OUTPUT": ("INNER_ITER", "WALL_TIME", "RMS_RES", "FORCE_X"), "SCREEN_WRT_FREQ_INNER": 50,
    }
    if start is not None:
        out["SOLUTION_FILENAME"] = start
    return out
