"""Structural materials and surface finishes.

Densities and moduli are typical handbook values. Real tube and laminate stock varies by
roughly 10 percent; weigh the part and set ``mass_override`` when it matters.
"""

from __future__ import annotations

from typing import Literal, Union

from .base import F, Spec


class MaterialSpec(Spec):
    name: str
    density: float = F(..., "Bulk density", unit="kg/m^3", gt=0)
    youngs_modulus: float = F(3e9, "Young's modulus along the airframe axis", unit="Pa", gt=0)


def _m(name: str, density: float, e: float) -> MaterialSpec:
    return MaterialSpec(name=name, density=density, youngs_modulus=e)


MATERIALS: dict[str, MaterialSpec] = {
    m.name: m
    for m in (
        _m("cardboard", 680, 3.0e9),
        _m("kraft_phenolic", 950, 6.0e9),
        _m("blue_tube", 1300, 5.0e9),
        _m("quantum_tube", 1050, 2.6e9),
        _m("fiberglass", 1850, 18.0e9),
        _m("carbon_fiber", 1550, 60.0e9),
        _m("plywood_birch", 630, 9.0e9),
        _m("plywood_aircraft", 725, 10.0e9),
        _m("basswood", 500, 10.0e9),
        _m("balsa", 170, 3.7e9),
        _m("pla", 1240, 3.3e9),
        _m("petg", 1270, 2.1e9),
        _m("abs", 1050, 2.2e9),
        _m("asa", 1070, 2.0e9),
        _m("nylon", 1140, 2.7e9),
        _m("polystyrene", 1050, 3.2e9),
        _m("polycarbonate", 1200, 2.4e9),
        _m("acrylic", 1190, 3.1e9),
        _m("depron", 40, 0.02e9),
        _m("aluminum_6061", 2700, 68.9e9),
        _m("steel", 7850, 200e9),
        _m("brass", 8500, 100e9),
        _m("titanium", 4430, 114e9),
        _m("lead", 11340, 16e9),
    )
}

MaterialRef = Union[str, MaterialSpec]


def resolve_material(ref: MaterialRef) -> MaterialSpec:
    if isinstance(ref, MaterialSpec):
        return ref
    try:
        return MATERIALS[ref]
    except KeyError:
        raise ValueError(f"unknown material {ref!r}; known: {', '.join(sorted(MATERIALS))}") from None


Finish = Literal["mirror", "polished", "optimum_paint", "smooth_paint", "regular_paint", "unfinished", "printed_fdm", "rough"]

# Equivalent sand-grain roughness height, m.
FINISHES: dict[Finish, float] = {
    "mirror": 0.0,
    "polished": 2e-6,
    "optimum_paint": 5e-6,
    "smooth_paint": 20e-6,
    "regular_paint": 60e-6,
    "unfinished": 150e-6,
    "printed_fdm": 200e-6,
    "rough": 500e-6,
}
