"""Assigns materials and weighed masses to the parts of an assembly by name.

A name in ``CadModel`` may be that of a part, of any of its copies, or of an assembly around
it; the closest match wins. The mass given for an assembly is that of everything in it, so
parts inside with a mass of their own leave the rest to the others.
"""

from __future__ import annotations

import difflib
from collections import defaultdict
from dataclasses import dataclass
from typing import Collection

import numpy as np

from ..spec.materials import resolve_material
from ..spec.vehicle import CadModel
from .model import CadAssembly, CadPart
from .report import CadReport, listed
from .triangles import sheet_properties


@dataclass
class WeighedPart:
    part: CadPart
    mass: float         # kg
    material: str       # "" when its mass was given


def match_parts(assembly: CadAssembly, keys: Collection[str], field: str) -> dict[str, tuple[str, str]]:
    """For each part that one of ``keys`` names: the key, and the part or assembly it matched.

    ``field`` is where the keys come from, for the message when one matches nothing.
    """
    found: dict[str, tuple[str, str]] = {}
    for part in assembly.parts:
        for node in assembly.lineage(part.name):
            key = next((k for k in (node.name, *node.aliases) if k in keys), None)
            if key is not None:
                found[part.name] = key, node.name
                break
    known = {k for node in assembly.nodes.values() for k in (node.name, *node.aliases)}
    for key in keys:
        if key not in known:
            close = difflib.get_close_matches(key, known, n=3) or sorted(known)[:10]
            raise ValueError(f"{field} names {key!r}, but {assembly.source.name} has no such part; did you mean {', '.join(map(repr, close))}?")
    return found


def weigh(assembly: CadAssembly, parts: list[CadPart], model: CadModel, report: CadReport) -> list[WeighedPart]:
    """Mass of every part: given, or volume times the density of its material."""
    materials = match_parts(assembly, model.part_materials, "part_materials")
    given = match_parts(assembly, model.part_masses, "part_masses")
    out: dict[str, WeighedPart] = {}
    groups: dict[str, list[CadPart]] = defaultdict(list)     # parts to be weighed together, by the node that was weighed
    for p in parts:
        material = resolve_material(model.part_materials[materials[p.name][0]] if p.name in materials else model.default_material)
        out[p.name] = WeighedPart(p, material.density * p.volume, material.name)
        if p.name in given:
            groups[given[p.name][1]].append(p)
    for node in sorted(groups, key=lambda n: -len(assembly.lineage(n))):     # innermost first
        members = groups[node]
        total = model.part_masses[given[members[0].name][0]]
        own = {p.name for p in members}
        inside = sum(w.mass for name, w in out.items() if name not in own and any(n.name == node for n in assembly.lineage(name)))
        if inside > total:
            raise ValueError(f"part_masses gives {node!r} {total:g} kg, but the parts inside it that have a mass of their own come to {inside:g} kg")
        # The solids share the weight as their materials would, open surfaces by area.
        share = np.array([out[p.name].mass for p in members])
        if share.sum() == 0.0:
            share = np.array([sheet_properties(p.mesh.vertices, p.mesh.faces)[0] for p in members])
        for p, s in zip(members, share / share.sum()):
            out[p.name] = WeighedPart(p, float((total - inside) * s), "")
    hollow = [name for name, w in out.items() if w.mass == 0.0 and w.material]
    if hollow:
        report.warn(f"{listed(hollow)}: no mass, because the surface encloses no volume; give it in part_masses if the part is real")
    return list(out.values())
