"""Minimal 3MF reader: named objects, components, placement, base colours and the length unit.

3MF is a zip archive with an XML model (3MF Core Specification 1.3). Slicers that use the
production extension store each object in its own model file, referenced by ``p:path``.
"""

from __future__ import annotations

import posixpath
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import numpy as np

UNITS = {"micron": 1e-6, "millimeter": 1e-3, "centimeter": 1e-2, "inch": 0.0254, "foot": 0.3048, "meter": 1.0}
_ROOT_TYPE = "http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"


@dataclass
class _Object:
    name: str
    color: str | None
    vertices: np.ndarray | None = None
    faces: np.ndarray | None = None
    components: list[tuple[tuple[str, str], np.ndarray]] = field(default_factory=list)  # (object key, 4x3 transform)


@dataclass
class PlacedMesh:
    name: str
    color: str | None
    vertices: np.ndarray    # file units, in place
    faces: np.ndarray


def read_3mf(path: Path) -> tuple[list[PlacedMesh], float]:
    """Every mesh on the build plate, and metres per file unit."""
    try:
        with ZipFile(path) as archive:
            return _Model(archive).placed()
    except KeyError as e:
        raise ValueError(f"{path.name} is damaged: it refers to {e.args[0]!r}, which is not in the file") from None
    except (BadZipFile, ET.ParseError) as e:
        raise ValueError(f"{path.name} is not a readable 3MF file ({e})") from None


class _Model:
    def __init__(self, archive: ZipFile):
        self.archive = archive
        self.names = {n.lower().lstrip("/"): n for n in archive.namelist()}  # part names ignore case
        self.objects: dict[tuple[str, str], _Object] = {}
        self.items: list[tuple[tuple[str, str], np.ndarray]] = []
        self.loaded: set[str] = set()
        root = self._root()
        self.unit = UNITS[self._load(root).get("unit", "millimeter")]

    def placed(self) -> tuple[list[PlacedMesh], float]:
        out: list[PlacedMesh] = []
        for key, transform in self.items:
            self._place(key, transform, "", None, out)
        return out, self.unit

    def _place(self, key: tuple[str, str], transform: np.ndarray, name: str, color: str | None, out: list[PlacedMesh]) -> None:
        self._load(key[0])
        obj = self.objects[key]
        name, color = obj.name or name, obj.color or color
        if obj.vertices is not None:
            faces = obj.faces if np.linalg.det(transform[:3]) > 0 else obj.faces[:, ::-1]
            out.append(PlacedMesh(name, color, obj.vertices @ transform[:3] + transform[3], faces))
        for child, inner in obj.components:
            self._place(child, np.vstack([inner[:3] @ transform[:3], inner[3] @ transform[:3] + transform[3]]), name, color, out)

    def _root(self) -> str:
        if "_rels/.rels" in self.names:
            for rel in ET.fromstring(self._bytes("_rels/.rels")):
                if rel.get("Type") == _ROOT_TYPE:
                    return rel.get("Target", "").lower().lstrip("/")
        return "3d/3dmodel.model"

    def _bytes(self, name: str) -> bytes:
        return self.archive.read(self.names[posixpath.normpath(name.lower().lstrip("/"))])

    def _load(self, part: str) -> ET.Element | None:
        """Parse one model file (once) and return its root element."""
        if part in self.loaded:
            return None
        self.loaded.add(part)
        model = ET.fromstring(self._bytes(part))
        palettes: dict[str, list[str | None]] = {}
        for node in model.iter():
            tag = _local(node.tag)
            if tag == "basematerials":
                palettes[node.get("id", "")] = [_rgb(b.get("displaycolor")) for b in node]
            elif tag == "object":
                solid = node.get("type", "model") in ("model", "surface")   # the rest is support material
                self.objects[part, node.get("id", "")] = self._object(node, part, palettes) if solid else _Object("", None)
            elif tag == "item":
                self.items.append(self._reference(node, part))
        return model

    def _object(self, node: ET.Element, part: str, palettes: dict[str, list[str | None]]) -> _Object:
        palette = palettes.get(node.get("pid", ""), [])
        index = int(node.get("pindex", 0))
        obj = _Object(node.get("name", "").strip(), palette[index] if index < len(palette) else None)
        for child in node:
            tag = _local(child.tag)
            if tag == "mesh":
                tables = {_local(c.tag): c for c in child}
                obj.vertices = np.array([[v.get("x"), v.get("y"), v.get("z")] for v in tables["vertices"]], dtype=float).reshape(-1, 3)
                obj.faces = np.array([[t.get("v1"), t.get("v2"), t.get("v3")] for t in tables["triangles"]], dtype=np.int64).reshape(-1, 3)
            elif tag == "components":
                obj.components = [self._reference(c, part) for c in child]
        return obj

    @staticmethod
    def _reference(node: ET.Element, part: str) -> tuple[tuple[str, str], np.ndarray]:
        target = next((v for k, v in node.attrib.items() if _local(k) == "path"), part)
        text = node.get("transform")
        transform = np.array(text.split(), dtype=float).reshape(4, 3) if text else np.eye(4, 3)
        return (target.lower().lstrip("/"), node.get("objectid", "")), transform


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _rgb(color: str | None) -> str | None:
    return color[:7].upper() if color and color.startswith("#") and len(color) >= 7 else None
