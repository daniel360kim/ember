"""Minimal 3MF reader: named objects, components, placement, base colours and the length unit.

3MF is a zip archive with an XML model (3MF Core Specification 1.3). Slicers that use the
production extension store each object in its own model file, referenced by ``p:path``. The
content is untrusted, so document types are refused and the size of the result is limited.
"""

from __future__ import annotations

import posixpath
import zipfile
import zlib
from array import array
from dataclasses import dataclass, field
from pathlib import Path
from typing import BinaryIO, NoReturn
from xml.parsers import expat

import numpy as np

from .model import check_size

UNITS = {"micron": 1e-6, "millimeter": 1e-3, "centimeter": 1e-2, "inch": 0.0254, "foot": 0.3048, "meter": 1.0}
MAX_BYTES = 400_000_000     # unpacked, enough for the triangles that ``check_size`` allows
MAX_DEPTH = 100             # of components inside components
_ROOT_TYPE = "http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"

Key = tuple[str, str]       # model file and object id


@dataclass
class _Object:
    name: str = ""
    color: str | None = None
    points: array = field(default_factory=lambda: array("d"))       # x, y, z of every vertex in turn
    corners: array = field(default_factory=lambda: array("q"))      # three vertices of every triangle in turn
    components: list[tuple[Key, np.ndarray]] = field(default_factory=list)      # with 4x3 transforms


@dataclass
class PlacedMesh:
    name: str
    color: str | None
    vertices: np.ndarray    # file units, in place
    faces: np.ndarray


def read_3mf(path: Path) -> tuple[list[PlacedMesh], float]:
    """Every mesh on the build plate, and metres per file unit."""
    try:
        with zipfile.ZipFile(path) as archive:
            model = _Model(archive)
            return model.placed(), model.unit
    except (zipfile.BadZipFile, zlib.error, expat.ExpatError, ValueError, RuntimeError, EOFError) as e:
        raise ValueError(f"{path.name} cannot be read as 3MF: {e}") from None


class _Model:
    """The model files of an archive, read when something refers to them."""

    def __init__(self, archive: zipfile.ZipFile):
        self.archive = archive
        self.members = {i.filename.lower().lstrip("/"): i for i in archive.infolist()}      # part names ignore case
        self.bytes = 0
        self.files: dict[str, _ModelFile] = {}
        self.parts = self.triangles = 0
        self.root = self._file(self._root())
        if self.root.unit not in UNITS:
            raise ValueError(f"it uses the unit {self.root.unit!r}; known are {', '.join(UNITS)}")
        self.unit = UNITS[self.root.unit]

    def placed(self) -> list[PlacedMesh]:
        out: list[PlacedMesh] = []
        for key, transform in self.root.items:
            self._place(key, transform, "", None, out, 0)
        return out

    def _place(self, key: Key, transform: np.ndarray, name: str, color: str | None, out: list[PlacedMesh], depth: int) -> None:
        if depth > MAX_DEPTH:
            raise ValueError("components contain each other")
        obj = self._file(key[0]).objects.get(key[1])
        if obj is None:
            raise ValueError(f"it refers to object {key[1]!r}, which is not in the file")
        self.parts, self.triangles = self.parts + 1, self.triangles + len(obj.corners) // 3
        check_size("the model", self.parts, self.triangles)
        name, color = obj.name or name, obj.color or color
        if obj.corners:
            vertices, faces = np.array(obj.points).reshape(-1, 3), np.array(obj.corners).reshape(-1, 3)
            if faces.min() < 0 or faces.max() >= len(vertices):
                raise ValueError(f"a triangle of object {key[1]!r} has a corner that is not there")
            out.append(PlacedMesh(name, color, vertices @ transform[:3] + transform[3], faces if np.linalg.det(transform[:3]) > 0 else faces[:, ::-1]))
        for child, inner in obj.components:
            self._place(child, np.vstack([inner[:3] @ transform[:3], inner[3] @ transform[:3] + transform[3]]), name, color, out, depth + 1)

    def _root(self) -> str:
        if "_rels/.rels" not in self.members:
            return "3d/3dmodel.model"
        targets: list[str] = []

        def start(_, attributes: dict[str, str]) -> None:
            if attributes.get("Type") == _ROOT_TYPE:
                targets.append(attributes.get("Target", ""))

        _parse(self._open("_rels/.rels"), start)
        return targets[0] if targets else "3d/3dmodel.model"

    def _file(self, name: str) -> _ModelFile:
        name = posixpath.normpath(name.lower().lstrip("/"))
        if name not in self.files:
            self.files[name] = _ModelFile(name, self._open(name))
        return self.files[name]

    def _open(self, name: str) -> BinaryIO:
        """One file of the archive. It yields as much as its entry says at most, so adding up the entries limits them all."""
        info = self.members.get(name)
        if info is None:
            raise ValueError(f"it refers to {name}, which is not in the file")
        if info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
            raise ValueError("it is compressed in a way that 3MF does not use")
        self.bytes += info.file_size
        if self.bytes > MAX_BYTES:
            raise ValueError(f"it unpacks to more than {MAX_BYTES // 10**6} MB")
        return self.archive.open(info)


class _ModelFile:
    """Objects and build items of one model file. They are collected while it is parsed, because the tree of a large mesh takes gigabytes."""

    def __init__(self, name: str, source: BinaryIO):
        self.name = name
        self.unit = "millimeter"
        self.objects: dict[str, _Object] = {}
        self.items: list[tuple[Key, np.ndarray]] = []
        self._object, self._palette = _Object(), []
        self._palettes: dict[str, list[str | None]] = {}
        _parse(source, self._element)

    def _element(self, tag: str, a: dict[str, str]) -> None:
        try:
            match _local(tag):
                case "vertex":
                    self._object.points.extend((float(a["x"]), float(a["y"]), float(a["z"])))
                case "triangle":
                    self._object.corners.extend((int(a["v1"]), int(a["v2"]), int(a["v3"])))
                case "model":
                    self.unit = a.get("unit", self.unit)
                case "basematerials":
                    self._palette = self._palettes[a.get("id", "")] = []
                case "base":
                    self._palette.append(_rgb(a.get("displaycolor")))
                case "object":
                    self._object = _Object(a.get("name", "").strip(), self._color(a.get("pid", ""), int(a.get("pindex", 0))))
                    # What is of another type is support material.
                    self.objects[a.get("id", "")] = self._object if a.get("type", "model") in ("model", "surface") else _Object()
                case "component":
                    self._object.components.append(self._reference(a))
                case "item":
                    self.items.append(self._reference(a))
        except KeyError as e:
            raise ValueError(f"a <{_local(tag)}> lacks its {e.args[0]!r}") from None
        except (ValueError, OverflowError) as e:
            raise ValueError(f"a <{_local(tag)}> makes no sense: {e}") from None

    def _color(self, palette: str, index: int) -> str | None:
        colors = self._palettes.get(palette, [])
        return colors[index] if 0 <= index < len(colors) else None

    def _reference(self, a: dict[str, str]) -> tuple[Key, np.ndarray]:
        file = next((v for k, v in a.items() if _local(k) == "path"), self.name)
        numbers = [float(x) for x in a.get("transform", "1 0 0 0 1 0 0 0 1 0 0 0").split()]
        if len(numbers) != 12:
            raise ValueError(f"its transform has {len(numbers)} numbers instead of 12")
        return (file, a.get("objectid", "")), np.array(numbers).reshape(4, 3)


def _parse(source: BinaryIO, element) -> None:
    """Call ``element`` with the tag and attributes of every element, namespaces written as in ``namespace}tag``."""

    def refuse(*_) -> NoReturn:
        raise ValueError("it declares a document type, which 3MF does not allow")

    parser = expat.ParserCreate(namespace_separator="}")
    parser.StartDoctypeDeclHandler, parser.StartElementHandler = refuse, element
    with source:
        parser.ParseFile(source)


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _rgb(color: str | None) -> str | None:
    return color[:7].upper() if color and color.startswith("#") and len(color) >= 7 else None
