"""The folder a person works in.

::

    <root>/
        configs/vehicles, motors, missions, controllers, training, aero, logs
        runs/
        .trash/     what was deleted in the Studio

An id is a file name without its suffix. Ids arrive in URLs, so an existing file is looked up
in the listing of its folder and a new one must have a plain name. Folders appear when
something is saved in them; opening a workspace writes nothing.
"""

from __future__ import annotations

import os
import re
import secrets
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

from ..files import replace_file
from ..spec import VehicleSpec
from .configs import SUFFIXES, ConfigError, S, absolute_paths, read_vehicle, validate

MOTOR_PATH = "EMBER_MOTOR_PATH"  # propulsion.library.MOTOR_PATH_VARIABLE, whose module loads torch

Kind = Literal["vehicles", "motors", "missions", "controllers", "training", "aero", "logs"]

# A plain file name on every system: none of the characters Windows forbids, no leading dot
# (hidden files, "..") and no trailing dot or space.
_ID = re.compile(r'(?![. ])[^<>:"/\\|?*\x00-\x1f\x7f]{1,120}(?<![. ])')
_WINDOWS_DEVICE = re.compile(r"(?i)(con|prn|aux|nul|com\d|lpt\d)(\..*)?")


class NotFound(LookupError):
    """No file has the id that was asked for."""


def check_id(name: str) -> str:
    if not _ID.fullmatch(name) or _WINDOWS_DEVICE.fullmatch(name):
        raise ConfigError.at("id", f"{name!r} cannot be used as a file name")
    return name


def slug(name: str, fallback: str) -> str:
    """A file name for something called ``name``."""
    return re.sub(r"\W+", "-", name.lower()).strip("-_")[:60] or fallback


def modified(path: Path) -> str:
    return datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat(timespec="seconds")


def write_atomic(path: Path, data: bytes) -> None:
    """Replace a file in one step: after a crash it holds either the old or the new contents."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{secrets.token_hex(4)}.tmp")
    try:
        with open(tmp, "xb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        replace_file(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def use_motors(folder: Path) -> None:
    """Let vehicles name the motors kept in ``folder``, in this process and in the jobs it starts."""
    listed = [d for d in os.environ.get(MOTOR_PATH, "").split(os.pathsep) if d]
    if folder.is_dir() and str(folder) not in listed:
        os.environ[MOTOR_PATH] = os.pathsep.join([str(folder), *listed])
    elif str(folder) in listed and not folder.is_dir():  # deleted while this process was running
        os.environ[MOTOR_PATH] = os.pathsep.join(d for d in listed if d != str(folder))


def _claim(path: Path) -> bool:
    """Create an empty file unless there is one, so that two requests at once never share a name."""
    try:
        path.touch(exist_ok=False)
    except FileExistsError:
        return False
    return True


class Workspace:
    def __init__(self, root: str | Path):
        self.root = Path(root).expanduser().resolve()

    # -- files --------------------------------------------------------------------------

    def folder(self, kind: Kind) -> Path:
        return self.root / "configs" / kind

    def files(self, kind: Kind, suffixes: Sequence[str] = SUFFIXES) -> dict[str, Path]:
        """Id to path, in alphabetical order. Of two suffixes with one name, the first listed wins."""
        folder = self.folder(kind)
        found = folder.iterdir() if folder.is_dir() else ()
        usable = [p for p in found if p.suffix.lower() in suffixes and _ID.fullmatch(p.stem) and p.is_file()]
        paths: dict[str, Path] = {}
        for p in sorted(usable, key=lambda p: (p.stem.lower(), p.stem, suffixes.index(p.suffix.lower()))):
            paths.setdefault(p.stem, p)
        return paths

    def find(self, kind: Kind, file_id: str, suffixes: Sequence[str] = SUFFIXES) -> Path:
        try:
            return self.files(kind, suffixes)[file_id]
        except KeyError:
            raise NotFound(f"there is no {file_id!r} in {self.folder(kind)}") from None

    def save(self, kind: Kind, file_id: str, data: bytes, suffixes: Sequence[str] = SUFFIXES) -> Path:
        """Overwrite the file with this id, or create it."""
        path = self.files(kind, suffixes).get(file_id) or self.folder(kind) / (check_id(file_id) + suffixes[0])
        write_atomic(path, data)
        return path

    def create(self, kind: Kind, name: str, data: bytes, suffixes: Sequence[str] = SUFFIXES) -> Path:
        """Save under ``name`` or, when that is taken, ``name-2``, ``name-3``, ..."""
        folder, taken = self.folder(kind), self.files(kind, suffixes)
        file_id, k = check_id(name), 1
        folder.mkdir(parents=True, exist_ok=True)
        while file_id in taken or not _claim(folder / (file_id + suffixes[0])):
            k += 1
            file_id = f"{name}-{k}"
        path = folder / (file_id + suffixes[0])
        write_atomic(path, data)
        return path

    def trash(self, path: Path) -> Path:
        """Move a file out of the way, to a name that says when."""
        target = self.root / ".trash" / f"{datetime.now():%Y%m%d-%H%M%S}-{secrets.token_hex(2)}-{path.name}"
        target.parent.mkdir(exist_ok=True)
        return Path(shutil.move(path, target))

    def complete(self, model: type[S], document: Mapping[str, Any]) -> S:
        """A validated configuration that no longer depends on this folder: the vehicle it names is inline, and the
        files it refers to have absolute paths."""
        document = dict(document)
        if isinstance(vehicle_id := document.get("vehicle"), str):
            for suffix in SUFFIXES:
                vehicle_id = vehicle_id.removesuffix(suffix)
            try:
                document["vehicle"] = self.read_vehicle(vehicle_id).model_dump(mode="json", by_alias=True)
            except NotFound as e:
                raise ConfigError.at("vehicle", str(e)) from None
        spec = validate(model, document)
        absolute_paths(spec.vehicle, [self.folder("vehicles")])
        absolute_paths(spec, [self.root])
        return spec

    # -- motors -------------------------------------------------------------------------

    def use_motors(self) -> None:
        use_motors(self.folder("motors"))

    def add_motor_file(self, file: Path) -> None:
        """Copy a motor file here. An older one of the same name goes to the trash, or it would hide the new one."""
        target = self.folder("motors") / file.name
        if target.exists():
            self.trash(target)
        write_atomic(target, file.read_bytes())
        self.use_motors()

    # -- vehicles -----------------------------------------------------------------------

    def read_vehicle(self, vehicle_id: str) -> VehicleSpec:
        return read_vehicle(self.find("vehicles", vehicle_id))

    def save_vehicle(self, vehicle_id: str, spec: VehicleSpec) -> None:
        self.save("vehicles", vehicle_id, vehicle_yaml(spec))

    def create_vehicle(self, spec: VehicleSpec, name: str | None = None) -> str:
        """Returns the id."""
        return self.create("vehicles", name or slug(spec.name, "vehicle"), vehicle_yaml(spec)).stem

    def add_cad_file(self, file: Path) -> str:
        """Keep a copy of a CAD model. Returns its name relative to the vehicle files."""
        folder, data = self.folder("vehicles") / "cad", file.read_bytes()
        target, k = folder / file.name, 1
        while target.exists() and target.read_bytes() != data:
            k += 1
            target = folder / f"{file.stem}-{k}{file.suffix}"
        if not target.exists():
            write_atomic(target, data)
        return f"cad/{target.name}"


def vehicle_yaml(spec: VehicleSpec) -> bytes:
    return spec.to_yaml().encode()
