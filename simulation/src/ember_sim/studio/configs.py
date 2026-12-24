"""Configuration files: reading them, changing values, and saying exactly what is wrong.

The Studio server and the command line share this module, so a mistake in a vehicle reads
the same in both. A problem is always a path into the document the user wrote plus a reason.
"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence, TypeVar

import yaml
from pydantic import BaseModel, ValidationError

from ..jobs import JOBS
from ..spec import AeroOptions, CadModel, CalibrationSpec, FirmwareSpec, MotorFile, PolicySpec, TrainingSpec, VehicleSpec
from ..spec.base import Spec, read_yaml

SUFFIXES = (".yaml", ".yml")

#: Fields that may name a file. Relative ones start from the folder of the document they are in.
FILE_FIELDS: dict[type[Spec], tuple[str, ...]] = {
    CadModel: ("file",), MotorFile: ("path",), AeroOptions: ("database",), PolicySpec: ("checkpoint",),
    FirmwareSpec: ("source", "policy"), CalibrationSpec: ("log",), TrainingSpec: ("init_from",),
}

#: What happens to a program that reads something without an end.
BOUNDLESS = (MemoryError, RecursionError)

S = TypeVar("S", bound=Spec)


class ConfigError(ValueError):
    """A configuration that cannot be used, with ``errors`` as in docs/studio-api.md."""

    def __init__(self, detail: str, errors: Sequence[Mapping[str, str]] = ()):
        super().__init__(detail)
        self.detail = detail
        self.errors = [dict(e) for e in errors]

    @classmethod
    def at(cls, path: str, message: str) -> "ConfigError":
        return cls(f"{path}: {message}" if path else message, [{"path": path, "message": message}])


@contextmanager
def buildable() -> Iterator[None]:
    """A specification can be valid and still describe something that cannot be built, or not on this computer."""
    try:
        yield
    except ConfigError:
        raise
    except (ValueError, LookupError, OSError, *BOUNDLESS) as e:
        raise ConfigError(reason(e)) from None


def reason(e: Exception) -> str:
    """What is wrong, without the advice on files and folders: the Studio has buttons for that."""
    if isinstance(e, BOUNDLESS):
        return "this takes more memory than there is" if isinstance(e, MemoryError) else "this is nested too deeply"
    return str(e).partition(". To add one, ")[0]


# --- validation ----------------------------------------------------------------------


def validate(model: type[S], document: Any) -> S:
    try:
        return model.model_validate(document)
    except ValidationError as e:
        errors = problems(e, document)
        first = errors[0]
        more = f" (and {len(errors) - 1} more)" if len(errors) > 1 else ""
        raise ConfigError(ConfigError.at(first["path"], first["message"]).detail + more, errors) from None


def problems(error: ValidationError, document: Any) -> list[dict[str, str]]:
    """Pydantic's findings as paths into ``document`` and readable messages."""
    found = []
    for e in error.errors(include_url=False):
        message = str(e["ctx"]["error"]) if e["type"] == "value_error" else e["msg"]
        found.append((document_path(document, e["loc"], missing=e["type"] == "missing"), e["type"], message))

    def beaten(path: str, kind: str) -> bool:
        # "A file name or an inline vehicle" reports why each alternative failed. "Should be a
        # string" is noise when another alternative at the same place got further.
        return kind.endswith("_type") and any(p.startswith(path + ".") or (p == path and not k.endswith("_type")) for p, k, _ in found)

    return [{"path": p, "message": m} for p, k, m in found if not beaten(p, k)]


def document_path(document: Any, loc: Sequence[str | int], *, missing: bool = False) -> str:
    """Translate a pydantic location into a path that exists in the document.

    Pydantic inserts the name of the union member it tried ("nose_cone", "VehicleSpec"),
    which the author of the document never wrote.
    """
    node, path, tag_passed = document, [], False
    for i, key in enumerate(loc):
        if isinstance(node, Mapping):
            if not tag_passed and key in (node.get("type"), node.get("kind")):
                tag_passed = True
                continue
            if key not in node:
                if missing and i == len(loc) - 1:
                    path.append(key)
                continue
        elif not (isinstance(node, (list, tuple)) and isinstance(key, int) and key < len(node)):
            continue
        node, tag_passed = node[key], False
        path.append(key)
    return ".".join(map(str, path))


# --- files ---------------------------------------------------------------------------


def read_document(path: Path) -> dict[str, Any]:
    try:
        document = read_yaml(path.read_text(encoding="utf-8"))
    except OSError as e:
        raise ConfigError(f"cannot read {path}: {e.strerror}") from None
    except (yaml.YAMLError, UnicodeDecodeError) as e:
        mark = getattr(e, "problem_mark", None)
        where = f" at line {mark.line + 1}, column {mark.column + 1}" if mark else ""
        raise ConfigError(f"{path} is not valid YAML{where}: {getattr(e, 'problem', None) or e}") from None
    if not isinstance(document, dict):
        raise ConfigError(f"{path} should hold 'name: value' settings, not {type(document).__name__}")
    return document


def read_vehicle(path: Path) -> VehicleSpec:
    """A vehicle file in the current schema or that of the v1 prototype."""
    document = read_document(path)
    if "stages" in document:
        return validate(VehicleSpec, document)
    from ..io.v1_yaml import load_vehicle

    with buildable():
        return load_vehicle(path)


def absolute_paths(node: Any, folders: Sequence[Path]) -> None:
    """Make relative file references absolute, in place; the first folder that has the file wins.

    A run then no longer depends on where it was started from. Names found in none of the
    folders (a run id, a motor from the library) stay as they are.
    """
    if isinstance(node, BaseModel):
        for field in FILE_FIELDS.get(type(node), ()):
            if value := getattr(node, field):
                candidates = ((folder / Path(value).expanduser()).resolve() for folder in folders)  # "../aero/x.json" even before the folder exists
                if path := next((c for c in candidates if c.is_file()), None):
                    setattr(node, field, str(path))
        node = [getattr(node, name) for name in type(node).model_fields]
    elif isinstance(node, dict):
        node = list(node.values())
    if isinstance(node, (list, tuple)):
        for child in node:
            absolute_paths(child, folders)


# --- jobs from the command line --------------------------------------------------------


def load_job(kind: str, path: Path, overrides: Sequence[str] = ()) -> Spec:
    """A job configuration with ``key.path=value`` overrides applied and its vehicle inline."""
    document = read_document(path)
    folder = path.resolve().parent
    folders = [folder, Path.cwd(), folder.parent / "vehicles"]
    for override in overrides:
        key, separator, text = override.partition("=")
        if not separator:
            raise ConfigError(f"--set {override}: expected key.path=value")
        if key.startswith("vehicle."):
            inline_vehicle(document, folders)
        set_value(document, key, _parse_value(override, text))
    inline_vehicle(document, folders)
    spec = validate(JOBS[kind][0], document)
    absolute_paths(spec, folders)
    return spec


def _parse_value(override: str, text: str) -> Any:
    try:
        return read_yaml(text)
    except yaml.YAMLError as e:
        raise ConfigError(f"--set {override}: {getattr(e, 'problem', None) or e}") from None


def set_value(document: Any, path: str, value: Any) -> None:
    """Assign ``a.b.0.c``, creating mappings that are not there yet."""
    node = document
    keys = path.split(".")
    for i, key in enumerate(keys):
        last = i == len(keys) - 1
        if isinstance(node, list):
            if not (key.isdigit() and int(key) < len(node)):
                raise ConfigError.at(path, f"{'.'.join(keys[:i])} has {len(node)} entries, numbered from 0; {key!r} is not one of them")
            key = int(key)
        elif not isinstance(node, dict):
            raise ConfigError.at(path, f"{'.'.join(keys[:i])} is a single value, it has no {key!r}")
        if last:
            node[key] = value
        else:
            if isinstance(node, dict) and node.get(key) is None:
                node[key] = {}
            node = node[key]


def inline_vehicle(document: dict[str, Any], folders: Sequence[Path]) -> None:
    """Replace the name of a vehicle file, with or without its suffix, by its contents."""
    name = document.get("vehicle")
    if not isinstance(name, str):
        return
    path = next((f / (name + s) for f in folders for s in ("", *SUFFIXES) if (f / (name + s)).is_file()), None)
    if path is None:
        raise ConfigError.at("vehicle", f"no file {name!r} in {', '.join(dict.fromkeys(str(f) for f in folders))}")
    try:
        vehicle = read_vehicle(path)
    except ConfigError as e:
        raise ConfigError(f"{path}: {e.detail}", [{**p, "path": f"vehicle.{p['path']}".rstrip(".")} for p in e.errors]) from None
    absolute_paths(vehicle, [path.parent])
    document["vehicle"] = vehicle.model_dump(mode="json", by_alias=True)
