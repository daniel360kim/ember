"""Shared pieces of the declarative layer.

Specs are plain pydantic models in SI units. The same definitions validate YAML files,
drive the Studio's forms (through JSON Schema) and document every parameter, so units
and descriptions live on the field itself. Angles a person types are in degrees and say
so in the name (``cant_deg``); everything else is SI.

Import-light on purpose: no torch, no geometry kernel.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Iterable, Literal, Mapping, get_args, get_origin

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_serializer


_LONGEST = 1_000_000        # characters of a YAML document, which take up to ten seconds; vehicles have some thousand
_LARGEST = 1_000_000        # values in it, counting what is repeated by reference each time


class _Loader(yaml.SafeLoader):
    """Refuses documents that would keep the program busy for ever.

    A few lines can describe billions of values, by lists of references to lists of references. Vehicle and
    mission files are passed around, so one of them may be a trap, or simply broken.
    """

    def get_single_node(self) -> Any:
        try:
            node = super().get_single_node()
            if node is not None and self._size(node, {}) > _LARGEST:
                raise yaml.constructor.ConstructorError(None, None, "it repeats its contents too often by reference", node.start_mark)
            return node
        except RecursionError:
            raise yaml.composer.ComposerError(None, None, "it is nested too deeply") from None

    def _size(self, node: yaml.Node, known: dict[int, float]) -> float:
        if id(node) not in known:
            known[id(node)] = math.inf      # stays so for a node that contains itself
            parts = node.value if isinstance(node, yaml.CollectionNode) else ()
            known[id(node)] = 1 + sum(self._size(p, known) for part in parts for p in (part if isinstance(part, tuple) else (part,)))
        return known[id(node)]


def read_yaml(text: str) -> Any:
    """The contents of a YAML document. Raises ``yaml.YAMLError`` for a document that is wrong or a trap."""
    if len(text) > _LONGEST:
        raise yaml.YAMLError(f"it is longer than {_LONGEST} characters")
    return yaml.load(text, _Loader)     # noqa: S506  a SafeLoader


class Spec(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True, allow_inf_nan=False)

    @model_serializer(mode="wrap")
    def _keep_tag(self, handler):
        """Always write union tags (``type``, ``kind``); dropping defaults must not drop them."""
        out = handler(self)
        for tag in ("type", "kind"):
            f = type(self).model_fields.get(tag)
            if f is not None and get_origin(f.annotation) is Literal and len(get_args(f.annotation)) == 1:
                out = {tag: getattr(self, tag), **{k: v for k, v in out.items() if k != tag}}
        return out

    def to_yaml(self, path: str | Path | None = None) -> str:
        """Only what differs from the defaults, plus union tags and the schema version."""
        data = self.model_dump(mode="json", exclude_defaults=True, by_alias=True)
        version = getattr(self, "schema_", None)
        if version is not None:
            data = {"schema": version, **data}
        text = yaml.safe_dump(data, sort_keys=False, allow_unicode=True)
        if path is not None:
            Path(path).write_text(text, encoding="utf-8")
        return text

    @classmethod
    def from_yaml(cls, path: str | Path):
        return cls.model_validate(read_yaml(Path(path).read_text(encoding="utf-8")) or {})

    def with_values(self, values: Mapping[str, Any]):
        """A copy with other values in some places, such as ``{"stages.0.parts.2.span": 0.06}``, checked like a file."""
        document = self.model_dump(mode="json", by_alias=True)
        for path, value in values.items():
            *way, last = _keys(path)
            _at(document, way)[last] = value
        return type(self).model_validate(document)

    def value_at(self, path: str) -> Any:
        """What stands at such a place, ready for JSON."""
        return _at(self.model_dump(mode="json", by_alias=True), _keys(path))


def _keys(path: str) -> list[int | str]:
    return [int(key) if key.isdigit() else key for key in path.split(".")]


def _at(document: Any, way: Iterable[int | str]) -> Any:
    for key in way:
        document = document[key]
    return document


_DISPLAY = {"m": ("mm", 1e3), "kg": ("g", 1e3)}


def F(default: Any = ..., doc: str = "", *, unit: str = "", display: tuple[str, float] | None = None, group: str = "", advanced: bool = False, **kw: Any) -> Any:
    """``Field`` with a unit, a preferred display unit, a form group and an "advanced" flag."""
    extra: dict[str, Any] = {}
    if unit:
        extra["unit"] = unit
        d = display or _DISPLAY.get(unit)
        if d:
            extra["display_unit"], extra["display_scale"] = d
    if group:
        extra["group"] = group
    if advanced:
        extra["advanced"] = True
    if "default_factory" in kw:
        return Field(description=doc, json_schema_extra=extra or None, **kw)
    return Field(default, description=doc, json_schema_extra=extra or None, **kw)


METRES = ("m", 1.0)
