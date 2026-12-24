"""Shared pieces of the declarative layer.

Specs are plain pydantic models in SI units. The same definitions validate YAML files,
drive the Studio's forms (through JSON Schema) and document every parameter, so units
and descriptions live on the field itself. Angles a person types are in degrees and say
so in the name (``cant_deg``); everything else is SI.

Import-light on purpose: no torch, no geometry kernel.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, get_args, get_origin

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_serializer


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
        return cls.model_validate(yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {})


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
