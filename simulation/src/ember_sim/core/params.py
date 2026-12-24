"""Episode parameters: every per-flight quantity that can differ from nominal.

One registry (``param_defs.PARAMS``) defines them all, and one flat ``(B, P)`` tensor stores
them. Domain randomization, Monte Carlo dispersions, sensor error draws and system
identification are therefore the same operation on the same object: pick columns, set
or sample or differentiate them.

Values are offsets or multipliers around the nominal vehicle; ``EpisodeParams.nominal``
is an exact no-op on every model.
"""

from __future__ import annotations

from itertools import compress
from typing import Iterable, Mapping

import torch
from torch import Tensor

from .param_defs import _SLICES, PARAM_DIM, PARAM_INDEX, PARAMS, ParamDef, param_slice

__all__ = ["EpisodeParams", "PARAMS", "PARAM_DIM", "PARAM_INDEX", "ParamDef", "param_slice"]


class EpisodeParams:
    """Batched episode parameters. Read as attributes: ``ep.thrust_scale`` is (B, 1)."""

    __slots__ = ("data", "_views")

    def __init__(self, data: Tensor):
        if data.ndim != 2 or data.shape[1] != PARAM_DIM:
            raise ValueError(f"expected (B, {PARAM_DIM}) tensor, got {tuple(data.shape)}")
        self.data = data
        self._views: dict[str, Tensor] = {}

    @classmethod
    def nominal(cls, batch: int = 1, *, device=None, dtype=None) -> "EpisodeParams":
        row = torch.cat([torch.full((p.size,), p.nominal, device=device, dtype=dtype) for p in PARAMS])
        return cls(row.expand(batch, PARAM_DIM).clone())

    def __getattr__(self, name: str) -> Tensor:
        # Views are cached: attribute access happens inside every dynamics evaluation. One that was
        # made under ``no_grad`` is cut off from ``data``, so it must not serve a later gradient.
        views = object.__getattribute__(self, "_views")
        v = views.get(name)
        if v is not None and (v.grad_fn is not None or not (self.data.requires_grad and torch.is_grad_enabled())):
            return v
        if name not in _SLICES:
            raise AttributeError(name)
        v = views[name] = self.data[:, _SLICES[name]]
        return v

    @property
    def batch(self) -> int:
        return self.data.shape[0]

    def replace(self, **updates: Tensor | float | Iterable[float]) -> "EpisodeParams":
        """New object with some parameters overwritten (broadcast to the batch)."""
        data = self.data.clone()
        for name, value in updates.items():
            s = param_slice(name)
            v = torch.as_tensor(value, dtype=data.dtype, device=data.device)
            data[:, s] = v.expand(data.shape[0], s.stop - s.start) if v.ndim < 2 else v
        return EpisodeParams(data)

    def where(self, mask: Tensor, other: "EpisodeParams") -> "EpisodeParams":
        """Rows of ``other`` where ``mask`` (B,) or (B, 1) is true, else rows of self."""
        return EpisodeParams(torch.where(mask.reshape(-1, 1), other.data, self.data))

    def index(self, idx) -> "EpisodeParams":
        return EpisodeParams(self.data[idx].reshape(-1, PARAM_DIM))

    def to(self, *args, **kwargs) -> "EpisodeParams":
        return EpisodeParams(self.data.to(*args, **kwargs))

    def to_dict(self, row: int = 0) -> dict[str, float | list[float]]:
        out: dict[str, float | list[float]] = {}
        for p in PARAMS:
            v = self.data[row, _SLICES[p.name]].tolist()
            out[p.name] = v[0] if p.size == 1 else v
        return out

    def differing(self) -> list[dict[str, float | list[float]]]:
        """For every row the parameters that are not nominal."""
        data, nominal = self.data.cpu(), EpisodeParams.nominal(1, dtype=self.data.dtype).data
        out: list[dict[str, float | list[float]]] = [{} for _ in range(self.batch)]
        for p in PARAMS:
            values = data[:, _SLICES[p.name]]
            differs = (values != nominal[:, _SLICES[p.name]]).any(-1).tolist()
            for entry, value in compress(zip(out, values.tolist()), differs):
                entry[p.name] = value if p.size > 1 else value[0]
        return out

    @classmethod
    def from_dict(cls, values: Mapping[str, float | Iterable[float]], batch: int = 1, *, device=None, dtype=None) -> "EpisodeParams":
        return cls.nominal(batch, device=device, dtype=dtype).replace(**values)
