"""Differentiable table interpolation used by every tabulated model in the plant.

Tables hold several output channels so that one lookup serves a whole subsystem: a
lookup costs one ``gather`` whatever the channel count, and per-op overhead is what
dominates at small batch size.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor, nn


def pchip_slopes(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Fritsch-Carlson monotone slopes along axis 0 (no overshoot between samples)."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    h = np.diff(x)[:, None]
    d = np.diff(y, axis=0) / h
    m = np.zeros_like(y)
    if len(x) == 2:
        m[:] = d[0]
        return m
    w1 = 2 * h[1:] + h[:-1]
    w2 = h[1:] + 2 * h[:-1]
    same = d[:-1] * d[1:] > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        hm = (w1 + w2) / (w1 / d[:-1] + w2 / d[1:])
    m[1:-1] = np.where(same, hm, 0.0)
    for end, (d0, d1, h0, h1) in ((0, (d[0], d[1], h[0], h[1])), (-1, (d[-1], d[-2], h[-1], h[-2]))):
        s = ((2 * h0 + h1) * d0 - h0 * d1) / (h0 + h1)
        s = np.where(np.sign(s) != np.sign(d0), 0.0, s)
        s = np.where((np.sign(d0) != np.sign(d1)) & (np.abs(s) > 3 * np.abs(d0)), 3 * d0, s)
        m[end] = s
    return m


class _Axis(nn.Module):
    """Maps a query to (left index, fraction), clamped to the table range."""

    def __init__(self, x: np.ndarray):
        super().__init__()
        x = np.asarray(x, float)
        if x.ndim != 1 or len(x) < 2 or np.any(np.diff(x) <= 0):
            raise ValueError("table axis must be strictly increasing with at least 2 points")
        self.n = len(x)
        steps = np.diff(x)
        self.uniform = bool(np.allclose(steps, steps[0], rtol=1e-9, atol=0))
        self.register_buffer("x", torch.as_tensor(x, dtype=torch.float64))
        self.register_buffer("inv_dx", torch.as_tensor(1.0 / steps, dtype=torch.float64))
        self.x0, self.inv_step, self.x1 = float(x[0]), float(1.0 / steps[0]), float(x[-1])

    def locate(self, q: Tensor) -> tuple[Tensor, Tensor]:
        q = q.clamp(self.x0, self.x1)
        if self.uniform:
            u = (q - self.x0) * self.inv_step
            # Clamp after the cast: NaN becomes a valid index, so a diverged row stays NaN
            # instead of failing the lookup for the whole batch.
            i = u.detach().floor().long().clamp(0, self.n - 2)
            return i, u - i
        i = (torch.searchsorted(self.x, q.detach().contiguous(), right=True) - 1).clamp(0, self.n - 2)
        return i, (q - self.x[i]) * self.inv_dx[i]


class Table1D(nn.Module):
    """``f(x) -> (B, C)`` on a uniform or non-uniform grid, clamped at the ends.

    Args:
        x: (N,) strictly increasing.
        y: (N,) or (N, C).
        method: ``"linear"`` or ``"pchip"`` (C1, monotone; use where the derivative of
            the lookup matters, e.g. thrust or atmosphere under gradient training).
    """

    def __init__(self, x, y, method: str = "linear"):
        super().__init__()
        y = np.asarray(y, float)
        if y.ndim == 1:
            y = y[:, None]
        if y.shape[0] != len(x):
            raise ValueError(f"axis has {len(x)} points but table has {y.shape[0]} rows")
        if method not in ("linear", "pchip"):
            raise ValueError(f"unknown interpolation method {method!r}")
        self.axis = _Axis(x)
        self.method = method
        self.channels = y.shape[1]
        self.register_buffer("y", torch.as_tensor(y, dtype=torch.float64))
        if method == "pchip":
            self.register_buffer("m", torch.as_tensor(pchip_slopes(x, y), dtype=torch.float64))

    def forward(self, q: Tensor) -> Tensor:
        """``q``: (B, 1) or (B,). Returns (B, C)."""
        q = q.reshape(-1)
        i, f = self.axis.locate(q)
        f = f.unsqueeze(-1)
        y0, y1 = self.y[i], self.y[i + 1]
        if self.method == "linear":
            return y0 + f * (y1 - y0)
        h = (1.0 / self.axis.inv_dx[i]).unsqueeze(-1)
        f2, f3 = f * f, f * f * f
        return (
            (2 * f3 - 3 * f2 + 1) * y0
            + (f3 - 2 * f2 + f) * h * self.m[i]
            + (3 * f2 - 2 * f3) * y1
            + (f3 - f2) * h * self.m[i + 1]
        )


class TableND(nn.Module):
    """Multilinear interpolation in 2 or 3 variables, clamped, multi-channel.

    ``values`` has shape ``(len(ax0), len(ax1)[, len(ax2)], C)``.
    """

    def __init__(self, axes, values):
        super().__init__()
        values = np.asarray(values, float)
        shape = tuple(len(a) for a in axes)
        if values.shape == shape:
            values = values[..., None]
        if values.shape[:-1] != shape:
            raise ValueError(f"values shape {values.shape} does not match axes {shape}")
        if len(shape) not in (2, 3):
            raise ValueError("TableND supports 2 or 3 axes")
        self.axes = nn.ModuleList(_Axis(a) for a in axes)
        self.channels = values.shape[-1]
        strides = []
        s = 1
        for n in reversed(shape):
            strides.append(s)
            s *= n
        self.strides = tuple(reversed(strides))
        self.register_buffer("flat", torch.as_tensor(values.reshape(-1, self.channels), dtype=torch.float64))

    def forward(self, *q: Tensor) -> Tensor:
        """Each query (B, 1) or (B,). Returns (B, C)."""
        base = 0
        fr = []
        for ax, s, qi in zip(self.axes, self.strides, q):
            i, f = ax.locate(qi.reshape(-1))
            base = base + i * s
            fr.append(f)
        d = len(fr)
        offs = [sum(((c >> k) & 1) * self.strides[k] for k in range(d)) for c in range(1 << d)]
        idx = torch.stack([base + o for o in offs], dim=-1)
        w = None
        for k in range(d):
            wk = torch.stack([fr[k] if (c >> k) & 1 else 1 - fr[k] for c in range(1 << d)], dim=-1)
            w = wk if w is None else w * wk
        return (self.flat[idx] * w.unsqueeze(-1)).sum(dim=-2)
