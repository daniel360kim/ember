r"""Continuous turbulence with Dryden or von Karman spectra, as a frozen field.

The usual recipe filters white noise along the flight path, so the gust depends on how the
path was stepped. An adaptive integrator that retries steps, or a training run that needs
the same episode twice, cannot use that. Here the gust is an ordinary smooth function of
position and time: a sum of plane waves (Kraichnan 1970, Phys. Fluids 13, 22)::

    u(x, t) = sum_n  a_n p_n cos(k_n . (x - U t) + w_n t + phi_n),    |p_n| = 1,  p_n . k_n = 0
    a_n^2   = 4 E(k_n) dk_n

``E`` is the energy spectrum of isotropic turbulence, so *every* straight path at constant
speed sees the standard longitudinal spectrum along itself and the transverse one across.
The military specification only covers level flight; this is what extends it to a climb.

Three things are layered on top.

*Realisations.* The wave set is fixed, and each value of ``ep.gust_seed`` picks a rigid
rotation and shift of it. A single set of 256 waves is typically 25 % off in any one octave
of the spectrum; averaged over random rotations it is exact, so an ensemble of flights has
the right statistics while each flight is still an individual draw.

*Height.* Scale length and intensity follow MIL-F-8785C, so ``a_n`` changes with height, and
differently for the horizontal and vertical components. That (height x wave) matrix is
smooth: its first few singular vectors reproduce the gusts to 1.5 % of sigma. The factors
belonging to height are columns of the environment's altitude table.

*Drift.* Taylor's hypothesis: the pattern moves with the mean wind. One speed is used for
all heights, because carrying each height at its own wind would shear the pattern further
and further as time passes. It is the wind at 4 m, because the choice matters most to a rocket
that is slower than the wind. One that hovers between 2 and 10 m then meets gusts with the
spectrum that the wind around it calls for, to 20 %. For a rocket that climbs at 20 m/s through
100 m they are 5 % too slow, for one that sinks from there at 5 m/s under a parachute 25 % too
fast. On top of the drift every wave moves at a random speed of order sigma
(``w_n = sigma k_n xi_n`` with normal ``xi_n``), because eddies are swept along by larger ones
(Tennekes 1975, J. Fluid Mech. 67, 561). In flight that is negligible; for a hovering rocket
in still air it is what makes the gusts change at all.

Waves shorter than 1 m are left out: the flight model applies one wind to the whole vehicle,
which only makes sense for gusts longer than it, and the integrator would have to resolve
them. Crossed obliquely, though, a short wave looks like a longer one, and that share is
given to the shortest waves kept (:func:`_wave_energy`). Spectra along a path are then right
to 3 % down to a wavelength of 3 m and 12 % low at 2 m.
"""

from __future__ import annotations

import numpy as np
import torch
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation
from scipy.special import ndtri
from torch import Tensor, nn
from torch.nn.functional import linear

from ..core.params import EpisodeParams
from ..spec.environment import EnvironmentSpec
from .wind import mean_wind

_FT = 0.3048
_WAVES = 256
_RANK = 8               # singular vectors kept for the height dependence
_REALISATIONS = 16384
_SHORTEST_WAVE = 1.0    # m
_EDGE_WAVES = 8         # shortest waves, which stand in for everything shorter
_SHIFT = 5000.0         # m, half-width of the random displacement between realisations
_DRIFT_HEIGHT = 4.0     # m, the pattern is carried at the mean wind of this height

# MIL-F-8785C section 3.7.2.1: isotropic scale length above 2000 ft.
_HIGH_ALTITUDE_LENGTH = {"dryden": 1750 * _FT, "von_karman": 2500 * _FT}
# MIL-F-8785C figure 7, exceedance probability 1e-2 ("light"), ft and ft/s, as tabulated in
# JSBSim's FGWinds.cpp. Only its shape is used, to fade turbulence out through the
# troposphere: the user's intensity is a surface measurement and says nothing about 10 km.
_FIGURE_7_HEIGHT = np.array([1750.0, 3750.0, 7500.0, 15000.0, 25000.0, 35000.0, 45000.0]) * _FT
_FIGURE_7_SIGMA = np.array([6.9, 7.4, 6.7, 4.6, 2.7, 0.4, 0.0])


def scale_lengths(model: str, height: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Horizontal and vertical scale length, m, at ``height`` metres above ground.

    MIL-F-8785C figure 10: ``Lw = h`` and ``Lu = Lv = h / (0.177 + 0.000823 h)^1.2`` with h
    in feet from 10 to 1000, constant above 2000 and linear in between. MIL-HDBK-1797
    writes the transverse lengths as half of these and compensates in its spectra.
    """
    height = np.asarray(height, float)
    feet = np.clip(height / _FT, 10.0, 1000.0)
    blend = np.clip(height / _FT / 1000.0 - 1.0, 0.0, 1.0)
    top = _HIGH_ALTITUDE_LENGTH[model]
    horizontal, vertical = feet / (0.177 + 0.000823 * feet) ** 1.2 * _FT, feet * _FT
    return horizontal + blend * (top - horizontal), vertical + blend * (top - vertical)


def relative_intensity(height: np.ndarray, reference_height: float) -> tuple[np.ndarray, np.ndarray]:
    """Horizontal and vertical standard deviation over the horizontal one at ``reference_height``.

    MIL-F-8785C figure 11: ``sigma_w`` constant and ``sigma_u = sigma_v = sigma_w /
    (0.177 + 0.000823 h)^0.4`` up to 1000 ft (h in feet), isotropic above. The standard's own
    level, ``sigma_w`` = 0.1 of the wind at 20 ft, is an along-wind intensity of 0.19 there.
    """
    height = np.asarray(height, float)
    ratio = lambda h: (0.177 + 0.000823 * np.clip(h / _FT, 10.0, 1000.0)) ** -0.4  # noqa: E731
    curve = lambda h: np.interp(h, _FIGURE_7_HEIGHT, _FIGURE_7_SIGMA)  # noqa: E731
    fade = np.where(height > 2000 * _FT, curve(height) / curve(2000 * _FT), 1.0)
    vertical = fade / ratio(reference_height)
    return vertical * ratio(height), vertical


def energy_spectrum(model: str, k: np.ndarray, length: np.ndarray) -> np.ndarray:
    """``E(k)`` for unit variance per component, so its integral is 3/2.

    Follows from the longitudinal spectrum ``Phi_u`` of MIL-F-8785C through the relation for
    isotropic turbulence ``E = k^3/2 d/dk (1/k dPhi_u/dk)`` (Pope, Turbulent Flows, 6.5).
    """
    x = k * length
    if model == "dryden":
        return 8 * length / np.pi * x**4 / (1 + x**2) ** 3
    y = 1.339 * x
    return 55 * length / (9 * np.pi) * y**4 / (1 + y**2) ** (17 / 6)


class FrozenTurbulence(nn.Module):
    """Gust velocity as a deterministic function of position, time and seed.

    ``height_factors`` gives the columns to append to the altitude table; the interpolated
    row comes back in as the first argument of ``forward``.
    """

    columns = 2 * _RANK

    def __init__(self, spec: EnvironmentSpec):
        super().__init__()
        self.model, self.reference_height = spec.turbulence.model, spec.wind.reference_height
        self.intensity, self.fixed_sigma = spec.turbulence.intensity, spec.turbulence.sigma
        rng = np.random.default_rng(spec.turbulence.seed)
        k, dk, direction, polarization, sweep = _wave_set(self.model, rng)

        # Amplitude of every wave for a range of scale lengths, factored into length x wave.
        shortest, longest = 10 * _FT, _HIGH_ALTITUDE_LENGTH[self.model]
        lengths = np.geomspace(0.99 * shortest, 1.01 * longest, 200)
        amplitude = 2 * np.sqrt(_wave_energy(self.model, k, dk, lengths[:, None]))
        left, singular, right = np.linalg.svd(amplitude, full_matrices=False)
        self._by_length = CubicSpline(np.log(lengths), left[:, :_RANK] * singular[:_RANK])
        # One rigid motion per realisation: three rows of rotation, one of displacement.
        rotation = Rotation.from_quat(rng.normal(size=(_REALISATIONS, 4))).as_matrix()
        shift = rng.uniform(-_SHIFT, _SHIFT, (_REALISATIONS, 1, 3))

        buffer = lambda a: torch.as_tensor(a, dtype=torch.float64)  # noqa: E731
        # Everything about the waves is stored wave by wave along the last dimension, which is how processors like to read it.
        self.register_buffer("wave", buffer(k * np.vstack([direction.T, sweep])))
        self.register_buffer("phase", buffer(rng.uniform(0, 2 * np.pi, _WAVES)))
        self.register_buffer("modes", buffer(right[:_RANK]))
        self.register_buffer("polarization", buffer(polarization.T))
        self.register_buffer("motion", buffer(np.concatenate([rotation, shift], axis=1)))
        self.register_buffer("wind_reference", buffer(mean_wind(spec, self.reference_height)))
        self.register_buffer("wind_drift", buffer(mean_wind(spec, _DRIFT_HEIGHT)))

    def height_factors(self, height: np.ndarray) -> np.ndarray:
        """(N, columns): how strongly each singular vector enters the horizontal gusts, then the vertical ones."""
        return np.column_stack([
            sigma[:, None] * self._by_length(np.log(length))
            for sigma, length in zip(relative_intensity(height, self.reference_height), scale_lengths(self.model, height))
        ])

    def sigma(self, ep: EpisodeParams) -> Tensor:
        """Standard deviation of the horizontal gusts at the reference height, (B, 1) m/s.

        Intensity is relative to the episode's own mean wind, so a randomized wind brings
        turbulence in proportion. A ``sigma`` given in the spec does not depend on wind.
        """
        if self.fixed_sigma is not None:
            return self.fixed_sigma * ep.turbulence_scale
        mean = self.wind_reference * ep.wind_scale + ep.wind_offset
        return self.intensity * ep.turbulence_scale * torch.linalg.vector_norm(mean[:, :2], dim=-1, keepdim=True)

    def forward(self, factors: Tensor, t: Tensor, pos_w: Tensor, ep: EpisodeParams) -> Tensor:
        """Gust velocity (B, 3), m/s, for interpolated ``height_factors`` (B, columns)."""
        sigma = self.sigma(ep)
        drift = self.wind_drift * ep.wind_scale + ep.wind_offset
        # The seed is a label for a realisation, not a quantity: no gradient flows to it.
        i = (ep.gust_seed.reshape(-1) * _REALISATIONS).long().remainder(_REALISATIONS)
        rotation, shift = self.motion[i].split((3, 1), dim=1)
        # Row vectors: x @ R is the position seen from the turned pattern, u @ R^T turns back.
        # The random sweeping of the waves enters as a fourth coordinate, sigma t.
        local = torch.baddbmm(shift, (pos_w - drift * t).unsqueeze(1), rotation).squeeze(1)
        phase = torch.addmm(self.phase, torch.cat([local, sigma * t], dim=-1), self.wave)
        waves = factors.view(-1, 2, _RANK) @ self.modes * phase.cos().unsqueeze(1)
        horizontal, vertical = (linear(waves, self.polarization) @ rotation.mT).unbind(1)
        return sigma * torch.cat([horizontal[:, :2], vertical[:, 2:]], dim=-1)


def _wave_energy(model: str, k: np.ndarray, dk: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    """Energy ``E dk`` carried by each wave, (N, waves) for scale lengths (N, 1).

    A path sees ``Phi_u(w) = integral_w^inf E/k (1 - w^2/k^2) dk`` (Pope, 6.5). Cutting the
    integral off at the shortest wave loses ``integral E/k dk`` over the rest, for w well
    below the limit. Adding the same integral to the last few waves restores it.
    """
    energy = energy_spectrum(model, k, lengths) * dk
    edges = np.geomspace(1.0, 1000.0, 200) * 2 * np.pi / _SHORTEST_WAVE
    middle = np.sqrt(edges[1:] * edges[:-1])
    lost = (energy_spectrum(model, middle, lengths) * np.diff(edges) / middle).sum(axis=-1, keepdims=True)
    energy[:, -_EDGE_WAVES:] += lost * k[-_EDGE_WAVES:] / _EDGE_WAVES
    return energy


def _wave_set(model: str, rng: np.random.Generator) -> tuple[np.ndarray, ...]:
    """Wave numbers, their bin widths, unit directions, unit polarizations and sweep factors.

    Wave numbers are evenly spaced in the logarithm. Direction, polarization and sweep come
    from an additive-recurrence sequence, which spreads the waves of any narrow band evenly
    over the sphere where independent random numbers would leave gaps and clusters.
    """
    edges = np.geomspace(0.25 / _HIGH_ALTITUDE_LENGTH[model], 2 * np.pi / _SHORTEST_WAVE, _WAVES + 1)
    q = _low_discrepancy(_WAVES, 4, rng)
    z, azimuth, twist = 2 * q[:, 0] - 1, 2 * np.pi * q[:, 1], 2 * np.pi * q[:, 2]
    r, zero = np.sqrt(1 - z**2), np.zeros(_WAVES)
    direction = np.stack([r * np.cos(azimuth), r * np.sin(azimuth), z], axis=-1)
    across = np.stack([-np.sin(azimuth), np.cos(azimuth), zero], axis=-1)
    polarization = np.cos(twist)[:, None] * across + np.sin(twist)[:, None] * np.cross(direction, across)
    return np.sqrt(edges[1:] * edges[:-1]), np.diff(edges), direction, polarization, ndtri(q[:, 3])


def _low_discrepancy(n: int, dims: int, rng: np.random.Generator) -> np.ndarray:
    """(n, dims) points in the open unit cube: Roberts' R-sequence with a random offset."""
    root = 2.0
    for _ in range(60):  # fixed point of g^(d+1) = g + 1, the generalized golden ratio
        root = (1 + root) ** (1 / (dims + 1))
    points = (rng.random(dims) + np.arange(n)[:, None] * root ** -np.arange(1.0, dims + 1)) % 1.0
    return np.clip(points, 1e-9, 1 - 1e-9)
