"""Incremental nonlinear dynamic inversion of the body rates, with an attitude loop around it.

The gyro shows what angular acceleration the rocket has right now, whatever the reasons. To get a
wanted one, turn the nozzle from where it is by the difference over the angular acceleration that
a radian of nozzle angle buys:

    command = deflection + (wanted - measured acceleration) / effectiveness

Aerodynamic moments, offsets of thrust or mass and even an unstable airframe need no model, because
they are in the measurement. What must be known is the effectiveness, thrust times lever arm over
inertia, and that comes from the nominal burn.

Differentiated gyro readings are noisy and need a filter. The deflection then has to be as late as
the acceleration, or the difference compares two different moments; so both are averages over the
same tick and pass through the same filter (Smeur, Chu and de Croon, "Adaptive Incremental Nonlinear
Dynamic Inversion for Attitude Control of Micro Air Vehicles", J. Guidance, Control, and Dynamics
39(3), 2016). The deflection itself is worked out by a :class:`~ember_sim.control.linearize.ServoObserver`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import scipy.signal
import torch
from torch import Tensor

from ..core.interp import Table1D
from ..spec.control import IndiSpec
from .base import Controller, NavState, Reference
from .linearize import ServoObserver, burn_model, nozzle_delay
from .pid import nozzle_for, tilt_vector

if TYPE_CHECKING:
    from ..sim.vehicle import Vehicle

_KNOTS = 40             # points of the effectiveness schedule
_WEAKEST = 0.25         # least effectiveness that is inverted, as a fraction of its average over the burn


class IndiController(Controller):
    """The memory is (body rate and deflection one tick ago, 1 once running, filter, observer).

    Deflections are kept as the nozzle angles that turn the rocket about body x and y.
    """

    def __init__(self, effectiveness: Table1D, observer: ServoObserver, *, attitude_bandwidth: float, rate_bandwidth: float, filter_hz: float,
                 dt: float, channels: int = 2):
        """
        Args:
            effectiveness: (N, 2) angular acceleration about body x and y per radian of nozzle
                angle, rad/s^2, against time in s.
            attitude_bandwidth, rate_bandwidth: rad/s.
            filter_hz: cut-off of the second-order Butterworth filter.
        """
        super().__init__()
        if not 0.0 < filter_hz < 0.5 / dt:
            raise ValueError(f"the INDI filter at {filter_hz:g} Hz must stay below half the control rate, {0.5 / dt:g} Hz")
        self.dt, self.channels, self.effectiveness, self.observer = dt, channels, effectiveness, observer
        self.attitude_bandwidth, self.rate_bandwidth = attitude_bandwidth, rate_bandwidth
        b, a = scipy.signal.butter(2, filter_hz, fs=1.0 / dt)
        self.register_buffer("numerator", torch.as_tensor(b))
        self.register_buffer("denominator", torch.as_tensor(a[1:]))
        self.memory_size = 5 + 8 + observer.memory_size

    @classmethod
    def from_spec(cls, spec: IndiSpec, vehicle: "Vehicle", *, dt: float) -> "IndiController":
        model = burn_model(vehicle, _KNOTS)
        authority = model.authority()
        effectiveness = Table1D(model.time, np.maximum(authority, _WEAKEST * authority.mean(axis=0)))
        observer = ServoObserver(model, vehicle.gimbal, dt=dt, delay=nozzle_delay(vehicle))
        return cls(effectiveness, observer, attitude_bandwidth=spec.attitude_bandwidth, rate_bandwidth=spec.rate_bandwidth,
                   filter_hz=spec.filter_hz, dt=dt, channels=vehicle.plant.controls.dim)

    def forward(self, nav: NavState, ref: Reference, memory: Tensor) -> tuple[Tensor, Tensor]:
        before, running, state, servo = memory.split([4, 1, 8, self.observer.memory_size], dim=-1)
        rate = nav.omega[:, :2]
        now = torch.cat([rate, servo[:, 1:2], -servo[:, 0:1]], dim=-1)
        # Mean angular acceleration and mean deflection over the last tick.
        change, mean = running * (now - before) / self.dt, 0.5 * (now + before)
        filtered, state = self._filter(torch.cat([change[:, :2], mean[:, 2:]], dim=-1), state)
        acceleration, deflection = filtered.split(2, dim=-1)

        wanted_rate = ref.omega[:, :2] - self.attitude_bandwidth * tilt_vector(nav, ref)
        wanted = self.rate_bandwidth * (wanted_rate - rate)
        command = nozzle_for(deflection + (wanted - acceleration) / self.effectiveness(nav.time), self.channels)
        return command, torch.cat([now, torch.ones_like(running), state, self.observer(command[:, :2], servo)], dim=-1)

    def _filter(self, signal: Tensor, state: Tensor) -> tuple[Tensor, Tensor]:
        """One step of the low-pass (transposed direct form II) on four signals at once."""
        first, second = state.split(4, dim=-1)
        b, a = self.numerator, self.denominator
        out = b[0] * signal + first
        return out, torch.cat([b[1] * signal - a[0] * out + second, b[2] * signal - a[1] * out], dim=-1)
