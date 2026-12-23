"""From a :data:`~ember_sim.spec.control.ControllerSpec` to a controller that can fly."""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import TYPE_CHECKING

from ..spec.control import ControllerSpec, PolicySpec
from .base import Controller, ZeroController

if TYPE_CHECKING:
    from ..sim.vehicle import Vehicle

#: Type of the specification -> where its controller lives. Each class has a constructor
#: ``from_spec(spec, vehicle, *, dt)``. Modules are loaded when asked for, because some need a
#: compiler or pull in the training code.
CONTROLLERS = {
    "pid": ("ember_sim.control.pid", "PidController"),
    "lqr": ("ember_sim.control.lqr", "LqrController"),
    "indi": ("ember_sim.control.indi", "IndiController"),
    "mpc": ("ember_sim.control.mpc", "MpcController"),
    "mppi": ("ember_sim.control.mppi", "MppiController"),
    "firmware": ("ember_sim.deploy.firmware", "FirmwareController"),
}


def build_controller(spec: ControllerSpec, vehicle: "Vehicle", *, dt: float, base_dir: str | Path | None = None) -> Controller:
    """Design or load the controller that ``spec`` describes, for one vehicle.

    Args:
        dt: control period, s.
        base_dir: folder that a relative checkpoint path starts from.

    The result has the precision and the device of the vehicle's plant.
    """
    if spec.type == "none":
        controller = ZeroController(vehicle.plant.controls.dim)
        controller.dt = dt
    elif spec.type == "policy":
        controller = _policy(spec, vehicle, dt, base_dir)
    else:
        controller = _load(*CONTROLLERS[spec.type]).from_spec(spec, vehicle, dt=dt)
    like = vehicle.plant.mass.air_mass
    return controller.to(like.device, like.dtype)


def _policy(spec: PolicySpec, vehicle: "Vehicle", dt: float, base_dir: str | Path | None) -> Controller:
    """A trained network, from a checkpoint file or from the run that trained it."""
    file = Path(base_dir or ".", spec.checkpoint)
    controller = _load("ember_sim.learn.policy", "load_policy")(file if file.is_file() else spec.checkpoint, vehicle)
    if abs(controller.dt - dt) > 1e-6:
        raise ValueError(f"the policy {spec.checkpoint} was trained at {1 / controller.dt:.4g} Hz, but the flight computer of "
                         f"{vehicle.spec.name!r} runs at {1 / dt:.4g} Hz; set avionics.control_rate to the rate it was trained at")
    return controller


def _load(module: str, name: str):
    try:
        return getattr(importlib.import_module(module), name)
    except ModuleNotFoundError as e:
        if e.name != module:
            raise  # the module is there and says itself what it misses
        raise NotImplementedError(f"this installation has no {module}, which provides {name}; choose another controller type") from None
