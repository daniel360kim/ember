"""Policies of every kind for the Atlas, untrained but lively."""

from __future__ import annotations

import functools
from pathlib import Path

import pytest
import torch

from ember_sim.control.guidance import build_guidance
from ember_sim.control.guidance_base import Guidance
from ember_sim.deploy.cpp import CppSource, Surroundings, write_cpp
from ember_sim.deploy.firmware import find_firmware
from ember_sim.deploy.native import find_compiler
from ember_sim.io.v1_yaml import load_vehicle
from ember_sim.learn.observations import FEATURES, MOUNT_FEATURES
from ember_sim.learn.policy import ActorNet, PolicyController, build_interface, vehicle_facts
from ember_sim.sim.vehicle import Vehicle, compile_vehicle
from ember_sim.spec import AttitudeKnot, GuidanceSpec, IndiSpec, LaunchSpec, LqrSpec, PidSpec, PolicyNetSpec, VehicleSpec

F64 = torch.float64
DT = 0.01               # s
CONFIGS = Path(__file__).resolve().parents[2] / "configs"
START, PAD = 0.4, 0.385     # s and m, see deploy.cpp.Surroundings

FIRMWARE = find_firmware()
needs_compiler = pytest.mark.skipif(find_compiler() is None, reason="needs a C++ compiler")

#: What the flight computer can measure.
MEASURED = [name for name in FEATURES if name not in ("velocity", "position", *MOUNT_FEATURES)]

#: Between them they use every network, activation, action, base controller, observation and guidance there is C++ for.
KINDS: dict[str, tuple[PolicyNetSpec, str]] = {
    "gru-rate": (PolicyNetSpec(type="gru", hidden=[12, 8], history=3, observations=MEASURED, action="gimbal_rate"), "vertical"),
    "relu-torque": (PolicyNetSpec(hidden=[16], activation="relu", action="torque"), "launch_attitude"),
    "linear-pid": (PolicyNetSpec(type="linear", action="residual", residual_base=PidSpec(schedule="authority"),
                                 observations=["attitude_error", "attitude_integral", "burn_fraction"]), "vertical"),
    "elu-lqr": (PolicyNetSpec(hidden=[16, 8], activation="elu", action="residual", residual_base=LqrSpec(), history=2), "attitude_profile"),
    "tanh-indi": (PolicyNetSpec(hidden=[8], action="residual", residual_base=IndiSpec(), observations=["body_rate", "reference_rate"]), "attitude_profile"),
}


def atlas_spec() -> VehicleSpec:
    return load_vehicle(CONFIGS / "vehicles" / "atlas.yaml")


@functools.cache
def atlas() -> Vehicle:
    return compile_vehicle(atlas_spec(), launch=LaunchSpec(mode="pad"))


def guidance(kind: str) -> Guidance:
    knots = [AttitudeKnot(time=0.5), AttitudeKnot(time=1.5, tilt_deg=6, azimuth_deg=70), AttitudeKnot(time=3.0, tilt_deg=10, azimuth_deg=100)]
    return build_guidance(GuidanceSpec(type=kind, profile=knots if kind == "attitude_profile" else [])).double()


def policy_of(spec: PolicyNetSpec, *, dt: float = DT, seed: int = 0) -> PolicyController:
    """A random network whose commands are not negligible."""
    torch.manual_seed(seed)
    interface = build_interface(spec, vehicle_facts(atlas(), dt=dt), atlas())
    actor = ActorNet(spec, interface.obs_dim, interface.act_dim)
    with torch.no_grad():
        actor.head.weight.mul_(60.0)
    return PolicyController(actor, interface).double()


def exported(kind: str, class_name: str = "PolicyController") -> tuple[PolicyController, Guidance, CppSource]:
    spec, follow = KINDS[kind]
    policy, course = policy_of(spec), guidance(follow)
    return policy, course, write_cpp(policy, Surroundings(course, START, PAD), class_name=class_name, about=[("Policy", kind), ("Checked", "in a test " * 12)])


def steady_hand(gain: float = 0.8, damping: float = 0.15) -> PolicyController:
    """A linear policy that is a PD controller for small angles: nozzle angle per tilt, and per body rate in s.

    A nozzle angle dy turns the rocket about body x, dx about -y.
    """
    policy = policy_of(PolicyNetSpec(type="linear", observations=["attitude_error", "body_rate"]))
    limit, scales = policy.interface.facts.gimbal_limit, policy.interface.observer.scales
    pick = [[0.0, -gain, 0.0, damping, 0.0], [gain, 0.0, -damping, 0.0, 0.0]]      # dx and dy by error x, y and rate x, y, z
    with torch.no_grad():
        policy.actor.head.weight.copy_(torch.tensor(pick, dtype=F64) * torch.tensor(list(scales.values()), dtype=F64) / limit)
    return policy
