"""The new engine against the v1 prototype, with everything v1 did not model switched off.

Aerodynamics are left out on both sides: v1's were wrong for a finless rocket (centre of
pressure behind the CG, pitch damping of the wrong sign). What remains, thrust curve, changing
mass and inertia, rigid-body rotation, gimbal lag and thrust vectoring, must agree, so any
other difference between the two is physics that was added on purpose.
"""

import contextlib
import math
import sys

import numpy as np
import torch

from ember_sim.core.integrate import rk4_step
from ember_sim.core.params import EpisodeParams
from ember_sim.core.state import S
from ember_sim.io.v1_yaml import load_v1
from ember_sim.propulsion import resolve_motor
from ember_sim.sim.vehicle import compile_vehicle
from ember_sim.spec import EnvironmentSpec, PhysicsOptions, ThrustCurve

F64 = torch.float64


@contextlib.contextmanager
def v1_modules(root):
    """v1 uses top-level package names such as ``utils``; keep them out of everyone else's way."""
    before = set(sys.modules)
    sys.path.insert(0, str(root / "legacy" / "src"))
    try:
        yield
    finally:
        sys.path.remove(str(root / "legacy" / "src"))
        for name in set(sys.modules) - before:
            if name.split(".")[0] in ("vehicle", "utils", "policy", "runners"):
                del sys.modules[name]


def start(tilt=(0.06, -0.04), rate=(0.3, -0.2, 0.5), gimbal=(math.radians(2.0), 0.0)):
    x = torch.zeros(15, dtype=F64)
    half = 0.5 * torch.tensor([*tilt, 0.0], dtype=F64)
    x[3:6], x[6] = torch.sin(half), torch.sqrt(1 - torch.sin(half).square().sum())
    x[2], x[9] = 50.0, 5.0
    x[10:13], x[13:15] = torch.tensor(rate, dtype=F64), torch.tensor(gimbal, dtype=F64)
    return x


def fly_v1(root, x0, t_end, dt):
    with v1_modules(root):
        from vehicle.atlas_v1 import build_vehicle
        from vehicle.config import VehicleConfig
        from vehicle.domain_randomization import EpisodePerturbation
        from vehicle.integrators import rk4_step as v1_step

        rocket = build_vehicle(VehicleConfig.from_yaml(str(root / "legacy" / "configs" / "vehicles" / "atlas.yaml")))
        still_air = EpisodePerturbation.identity(1)
        still_air.aero_density_scale = torch.zeros(1, 1)
        rocket.set_perturbation(still_air)
        x, t, u, out = x0.float().unsqueeze(0), torch.zeros(1, 1), torch.zeros(1, 2), []
        for _ in range(round(t_end / dt)):
            x, t = v1_step(rocket.dynamics, x, u, t, dt, project=rocket.project), t + dt
            out.append(x[0].double())
        return torch.stack(out)


def fly_new(root, x0, t_end, dt):
    spec = load_v1(root / "legacy" / "configs" / "vehicles" / "atlas.yaml")
    f15 = resolve_motor("Estes F15")
    mount = spec.stages[0].motors[0]
    # v1 let the grain burn from the core outward over the whole case length.
    mount.motor = ThrustCurve(name="F15 as in v1", time=f15.time.tolist(), thrust=f15.thrust.tolist(), propellant_mass=0.060, total_mass=0.103,
                              diameter=0.029, length=0.114, propellant_diameter=0.023, propellant_length=0.114, burn="core")
    physics = PhysicsOptions(aerodynamics=False, altitude_thrust=False, jet_damping=False, mass_flow_forces=False, gimbal_inertia=False)
    plant = compile_vehicle(spec, EnvironmentSpec(gravity="constant", earth_rotation=False), physics=physics).plant
    ctx = plant.context(EpisodeParams.nominal(1, dtype=F64), ignite=True)
    x, t, u, out = plant.layout.zeros(1, dtype=F64), torch.zeros(1, 1, dtype=F64), torch.zeros(1, 2, dtype=F64), []
    x[0, :15] = x0
    for _ in range(round(t_end / dt)):
        x, t = rk4_step(lambda tt, xx: plant(tt, xx, u, ctx), t, x, dt), t + dt
        out.append(x[0, :15])
    return torch.stack(out)


def test_same_flight_as_v1_when_the_new_physics_is_off(root):
    x0 = start()
    old, new = fly_v1(root, x0, 3.0, 0.01), fly_new(root, x0, 3.0, 0.01)
    travelled = (old[-1, S.POS] - x0[S.POS]).norm()
    assert travelled > 20.0 and (old[-1, S.OMEGA] - x0[S.OMEGA]).norm() > 0.5, "the comparison needs a lively flight"
    np.testing.assert_allclose(new[:, S.POS], old[:, S.POS], atol=0.02)
    np.testing.assert_allclose(new[:, S.VEL], old[:, S.VEL], atol=0.02)
    np.testing.assert_allclose(new[:, S.QUAT], old[:, S.QUAT], atol=5e-4)
    np.testing.assert_allclose(new[:, S.OMEGA], old[:, S.OMEGA], atol=1e-3)
    np.testing.assert_allclose(new[:, S.GIMBAL], old[:, S.GIMBAL], atol=1e-6)
