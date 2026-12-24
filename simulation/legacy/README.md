# Ember — Simulation, version 1

> The first simulator, kept as it was. [Version 2](../README.md) replaces it; `tests/test_v1_parity.py` holds
> the new physics against this one. Paths below are relative to this folder.

Differentiable PyTorch rocket simulator. Trains a neural attitude-control
policy end-to-end via gradient descent *through* the physics (not RL),
targeting deployment to a Teensy-class flight computer driving a 2-axis
thrust-vector-control (TVC) gimbal on a real model rocket.

For the full project overview and the motivation behind differentiable
simulation, see the [top-level README](../../README.md).

## Installation

Requires Python 3.10+.

```bash
git clone https://github.com/daniel360kim/ember.git
cd ember/simulation/legacy
pip install -e .
```

This installs `torch`, `numpy`, `matplotlib`, and `pyyaml` (per
`pyproject.toml`) and puts `src/` on the import path (via
`pythonpath = ["src"]` for pytest and the editable install for everything
else), so `from vehicle.atlas_v1 import Atlas`-style imports resolve.

## Running

### Train the neural controller (differentiable simulation)

```bash
PYTHONPATH=src python src/runners/train_runner.py
```

Builds the `Atlas` vehicle from `configs/vehicles/atlas.yaml`, rolls it out
under the MLP policy from a slightly tilted initial attitude, computes an
attitude + angular-rate loss over the boost phase, and backpropagates
through the entire RK4 rollout to update the network weights with Adam.
Runs 100 epochs and plots the orientation / gimbal histories at the first,
middle, and last epoch.

### Tests

```bash
pytest                 # all tests
pytest tests/vehicle/  # physics component & dynamics unit tests
pytest tests/runners/  # environment & rollout integration tests
```

The suite includes explicit gradient-flow checks (through the integrators,
the rigid-body core, and the full vehicle dynamics) to catch any change
that silently breaks backpropagation before it reaches a training run.

## How it works

The whole physics path is `torch.Tensor` operations, so a rollout is a
single differentiable graph from the initial state to the final trajectory:

- **`RocketEnv`** (`src/runners/rocket_env.py`) — a batched, Gym-like
  environment that steps the vehicle dynamics with RK4 and handles
  termination (burnout, ground impact, excessive tilt).
- **`EpisodeManager`** (`src/runners/episode_manager.py`) — runs a policy in
  the loop, stepping the policy every `policy_dt` and the physics every
  `dt`, and records the (differentiable) trajectory.
- **`TrainRunner`** (`src/runners/train_runner.py`) — the differentiable
  training loop: roll out, compute the trajectory loss, `loss.backward()`,
  optimizer step.

Design choices that keep the autograd graph intact and stable:

- RK4 chains four differentiable `dynamics` evaluations per step.
- Quaternion normalization is done out-of-place (no in-place writes).
- Piecewise dynamics (e.g. the F15 thrust curve) use `torch.where`, not
  Python branches.
- Singular operations (e.g. `arccos` for angle of attack) clamp their
  inputs to avoid infinite gradients.

## State vector

15-dimensional, batched (`src/vehicle/state.py`):

| State            | Indices | Description                                     |
| ---------------- | :-----: | ----------------------------------------------- |
| Position         | `0:3`   | World-frame position (Z up)                     |
| Orientation      | `3:7`   | Attitude quaternion, scalar-last `[x, y, z, w]` |
| Velocity         | `7:10`  | World-frame linear velocity                     |
| Angular velocity | `10:13` | Body-frame angular rates                        |
| Gimbal angle     | `13:15` | 2-axis TVC deflections `(δx, δy)`               |

## Project structure

```
simulation/
├── configs/
│   └── vehicles/atlas.yaml     # declarative vehicle definition
├── src/
│   ├── vehicle/                # 6-DOF physics
│   │   ├── atlas_v1.py         # concrete rocket: assembles full dynamics
│   │   ├── base_vehicle.py     # vehicle interface + quaternion projection
│   │   ├── rigid_body.py       # Newton–Euler derivative core
│   │   ├── mass_properties.py  # time-varying mass / CG / inertia
│   │   ├── integrators.py      # euler_step, rk4_step (differentiable)
│   │   ├── state.py            # 15-D state-vector layout
│   │   └── components/
│   │       ├── motor.py            # F15 thrust curve + burn mass/MMOI
│   │       ├── cartesian_gimbal.py # 2-axis TVC actuator (first-order lag)
│   │       └── aero.py             # drag, normal force, pitch damping
│   ├── policy/
│   │   ├── mlp.py              # neural attitude controller
│   │   └── pid.py              # classical baseline
│   ├── runners/
│   │   ├── rocket_env.py       # batched physics environment
│   │   ├── episode_manager.py  # policy-in-the-loop rollout engine
│   │   └── train_runner.py     # differentiable training entry point
│   └── utils/math.py           # quaternion algebra & kinematics
├── tests/                      # unit + integration + gradient-flow tests
└── pyproject.toml
```

## Configuration

The vehicle is fully specified in `configs/vehicles/atlas.yaml`: dry mass,
F15 motor (total impulse, burn time), geometry, aerodynamic coefficients,
CG/CP locations, and gimbal angle limits / servo time constant — so the
rocket is described by data, not code.

## Roadmap

- Config-driven task/training layers (env + hyperparameter YAML).
- Domain randomization (thrust, mass, servo lag, drag) for sim-to-real.
- Loss masking past episode termination.
- Experiment logging, checkpointing, and a dedicated eval runner.
- Export of the trained policy to the flight computer in `../../hardware/`.
```