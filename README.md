# Ember

**A differentiable 6-DOF rocket simulator that trains a neural flight controller by backpropagating through physics.**

Ember is an end-to-end platform for developing thrust-vector-controlled (TVC) model rockets: a fully differentiable PyTorch flight dynamics engine, a neural attitude-control policy trained directly through the simulated physics, and a custom flight computer to fly the learned controller on real hardware.

The core idea is **differentiable simulation** (a.k.a. "diffsim"). Instead of treating the physics engine as an opaque, non-differentiable black box and learning a controller with reinforcement learning, Ember implements the entire 6-DOF rigid-body simulation in PyTorch so that gradients flow *through* every integration step, every aerodynamic force, and every actuator model. The attitude error at the end of a flight can be differentiated all the way back to the neural network's weights, letting the controller be optimized with plain gradient descent — the same way you would train any other neural network.

---

## Project status

Ember is an active work in progress. The current state:

**Working today**

- **Ember Studio**, an application in the browser: design a rocket or import it from CAD or OpenRocket, look at its aerodynamics, fly it once or hundreds of times, compare controllers, and watch policies learn.
- Batched, differentiable 6-DOF physics with sensors, servo and air in the loop, compared with real flights, wind tunnels, OpenRocket and RocketPy in [simulation/docs/validation.md](simulation/docs/validation.md).
- Neural attitude controllers trained end-to-end through the physics, and by reinforcement learning, evolution and imitation for comparison, with domain randomization over motor, mass, servo, aerodynamics, wind and sensors.
- PID, LQR, INDI and predictive control on the same flights, and a search for better gains.
- Export of a trained policy as C++ for the flight computer, and flights in which the firmware's own code steers the simulated rocket.
- A custom Teensy-based flight computer designed in KiCad (`hardware/`) with its firmware (`firmware/`) and ground station (`ground_station/`).

**Still open**

- The rocket in the simulator has placeholder dimensions until the real one is weighed and measured.
- No policy has flown on the real rocket yet.
- [simulation/docs/roadmap.md](simulation/docs/roadmap.md) has more ideas and why they matter.

---

## Why differentiable simulation?

Learning a controller for an unstable, fast, safety-critical system like a TVC rocket is hard. The two conventional options each have a major drawback:

- **Reinforcement learning (RL)** treats the simulator as a black box and estimates gradients from scalar rewards. This works, but it is notoriously *sample-inefficient* — it throws away all the structure of the physics and needs enormous numbers of rollouts to converge.
- **Classical control (PID, LQR)** is sample-free but requires hand-tuning and a linearized model, and it struggles with the strongly time-varying, nonlinear dynamics of a rocket whose mass, center of gravity, and inertia change every millisecond as propellant burns.

Differentiable simulation gets the best of both. Because the physics engine is written in an autodiff framework, the *analytic gradient* of the flight outcome with respect to the controller parameters is available for free. Training becomes a direct optimization problem:

> "Given this rocket, what network weights minimize the attitude error over the boost phase?"

This is dramatically more sample-efficient than RL and far more flexible than classical control, because the exact gradient — not a noisy estimate — points the optimizer in the right direction on every single rollout.

```
                            ┌─────────────────────────────────────────────┐
   setpoint (upright) ─────►│  Neural Policy (MLP)                         │
                            │  attitude error + body rates → gimbal command│
                            └───────────────────┬─────────────────────────┘
                                                │  U (2-axis TVC torque cmd)
                                                ▼
        ┌───────────────────────────────────────────────────────────────┐
        │  Differentiable 6-DOF Physics (PyTorch)                        │
        │  motor thrust · TVC gimbal · aerodynamics · time-varying mass  │
        │  RK4 integration · quaternion attitude kinematics              │
        └───────────────────────────┬───────────────────────────────────┘
                                     │  trajectory X(t)   (fully differentiable)
                                     ▼
                            ┌────────────────────┐
                            │  Attitude-error    │
                            │  loss              │
                            └─────────┬──────────┘
                                      │
     ◄────────────────────────────────┘
        loss.backward(): gradient flows through the ENTIRE rollout,
        through every RK4 step and physics term, back to the MLP weights.
```

---

## How the differentiable simulation works

Everything in the physics path is a `torch.Tensor` operation, so the whole rollout is a single differentiable computation graph. A few deliberate engineering choices keep that graph intact and its gradients well-behaved:

- **Autograd through the integrator.** The RK4 step chains four evaluations of the vehicle dynamics per timestep, and every one is differentiable — the full trajectory is one continuous graph from initial condition to final state.

```python
# simulation/src/ember_sim/core/integrate.py
def rk4_step(f, t, x, dt):
    h = 0.5 * dt
    k1 = f(t, x)
    k2 = f(t + h, x + h * k1)
    k3 = f(t + h, x + h * k2)
    k4 = f(t + dt, x + dt * k3)
    return StateLayout.project(x + (dt / 6.0) * (k1 + 2.0 * (k2 + k3) + k4))
```

- **Out-of-place quaternion normalization.** After each step the attitude quaternion is renormalized by constructing a *new* tensor rather than mutating in place, so backpropagation through the projection is safe (in-place writes are a classic way to silently break an autograd graph).

- **Branch-free physics.** Discontinuous logic — like the end of a thrust curve or the stop of a servo — is written with `torch.where` instead of Python `if` statements, so gradients propagate across every phase of the burn. It also lets Ember record the physics once and compile it to native code, so there is one copy of the equations for training and for flight analysis.

- **Gradient-safe numerics.** Operations that can produce infinite gradients (e.g. `arccos` at `±1` when computing angle of attack) clamp their inputs away from the singularity, keeping training stable.

- **Short windows.** A rocket that falls over by itself magnifies every small error, and gradients with it: over a whole flight they grow until they say more about chance than about the policy. Ember therefore cuts the graph every third of a second and updates the network each time, which takes far fewer flights than one update per flight.

Because the physics is written this way, `cost.backward()` populates gradients on the neural network's parameters through sensors, servo and thousands of chained physics operations, and a standard `Adam` step improves the controller. There is no value network and no policy-gradient estimator — just optimization of a trajectory-level cost. This loop is all it takes to hold 99 of 100 rockets upright, in about a minute on an ordinary processor:

```python
obs, memory = env.reset(), actor.initial_memory(env.num_envs)
for iteration in range(100):
    cost = 0.0
    for _ in range(32):                     # a third of a second of 256 flights
        action, memory = actor(obs, memory)
        step = env.step(action)
        obs, cost = step.obs, cost + step.cost.mean()
    optimizer.zero_grad()
    cost.backward()                         # through sensors, physics and servo, back to the network
    torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
    optimizer.step()
    obs, memory = env.detach(), memory.detach()
```

[simulation/README.md](simulation/README.md#in-python) has the lines around it. Reinforcement learning is there as well, to compare: the same task takes PPO about four times as many flights.

---

## The physics model

Ember simulates a full six-degree-of-freedom rocket with changing mass. The state is batched and starts with these 17 numbers (`simulation/src/ember_sim/core/state.py`):

| State           | Indices | Description                                          |
| --------------- | :-----: | ---------------------------------------------------- |
| Position        | `0:3`   | Centre of mass in the launch-site frame (Z up)       |
| Orientation     | `3:7`   | Attitude quaternion, scalar-last `[x, y, z, w]`      |
| Velocity        | `7:10`  | World-frame linear velocity                          |
| Angular velocity| `10:13` | Body-frame angular rates                             |
| Gimbal angle    | `13:15` | 2-axis TVC deflections `(δx, δy)`                    |
| Gimbal rate     | `15:17` | How fast the nozzle turns                            |

Each timestep, the vehicle sums the physical forces and torques and integrates the equations of motion. The physics is decomposed into independently-testable, composable components:

- **Motor** — thrust curves from a library or from `.eng` and `.rse` files, with mass, balance and inertia that change as the propellant burns, and thrust that depends on the pressure of the air.
- **Cartesian TVC gimbal** — a 2-axis actuator with servo lag, speed limit, free play, delay and the reaction of its swinging mass.
- **Aerodynamics** — a drag build-up and lift distributed along the real shape at any angle of attack, from a crawl to supersonic, with corrections from a panel method, built-in CFD or SU2.
- **Mass properties** — from the parts of the design, from a CAD file, or as measured on the bench.
- **Equations of motion** — momentum balance of an open system, including jet damping and the gyroscopic terms, integrated with RK4 for training and with adaptive steps and exact event times for analysis.
- **Sensors and air** — the noise, bias, delay and rates of the parts on the board, wind, turbulence and gusts.

The entire vehicle is specified declaratively in YAML (`simulation/configs/vehicles/atlas.yaml`) — or drawn in Ember Studio, or imported from CAD or OpenRocket — so a rocket is fully described by data rather than code.

---

## The neural controller

The policy is a small network (`simulation/src/ember_sim/learn/policy.py`) — deliberately kept tiny so that it runs in real time on a microcontroller. It observes the *shortest-path* body-frame attitude error (the x/y components of the error quaternion), the body angular rates, the integral of the error and its own last command, all of which the flight computer has, and outputs a 2-axis gimbal command squashed through `tanh` to respect the actuator's physical limits. Two hidden layers of 64 take about a tenth of a millisecond on the Teensy, by estimate, which is one percent of its time. `ember export` writes it as C++ and checks that the result gives the same commands.

A conventional **PID controller** with the structure of the firmware's, an LQR, an incremental nonlinear dynamic inversion and two predictive controllers fly the same flights for comparison.

---

## Quick start

Requires Python 3.10+.

```bash
git clone https://github.com/daniel360kim/ember.git
cd ember/simulation
pip install -e ".[all]"
ember studio
```

The application opens in the browser. [simulation/README.md](simulation/README.md) says what is in it, and how to do the same from the command line and from Python. A C++ compiler makes flights more than ten times faster; `ember doctor` tells whether one was found.

### Train the neural controller through the physics

```bash
ember train configs/training/atlas_bptt.yaml
```

This flies 256 rockets with different motors, masses, servos and winds side by side, under a network that knows nothing yet, and improves it after every third of a second of flight. In the Studio you can watch them learn.

### Run the test suite

```bash
cd ember/simulation
pytest -m "not slow"
```

The tests hold the physics against exact solutions and independent codes, and check that gradients flow correctly through everything from the integrator to a whole flight.

---

## Repository layout

```
ember/
├── simulation/                     # Simulator, training and Ember Studio (main project)
│   ├── src/ember_sim/              # The package: docs/architecture.md is its map
│   ├── web/                        # The Studio's interface
│   ├── configs/                    # Example rockets, missions, trainings and studies
│   ├── docs/                       # Architecture, validation, roadmap
│   ├── tests/
│   └── legacy/                     # Version 1, which the new physics is tested against
│
├── firmware/flight_computer/       # What runs on the board
├── ground_station/                 # Telemetry and commands
├── hardware/                       # Custom flight computer (KiCad) and CAD
│   └── pcb/flight_computer/        # Teensy-based board: IMU, barometer,
│                                   # servo drivers, pyro channels, power
└── background/                     # Early diffsim prototypes & experiments
```

---

## Hardware

The `hardware/` directory contains the KiCad design for a custom rocket flight computer — a Teensy-class board with an IMU, barometer, servo drivers for the TVC gimbal, pyro channels for recovery, and power management. The long-term goal of Ember is **zero-shot sim-to-real transfer**: train the attitude controller entirely in the differentiable simulator, then deploy the exact learned weights to this board to fly a physical rocket.
