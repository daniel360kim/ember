# Ember simulation

Design a rocket, simulate its flights, teach it to steer itself, and write the result as code for the
flight computer. Ember is a differentiable 6-DOF flight simulator in PyTorch with a control and training
stack on top, and **Ember Studio**, an application in the browser that drives all of it.

It is made for thrust-vectored model rockets, which are unstable and fall over without a controller. It
flies ordinary finned rockets just as well.

## Start

**On Windows, without Python or a command line:** download the installer from the
[releases](https://github.com/daniel360kim/ember/releases), open it, and start *Ember Studio* from the Start menu.

Everywhere else, and to work on Ember itself, with Python 3.10 or newer:

```bash
git clone https://github.com/daniel360kim/ember.git
cd ember/simulation
pip install -e ".[all]"
ember studio
```

The Studio opens in the browser. Everything it does can also be done with commands and with Python, and all
three share the same files.

`pip install -e ".[studio]"` leaves out CAD import, Gymnasium, ONNX, weather files and the mesher.
A C++ compiler (`g++` or `clang++`) is worth having: Ember compiles the physics of each rocket for it, which makes
flights a hundred times faster, and it flies the firmware's own code. `ember doctor` says what is
there and how much faster it makes flights on your computer, what each missing part is good for, and how to get it.

`ember verify` flies cases whose answers are known from theory and compares, in about a minute. Run it once after the
installation: your processor and your compiler have a share in every result.

## What it does

| In the Studio | On the command line | |
| --- | --- | --- |
| **Design** | `ember vehicle`, `ember optimize` | Build a rocket from parts, or start from a STEP or STL file or an OpenRocket design. Mass, balance and stability follow while you edit. A design study searches the dimensions with which it flies highest, or withstands the most wind, and says what each limit costs. |
| **Aero** | `ember aero` | Drag, lift and centre of pressure at any angle, from an engineering model. For more, solve the flow around the actual shape: panel method, two built-in CFD solvers, or SU2. |
| **Fly** | `ember fly` | One flight, replayed in 3D with everything measured on board, or hundreds with everything varied that nobody knows exactly: where do they land, how many are lost, and what is to blame? |
| **Control** | `ember evaluate`, `ember tune` | PID, LQR, INDI, predictive control and trained policies on the same flights. Stability margins through the burn, and a search for better gains. |
| **Train** | `ember train` | Six ways to learn a policy, with up to a thousand rockets in the air at once to watch. |
| **Deploy** | `ember export` | A trained policy as C++ for the flight computer, checked against the original, or as ONNX. And flights in which the firmware decides everything: does it notice the launch, and when does it release the parachute? |
| **Calibrate** | `ember calibrate` | What does a flight say about the rocket? Thrust, drag, gimbal and more from the log of an altimeter or of the flight computer, each with its uncertainty, and what the log cannot tell. What was found goes into the vehicle file. |
| **Runs** | `ember runs` | Every result with the settings that led to it. |

Try these:

```bash
ember fly configs/missions/atlas-hop.yaml
```

```bash
ember fly configs/missions/atlas-monte-carlo.yaml
```

```bash
ember train configs/training/atlas_bptt.yaml
```

```bash
ember evaluate configs/studies/atlas-controllers.yaml
```

```bash
ember calibrate configs/studies/atlas-calibration.yaml
```

```bash
ember optimize configs/studies/sparrow-fins.yaml
```

```bash
ember aero configs/studies/sparrow-flow.yaml
```

`--set` changes any setting without editing the file, for example `--set flights=50`.

> **Atlas is a placeholder.** `configs/vehicles/atlas.yaml` is a plausible rocket, not the measured one. Weigh and
> balance the real rocket and add a `measured:` block before you believe a number about it.

## What is modelled

- **Flight:** six degrees of freedom with changing mass, balance and inertia, jet damping, the swinging mass of the
  gimbal, gravity by latitude and height, Coriolis force, launch rod or pad, staging, clusters, parachutes, landing.
- **Aerodynamics:** drag build-up and distributed lift for any angle of attack and up to Mach 5, damping of turns and roll,
  and corrections from flow solutions.
- **Motor:** thrust curves of 36 motors built in and `.eng` or `.rse` files, thrust that depends on the air pressure, misalignment and
  variation between motors.
- **Steering:** X/Y gimbals, and polar mounts that turn with one servo and tilt with the other; servo lag, speed limit, free play, delay and frame rate, up to the firmware itself, compiled from
  `firmware/flight_computer` and flown in the loop.
- **Sensors:** noise, bias, drift, misalignment, saturation, delay and quantisation of the parts on the board, and the
  estimators that have to live with them.
- **Air:** standard or measured atmospheres, forecasts, wind profiles, turbulence and gusts.

## How far to trust it

[docs/validation.md](docs/validation.md) compares Ember with 16 recorded flights, wind tunnels, OpenRocket and
RocketPy, and says where Ember is worse. In short:

- The flight mechanics agree with both programs. With the same drag curve, the apogee is within 0.6 percent on three of four
  flights.
- The aerodynamics are clearly closer to wind tunnels than OpenRocket's above Mach 1 and at the large angles of attack at
  which a gust catches a slow rocket, and about as good otherwise.
- On ten flights that allow a conclusion, the apogee is 4.8 percent off on average, OpenRocket's 5.5. That is too close to
  call. What limits both is what nobody knew before the launch, such as the impulse of the motor and how smooth the paint was.
- No recorded flight of a thrust-vectored rocket was available, so nothing proves Ember right about the kind of rocket
  it is made for. Your first flight log will be the best test there is.

## In Python

Fly a mission:

```python
from pathlib import Path
from ember_sim.sim.mission import run_mission
from ember_sim.spec import MissionSpec

file = Path("configs/missions/atlas-hop.yaml")
flight = run_mission(MissionSpec.from_yaml(file), base_dir=file.parent).nominal
print(flight.summary["apogee"], "m at", flight.event("apogee").time, "s")
```

Train a policy through the physics. Every step is differentiable, from the command through servo, equations of
motion and sensors to the next observation, so this is all it takes to hold 99 of 100 rockets upright:

```python
import torch
from pathlib import Path
from ember_sim.learn.env import RocketVecEnv
from ember_sim.learn.policy import ActorNet
from ember_sim.studio.configs import load_job

spec = load_job("train", Path("configs/training/atlas_bptt.yaml"))
env = RocketVecEnv(spec)
actor = ActorNet(spec.policy, env.obs_dim, env.act_dim)
optimizer = torch.optim.Adam(actor.parameters(), lr=0.01)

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

Or bring your own algorithm through Gymnasium:

```python
import gymnasium

envs = gymnasium.make_vec("ember_sim.learn.gym_env:Ember/Ascent-v0", num_envs=256, vehicle="configs/vehicles/atlas.yaml")
```

## Find your way

| | |
| --- | --- |
| `configs/` | Example rockets, missions, trainings and studies. Start here. |
| `docs/architecture.md` | Conventions, layers and the contracts between modules. Read it before changing code. |
| `docs/validation.md` | The comparison with real flights, tunnels and other programs |
| `docs/flow-solvers.md` | Which flow solver to use when, what it costs, and how far to trust it |
| `docs/roadmap.md` | What would make sense next, and why |
| `src/ember_sim/` | The package. Every module says at its top what it does and where its formulas come from. |
| `web/` | The Studio's interface (React, TypeScript). Its built version is part of the package, so nobody needs Node to run it. |
| `legacy/` | Version 1, which the new physics is tested against |

## Tests

```bash
pytest -m "not slow"
```

`pytest` alone adds the slow ones, which train policies and solve flows. Tests that compare with OpenRocket need its
`.jar` in `EMBER_OPENROCKET_JAR`, and are skipped without it.
