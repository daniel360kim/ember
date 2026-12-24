# Roadmap

Features that would make Ember better, in the order in which I would build them, judged by what they do for a
thrust-vectored model rocket that is to fly once and come back in one piece. Effort: **S** some days, **M** one to three weeks,
**L** more than that. Each builds on something that is already there.

## First: get the real rocket into the simulator

Every number about Atlas is a placeholder today, and no controller is better than the numbers it was designed for. This
group is worth more than all the others together.

| Feature | Why | Builds on | Effort |
| --- | --- | --- | --- |
| **Measure your rocket**, step by step | A kitchen scale, a balance edge and two strings give mass, balance point and inertia: hang it from the strings, time ten swings, type in the numbers. The page says how large the error of each may be and writes the `measured:` block. | `measured:` in the vehicle file, uncertainties in every batch | S |
| **Static firing** | Drop in the log of a load cell: offset and drift are removed, the burn is found, and out come a thrust curve and its spread. With a side load cell also how far the nozzle is off. | motor files, `sysid` | S |
| **Servo test** | Command steps and sweeps, film the nozzle or read a potentiometer, and get delay, lag, speed limit and free play as numbers for the simulator. These four decide which gains are too much. | gimbal model, `ember calibrate` | S to M |
| **Motor search** | "Which motor gets it to 100 m, leaves the rod fast enough and holds thrust over weight above 1.5?" with the catalogue of ThrustCurve.org, and all of them flown side by side. | ThrustCurve client, native flights | S |

## Second: know before you fly

| Feature | Why | Builds on | Effort |
| --- | --- | --- | --- |
| **What if something breaks** | A stuck servo, a gyro that drops out, a late or weak motor, a parachute that stays in: what does the rocket do, what does the firmware make of it, and how high is the risk to people? Failures as entries of a mission. | events, firmware in the loop, batches | M |
| **Search for the worst case** | Random flights hardly ever meet the one combination that kills the rocket. Gradients or an evolution strategy go looking for it, and show the smallest deviation that is fatal. | differentiable plant, CMA-ES | S to M |
| **Rare events** | To say "one in ten thousand" one need not fly ten thousand times: importance sampling along the directions that matter. | the item above, batches | M |
| **Hardware in the loop** | The real board on USB gets simulated sensor data and answers with servo commands. It finds what no simulation of the code finds: timing, wiring, a wrong axis. Needs a small addition to the firmware. | firmware in the loop, `deploy` | M |
| **Flight day** | Forecast for the field and the hour, landing ellipse on a map with its boundaries, largest wind that is still fine, and go or no-go with the reason. A checklist that fits the rocket. | forecast import, landing map | M |
| **Strength** | Bending moment along the body at the worst moment, load on joints and rod, flutter speed of the fins, with a margin for each. | loads along the body, materials | M |

## Third: learn from every flight

| Feature | Why | Builds on | Effort |
| --- | --- | --- | --- |
| **Flight report** | Drop in the log and get what was predicted, what happened, what explains the difference, and what to change. | `ember calibrate`, replay | M |
| **Better with each flight** | Spreads are guesses today. After three flights they can be estimated: how much do motors, wind and assembly really vary? The next prediction uses it. | the item above | M |
| **Replay over the video** | The simulated and the logged rocket next to the film from the ground, in step. | replay, logs | M |

## Fourth: fly smarter

| Feature | Why | Builds on | Effort |
| --- | --- | --- | --- |
| **Landing on a motor** | The task exists, and so far nothing lands reliably. A solid motor cannot be throttled, so the height of ignition has to be right within a hand's breadth, or the rocket has to waste thrust by weaving. | landing task, SHAC | L |
| **Policies that adapt** | A network that finds out in the first tenths of a second how strong the motor and how heavy the rocket is, and steers accordingly. Trained with everything known, flown with what the sensors see. | randomised training, recurrent networks | M |
| **Roll control** | Today roll is left alone, and it mixes the two axes of the gimbal. Vanes in the exhaust, small fins or a reaction wheel, with a controller for them. | reaction wheel, extra plant inputs | M |
| **Your own controller** | A Python or C++ file with one function, dropped into a folder, flies, is compared and tuned like the built-in ones. | controller interface | S |
| **Guarantees** | For which deviations is the loop proven to hold, instead of tested on some hundred flights? Reachability for the linear loop, bounds for the network. | stability analysis | L |

## Fifth: more rockets, more people

| Feature | Why | Builds on | Effort |
| --- | --- | --- | --- |
| **Boosters at the side and pods** | The one thing in OpenRocket's example rockets that Ember cannot import. | staging, clusters | M |
| **Parts to print** | Gimbal mount, fins and nose of the design as STEP and 3MF, with the mass of the printed part flowing back into the rocket. | CAD kernel, parametric parts | M |
| **Training elsewhere** | Start a run on a computer with a graphics card and watch it in the same window. | runs are folders, jobs are commands | M |
| **A page for each design study** | Compare versions of a rocket like versions of a text: what changed, and what did it do to stability, height and landing? | runs, comparison of settings | M |
| **Benchmarks on every change** | A fixed set of flights and trainings that runs with each commit, so that nobody makes the simulator slower or less accurate without noticing. | validation campaign, tests | S |
