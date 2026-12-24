# Validation

How far can Ember be trusted, and is it more accurate than OpenRocket? This page compares it with
rockets that flew, with wind tunnels, and with two other simulators: OpenRocket (development version
26.11, commit e91a3a2) and RocketPy 1.14.0. The tables and figures come from
`python -m ember_sim.validation.campaign`. The text around them does not: read it again when a table
has changed.

## Short answer

* **Apogees of stable student rockets: not shown to be better.** On the ten recorded flights that allow
  a conclusion, the apogee that Ember predicts from shape, masses and motor is off by 4.8 percent on
  average, OpenRocket's by 5.5. Ember is closer on six of the ten. With so few flights the 95 percent
  interval of the difference runs from -3.9 to +2.9 percentage points, which includes zero.
* **The inputs set the limit.** What the teams did not know before the launch, mostly the impulse of the
  motor, moves the apogee by 3 to 8 percent. The surface finish, which nobody wrote down, moves it by another
  8 to 11, which is more than the two programs differ. If all rockets had been polished, OpenRocket would be closer.
* **The flight mechanics agree.** With the same drag curve, Ember's apogee is within 0.6 percent of RocketPy's
  on 13 of 16 flights and of OpenRocket's on 11 of 15. Without the effects of the nozzle exit, which each program
  treats in its own way, it is 15 of 16 and 14 of 15, and the two left differ by 0.8 and 0.7.
  What separates the programs on such rockets is the drag coefficient.
* **Drag in flight leans toward Ember.** Five rockets carried an accelerometer up to the apogee. Their
  drag was 0.94 ± 0.11 times what Ember predicts and 0.79 ± 0.09 times what OpenRocket predicts, if the
  surfaces were as assumed. If they were polished, OpenRocket is a little closer. How drag changes with speed below
  Mach 0.8, both have right within 2 ± 2 percent.
* **Wind tunnels favour Ember.** Its errors in drag from Mach 0.8 on, and in lift and centre of pressure above
  Mach 1, are about a third of OpenRocket's on most shapes. Below Mach 1 and at small angles Ember is as good or
  better in lift, and the two are equal in centre of pressure. At angles of attack of 5 to 26 degrees, which a
  slow rocket meets in every gust, OpenRocket has 21 to 80 percent too much side force on average, and Ember
  between 12 percent too little and 27 too much. Some of these data went into Ember's model; the tables say
  which.
* **Nothing here tests a thrust-vectored rocket.** There is no record of such a flight in the data. Neither
  OpenRocket nor RocketPy has thrust vectoring, so Ember is the only one with an answer. That does not make it right.

So: a better aerodynamic model than OpenRocket's where measurements exist, the same mechanics, no proof of better
apogees, and for the rocket that Ember was written for some evidence from tunnels at its size, but none from a flight.

## How the comparison is made

**Flights.** `ember_sim.validation.dataset` has 16 flights of student rockets, 0.5 to 9 km high, up to
Mach 1.4, with the weather of the day where it is known. Its
[README](../src/ember_sim/validation/data/README.md) says where every number comes from. Altimeter
readings are converted to true heights. Where satellites saw the apogee too, the converted reading is 1.5
percent (Juno III) and 0.5 percent (Prometheus) above theirs. The flights fall into three groups:

| Group | Flights | Use |
| --- | --- | --- |
| clean | 10 | Nothing was measured in or adjusted after the flight, and the instrument is known. Conclusions rest on these. |
| doubtful | 2 | Neither the instrument that gave the apogee nor the weather is known. Shown, not averaged. |
| tuned | 4 | An input was measured in the flight or adjusted after it: airbrakes of Camoes, thrust of Hedy, thrust and drag of Juno III, launch direction and air of Prometheus. Averaged separately. |

**Four ways.** Every flight is flown by Ember and by OpenRocket with the drag and lift that each predicts
from the shape, and by Ember and by RocketPy with the drag curve that the team used. All get the same masses,
centre of gravity, thrust curve, rail, wind profile and nozzle exit, which sets the gain of thrust at altitude.
Three things cannot be made equal:

* OpenRocket continues the temperature on the ground in a straight line to -56.5 °C at 11 km. Flown by Ember,
  that air changes the apogees by no more than 0.7 percent.
* The teams did not say how smooth their rockets were or what section the fins had. Both programs get regular
  paint and rounded fins of 4 mm. Two more flights with polished surfaces and thin airfoil fins, and with raw
  surfaces and thick square fins, show what that assumption is worth.
* An OpenRocket design has no airbrakes, so OpenRocket does not fly Camoes.

**Measures.** The apogee, its time, the height over time (root mean square difference up to the recorded
apogee), the largest speed, the hardest push (mean over half a second) and the place of the apogee, always
simulated minus recorded. Two programs are compared flight by flight, because they share the errors of the
inputs. One counts as better only if the 95 percent interval of the difference between their mean errors,
from resampling the flights, leaves out zero.

**Doubt of the inputs.** One standard deviation is taken as 3 percent of impulse for a motor made in series
and 5 for one that the team built, 2 percent of mass, 1 degree of the rail in each direction, and 1.5 m/s
of wind in each direction, or 3 without weather data. These are judgements, not measurements.

**What was fixed beforehand.** Groups, measures, rule and doubts were written down before this comparison was
run for the first time. (What RocketPy's own notebooks compute for these flights was known from the dataset.)
Three things were changed after the first results. They do not touch the comparison of apogees between Ember and
OpenRocket:

* Speeds were to come from the altimeters. By these, all simulators alike were off by -30 to +13 percent, and
  comparing the instruments with each other showed why: altimeters misread by hundreds of metres at speed (see
  [below](#an-altimeter-is-a-poor-witness-of-a-climb)). Speeds now come from accelerometers, and so do heights
  during the climb where the accelerometer finds the rocket at rest at liftoff, within 10 m/s. With altimeters
  alone the mean errors in height were nearly the same.
* Drag in the coast was to be fitted to the heights of the altimeters, and is now taken from the accelerometers.
* RocketPy now gets only the motor-off curve of the four teams that also have a motor-on curve, as Ember does.

**What was changed since.** The first comparison found that Ember's drag rose too little with speed and that
Juno III turned less into the wind than Ember said. Both were then looked into, and Ember's aerodynamics below
Mach 1 was changed ([below](#errors-found-and-where-they-come-from)). No constant was chosen from these flights,
and the changes rest on tunnels and theory. But the flights had told where to look, so they are no longer a
blind test of those two things.

## Apogee

![Errors of the apogee by flight](figures/apogee.png)

<!-- campaign: apogee -->
| Flight | Group | Recorded (m) | Input doubt (%) | Ember (%) | OpenRocket (%) | Ember, team's drag (%) | RocketPy, team's drag (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Andromeda | clean | 3579 | 2.9 | +9.8 | +1.8 | +1.6 | +1.4 |
| Astra | clean | 3377 | 4.0 | -0.5 | -6.3 | -9.4 | -9.6 |
| Bella Lui | clean | 459 | 7.4 | -0.2 | -1.6 | -1.9 | -1.7 |
| Cavour | clean | 2887 | 3.6 | +1.6 | -4.5 | -1.9 | -2.0 |
| EREBUS-11 | clean | 3126 | 3.5 | -3.8 | -11.3 | -11.3 | -11.5 |
| Genesis | clean | 3051 | 4.1 | -3.2 | -7.7 | +0.6 | +0.5 |
| Halcyon | clean | 3590 | 7.9 | -4.9 | -10.6 | -9.7 | -9.7 |
| Lince | clean | 3745 | 3.6 | +9.5 | -0.8 | -11.8 | -11.9 |
| NDRT 2020 | clean | 1297 | 5.5 | +9.4 | +9.3 | -1.0 | -0.4 |
| Valkyrie | clean | 2156 | 4.3 | +5.2 | -0.9 | +5.2 | +5.2 |
| **clean: mean, standard error** |  |  |  | **+2.3** ± 1.8 | **-3.2** ± 2.0 | **-4.0** ± 1.9 | **-4.0** ± 1.9 |
| **clean: mean size** |  |  |  | **4.8** | **5.5** | **5.4** | **5.4** |
| Defiance Mk. IV | doubtful | 9308 | 8.4 | +5.8 | +4.4 | -2.2 | +0.1 |
| Valetudo | doubtful | 860 | 9.8 | +9.5 | +14.4 | -2.5 | +2.1 |
| Camoes | tuned | 3108 | 5.2 | +12.7 |  | -2.6 | -2.8 |
| Hedy | tuned | 5399 | 5.8 | -7.5 | -13.5 | +0.3 | -0.2 |
| Juno III | tuned | 3369 | 8.9 | -3.5 | -7.6 | -2.9 | -1.3 |
| Prometheus | tuned | 4132 | 3.7 | +0.5 | -6.9 | +8.7 | +8.3 |
| **tuned: mean, standard error** |  |  |  | **+0.6** ± 4.4 | **-9.3** ± 2.1 | **+0.9** ± 2.7 | **+1.0** ± 2.5 |
| **tuned: mean size** |  |  |  | **6.0** | **9.3** | **3.6** | **3.2** |
<!-- end -->

<!-- campaign: rivals -->
| Measure | Mean size of the error | Ember closer | Difference and its 95 % interval | Shown? |
| --- | ---: | ---: | ---: | ---: |
| Apogee (%) | Ember 4.8, OpenRocket 5.5 | 6 of 10 | -0.6 (-3.9 to +2.9) | no |
| Time of apogee (s) | Ember 0.56, OpenRocket 0.80 | 6 of 9 | -0.25 (-0.71 to +0.32) | no |
| Height during the climb (%) | Ember 3.5, OpenRocket 3.5 | 5 of 9 | +0.0 (-1.6 to +1.5) | no |
| Apogee (%), all flights | Ember 5.0, OpenRocket 6.8 | 10 of 15 | -1.8 (-4.2 to +1.0) | no |
| Apogee (%), drag of the team | Ember 5.44, RocketPy 5.39 | 4 of 10 | +0.05 (-0.08 to +0.21) | no |
<!-- end -->

* No difference between Ember and OpenRocket passes the test, in apogee, in its time or in the heights on the
  way. Taking all 15 flights that both have flown makes the case for Ember stronger, but not strong enough. To show
  a difference as small as this one would take more than a hundred flights.
* Neither program has a bias that these flights could prove: +2.3 ± 1.8 percent for Ember, -3.2 ± 2.0 for OpenRocket.
* Compared with the doubt of each flight, the errors of both are one and a half times as large as the inputs explain.
  The unknown surface can account for the rest.
* The drag curves of the teams do no better than either prediction. They leave the apogee 4 percent too low on average.

The assumed surface also decides which program looks better. The same ten flights, if all rockets had been
smoother or rougher:

<!-- campaign: surfaces -->
| Surface | Ember, mean error (%) | OpenRocket, mean error (%) | Ember, mean size (%) | OpenRocket, mean size (%) | Ember closer |
| --- | ---: | ---: | ---: | ---: | ---: |
| polished, thin airfoil fins | +10.2 ± 2.0 | +8.5 ± 1.9 | 10.2 | 8.5 | 1 of 10 |
| as assumed | +2.3 ± 1.8 | -3.2 ± 2.0 | 4.8 | 5.5 | 6 of 10 |
| raw, thick square fins | -8.9 ± 2.2 | -13.5 ± 2.3 | 9.0 | 13.5 | 10 of 10 |
<!-- end -->

Contribution of each input, percent of the apogee for one standard deviation:

<!-- campaign: doubts -->
| Flight | impulse | mass | wind | rail | all |
| --- | ---: | ---: | ---: | ---: | ---: |
| Andromeda | 2.7 | 0.9 | 0.5 | 0.4 | 2.9 |
| Astra | 3.7 | 1.6 | 0.3 | 0.3 | 4.0 |
| Bella Lui | 6.2 | 4.0 | 0.5 | 0.1 | 7.4 |
| Cavour | 3.3 | 1.2 | 0.8 | 0.6 | 3.6 |
| EREBUS-11 | 3.2 | 1.2 | 0.3 | 0.3 | 3.5 |
| Genesis | 3.7 | 1.6 | 0.6 | 0.6 | 4.1 |
| Halcyon | 7.6 | 1.5 | 0.9 | 0.6 | 7.9 |
| Lince | 3.1 | 1.3 | 0.9 | 0.7 | 3.6 |
| NDRT 2020 | 4.6 | 2.3 | 1.6 | 0.8 | 5.5 |
| Valkyrie | 3.9 | 1.6 | 1.0 | 0.3 | 4.3 |
| Defiance Mk. IV | 8.1 | 1.9 | 1.5 | 0.7 | 8.4 |
| Valetudo | 9.1 | 3.4 | 0.8 | 0.4 | 9.8 |
| Camoes | 5.0 | 1.1 | 0.7 | 0.5 | 5.2 |
| Hedy | 5.4 | 1.3 | 1.3 | 0.7 | 5.8 |
| Juno III | 8.3 | 3.0 | 1.4 | 0.9 | 8.9 |
| Prometheus | 3.5 | 1.3 | 0.5 | 0.3 | 3.7 |
<!-- end -->

## Time and height on the way up

![Simulated minus recorded height over time](figures/climb.png)

Time of apogee, simulated minus recorded. Astra's clock shows whole seconds only.

<!-- campaign: time -->
| Flight | Group | Recorded (s) | Input doubt (s) | Ember (s) | OpenRocket (s) | Ember, team's drag (s) | RocketPy, team's drag (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Andromeda | clean | 27.2 | 0.3 | -0.1 | -1.2 | -1.3 | -1.4 |
| Astra | clean | 24.8 | 0.4 | +0.5 | -0.3 | -0.7 | -0.8 |
| Bella Lui | clean | 10.6 | 0.3 | +0.0 | -0.1 | -0.1 | -0.1 |
| Cavour | clean | 23.3 | 0.3 | -0.4 | -1.2 | -0.8 | -0.8 |
| Genesis | clean | 24.2 | 0.4 | -0.6 | -1.2 | +0.0 | +0.0 |
| Halcyon | clean | 27.9 | 0.9 | -0.7 | -1.7 | -1.5 | -1.5 |
| Lince | clean | 25.9 | 0.4 | +2.3 | +0.7 | -1.1 | -1.2 |
| NDRT 2020 | clean | 17.2 | 0.4 | +0.3 | +0.3 | -0.7 | -0.7 |
| Valkyrie | clean | 20.9 | 0.4 | +0.1 | -0.6 | +0.1 | +0.0 |
| **clean: mean, standard error** |  |  |  | **+0.2** ± 0.3 | **-0.6** ± 0.3 | **-0.7** ± 0.2 | **-0.7** ± 0.2 |
| **clean: mean size** |  |  |  | **0.6** | **0.8** | **0.7** | **0.7** |
| Camoes | tuned | 24.3 | 0.5 | +1.2 |  | -1.2 | -1.3 |
| Hedy | tuned | 33.7 | 0.7 | -1.5 | -2.8 | +0.1 | +0.0 |
| Juno III | tuned | 26.2 | 1.0 | +0.9 | +0.2 | +1.0 | +1.2 |
| Prometheus | tuned | 29.2 | 0.4 | -0.4 | -1.6 | +0.8 | +0.7 |
| **tuned: mean, standard error** |  |  |  | **+0.1** ± 0.6 | **-1.4** ± 0.9 | **+0.2** ± 0.5 | **+0.2** ± 0.5 |
| **tuned: mean size** |  |  |  | **1.0** | **1.5** | **0.8** | **0.8** |
<!-- end -->

Root mean square difference of height from liftoff to the recorded apogee, percent of the apogee:

<!-- campaign: height -->
| Flight | Group | Recorded by | Ember (%) | OpenRocket (%) | Ember, team's drag (%) | RocketPy, team's drag (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Andromeda | clean | altimeter | 7.0 | 2.9 | 2.9 | 2.8 |
| Astra | clean | altimeter | 1.2 | 4.2 | 5.9 | 6.0 |
| Bella Lui | clean | altimeter | 0.7 | 1.1 | 1.3 | 1.2 |
| Cavour | clean | altimeter | 2.0 | 2.2 | 0.9 | 1.0 |
| Genesis | clean | accelerometer | 1.7 | 4.2 | 0.9 | 0.9 |
| Halcyon | clean | accelerometer | 2.9 | 5.9 | 5.5 | 5.4 |
| Lince | clean | altimeter | 4.0 | 2.0 | 7.5 | 7.6 |
| NDRT 2020 | clean | altimeter | 7.3 | 7.3 | 3.5 | 3.6 |
| Valkyrie | clean | altimeter | 4.4 | 1.9 | 4.4 | 4.4 |
| Camoes | tuned | accelerometer | 9.0 |  | 3.8 | 3.8 |
| Hedy | tuned | accelerometer | 4.2 | 7.5 | 0.8 | 0.9 |
| Juno III | tuned | altimeter | 5.7 | 7.4 | 5.5 | 4.8 |
| Prometheus | tuned | accelerometer | 1.2 | 3.4 | 5.4 | 5.3 |
<!-- end -->

Largest vertical speed and largest vertical acceleration over half a second, where an accelerometer was logged:

<!-- campaign: speed -->
| Flight | Largest speed (m/s) | Ember (%) | OpenRocket (%) | RocketPy, team's drag (%) | Hardest push (m/s²) | Ember (%) | OpenRocket (%) | RocketPy, team's drag (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Genesis | 294 | -1.3 | -2.6 | -0.6 | 95 | +13.3 | +13.1 | +13.6 |
| Halcyon | 277 | +0.7 | -0.4 | -0.3 | 72 | -18.3 | -18.7 | -18.2 |
| Lince |  |  |  |  | 95 | -4.6 | -5.2 | -6.6 |
| NDRT 2020 |  |  |  |  | 59 | +2.6 | +2.5 | +2.6 |
| Camoes | 309 | +10.1 |  | +6.4 | 91 | +53.2 |  | +49.6 |
| Hedy | 356 | +1.8 | +0.2 | +3.9 | 56 | -0.9 | -1.4 | -0.8 |
| Prometheus | 316 | +5.2 | +3.2 | +6.7 | 79 | +5.7 | +5.4 | +5.5 |
<!-- end -->

The speeds are right within 5 percent but for Camoes, and do not tell the simulators apart. The push only shows
how good the thrust curve is: all simulators are off alike, by half for Camoes, whose curve looks computed, and
by a fifth for Halcyon, whose engine pushed harder at the start than in its hot fire.

### An altimeter is a poor witness of a climb

Integrating the accelerometers of Camoes, Genesis, Halcyon, Hedy and Prometheus twice, back from the apogee,
finds the rockets at rest on their pads at liftoff: within 5 m/s and 65 m, after a climb of 3 to 5 km. Against
these heights the altimeters read low while the rocket is fast, by 100 to 400 m around the largest speed (grey
lines in the figure), and right again near the apogee. For Halcyon, Hedy and Prometheus the error is about 5
percent of the dynamic pressure, as if some of the oncoming air pressed into the vents. The apogees are not affected.
The satellite receivers do not settle it: of the two on Prometheus, allowing for their delay, one follows the
accelerometer (17 m root mean square, against 40 m for the altimeter) and the other the altimeter (19 against 50 m).

So the climb of an altimeter must not be used to judge or to calibrate drag. A ballistic path fitted to the
altimeters of the five coasts below gives 0.15 to 0.45 more drag, relative to Ember's, than the accelerometers
of the same flights. Lince's accelerometer misses by 44 m/s at liftoff, probably during the burn; its coast is
used, its climb is not.

## Drag in flight

After burnout an accelerometer feels nothing but drag. Mass times its reading, over the drag that a program
predicts at the same speed and height, is a test of the drag coefficient that does not involve the motor:

<!-- campaign: drag -->
| Flight | Mach number | Ember | OpenRocket | Team's curve | Ember, smooth / rough | OpenRocket, smooth / rough | Ember, fast over slow | OpenRocket, fast over slow |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Genesis | 0.30 to 0.76 | 1.02 | 0.93 | 1.11 | 1.26 / 0.74 | 1.29 / 0.67 | 0.99 | 0.94 |
| Halcyon | 0.30 to 0.72 | 0.69 | 0.58 | 0.59 | 0.84 / 0.53 | 0.82 / 0.45 | 0.99 | 0.99 |
| Lince | 0.30 to 0.79 | 1.32 | 1.07 | 0.83 | 1.65 / 1.00 | 1.46 / 0.86 | 1.07 | 1.03 |
| Hedy | 0.30 to 0.96 | 0.81 | 0.67 | 0.96 | 0.98 / 0.63 | 0.93 / 0.55 | 1.03 | 0.98 |
| Prometheus | 0.30 to 0.82 | 0.83 | 0.71 | 0.95 | 0.96 / 0.64 | 0.91 / 0.55 | 1.02 | 0.95 |
| **mean, standard error** |  | **0.94** ± 0.11 | **0.79** ± 0.09 | **0.89** ± 0.09 | **1.14** ± 0.14 / **0.71** ± 0.08 | **1.08** ± 0.12 / **0.61** ± 0.07 | **1.02** ± 0.02 | **0.98** ± 0.02 |
<!-- end -->

![Drag coefficients in the coast](figures/drag.png)

* Above 1 the rocket had more drag than predicted, below 1 less. Mass, tilt and accelerometer make each
  number uncertain by about 0.04. The scatter between the rockets is much larger: 0.69 to 1.32 for Ember.
* With the assumed surface Ember is closer on four of the five, and OpenRocket's drag is on average a quarter
  too high. With polished surfaces Ember is 14 percent too low and OpenRocket 8. Without knowing the surfaces,
  this cannot decide.
* From the slow half of the coast to the fast half, the drag of the five rockets rises 2 ± 2 percent more than Ember says
  and 2 ± 2 percent less than OpenRocket says. With a boundary layer that is turbulent from the tip on, as Ember had it
  before, it was 6 ± 2 percent more. See [below](#errors-found-and-where-they-come-from).

### What a calibration makes of these flights

`ember calibrate` knows none of the numbers above. It gets the log of a flight, the vehicle file and the weather,
and looks for the thrust, the time of the burn and the drag with which the simulation follows the log. For the
flights with an accelerometer there is something to compare that with: the table above, and the impulse and the
duration of the burn that the accelerometer shows ([README of the
flights](../src/ember_sim/validation/data/README.md)).

| Flight | Impulse, found | Accelerometer | Burn, found | Accelerometer | Drag, found | Accelerometer | Apogee: recorded, vehicle file, calibrated (m) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Genesis | 1.04 ± 0.06 | 1.02 | 1.12 ± 0.01 |  | 1.04 ± 0.04 | 1.02 | 2917, 2820, 2915 |
| Halcyon | 0.96 ± 0.05 | 0.97 | 0.87 ± 0.03 | 0.86 | 0.70 ± 0.05 | 0.69 | 3466, 3296, 3468 |
| Hedy | 0.99 ± 0.05 | 1.02 | 1.01 ± 0.02 |  | 0.83 ± 0.14 | 0.81 | 5231, 4840, 5234 |
| Lince | 1.00 ± 0.13 | 1.10 | 0.97 ± 0.04 |  | 1.26 ± 0.20 | 1.32 | 3588, 3904, 3591 |
| Prometheus | 0.95 ± 0.02 | 0.99 | 1.00 ± 0.01 |  | 0.85 ± 0.06 | 0.83 | 3895, 3894, 3894 |

All values are fractions of those in the vehicle file. Those that can be compared differ by less than one standard
deviation, with 0.04 for the accelerometer's own errors (`tests/sysid/test_whole_flights.py`). The comparison with
Halcyon ends when its parachute opened, 5 m below the top.

Nor does it find more differences than it should where there are none: in 38 simulated flights of Sparrow, half of
them without an accelerometer, only mass, wind, lean and sensors differed from what the calibration was told, by
their usual amounts. It called the thrust of one and the drag of another different, both by a hair, where intervals
of 95 percent may be wrong four times in 76, and the height of none.

The original files of 13 flights, which RocketPy has under `data/rockets`, were also dropped as they are on the
Calibrate page of the Studio. It reads them all without help. Heights whose title has no unit are taken to be in
metres, which is right for these, and the page says so. Six flights have no accelerometer. Calibrated, they
reach the recorded height within 0.2 percent, and Juno III within 1.1, but what is found for thrust and drag is
not to be relied on: for four of the six the page says that these parameters do not explain the climb, and that
altimeters misread one.

## The same drag in two simulators

Ember's apogee minus that of the other program: with the curve of the team in Ember and RocketPy, then with
OpenRocket's coefficients in Ember and OpenRocket, each time also without what depends on the nozzle exit, and last
with each program's own drag.

<!-- campaign: mechanics -->
| Flight | RocketPy, team's drag (%) | the same, no nozzle effects (%) | OpenRocket, its drag (%) | the same, no nozzle effects (%) | OpenRocket, each its own drag (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Andromeda | +0.2 | +0.3 | +0.0 | +0.1 | +7.9 |
| Astra | +0.2 | +0.3 | -0.4 | -0.2 | +6.2 |
| Bella Lui | -0.1 | -0.1 | -0.1 | +0.0 | +1.4 |
| Cavour | +0.1 | +0.1 | +0.1 | +0.3 | +6.5 |
| EREBUS-11 | +0.3 | +0.4 | -0.5 | +0.0 | +8.5 |
| Genesis | +0.1 | +0.2 | -0.3 | -0.1 | +4.9 |
| Halcyon | +0.0 | +0.0 | +0.2 | +0.5 | +6.3 |
| Lince | +0.2 | +0.2 | +0.3 | +0.7 | +10.4 |
| NDRT 2020 | -0.6 | -0.6 | +0.3 | +0.4 | +0.1 |
| Valkyrie | +0.0 | +0.3 | -0.5 | +0.2 | +6.1 |
| Defiance Mk. IV | -2.3 | -0.3 | -3.7 | +0.0 | +1.4 |
| Valetudo | -4.5 | +0.1 | -5.3 | +0.0 | -4.2 |
| Camoes | +0.2 | +0.2 |  |  |  |
| Hedy | +0.5 | +0.5 | -1.1 | -0.3 | +6.9 |
| Juno III | -1.6 | -0.8 | -1.5 | -0.2 | +4.5 |
| Prometheus | +0.4 | +0.5 | -0.2 | +0.1 | +8.0 |
<!-- end -->

With equal drag, equations of motion, rail, variable mass, gravity, wind and integration make no difference
that matters. The exceptions:

* **Valetudo and Defiance**, and **Hedy** against OpenRocket, differ by what the nozzle exit does. Thin air adds
  thrust, by the pressure difference times the exit area. OpenRocket and RocketPy add all of it as long as there
  is any thrust. Ember fades it out below 30 percent of the largest thrust, when the nozzle no longer flows
  full; Valetudo's motor smoulders for 2.3 s. The exhaust also fills a part of the base and saves drag there, by
  each program's own estimate. Leaving out both brings the difference down to half a percent or less.
* **Juno III** leaves the rail at 16 m/s in a wind of 10 m/s, at 32 degrees of incidence. Ember turns it further
  into the wind than RocketPy does, and ends 1.6 percent lower; see the next section.
* **NDRT** leaves it at 13 m/s in a wind of 6 m/s. OpenRocket turns it as Ember does, RocketPy less.

## Drift

The dataset has the place of three apogees by satellite, all in the tuned group. East and north of the pad, and
in brackets how far from the recorded place:

<!-- campaign: drift -->
| Flight | Recorded: east, north (m) | Input doubt (m) | Ember: east, north (miss) | OpenRocket: east, north (miss) | Ember, team's drag: east, north (miss) | RocketPy, team's drag: east, north (miss) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Hedy | -187, -942 | 514 | 397, -1007 (588) | 359, -942 (546) | 443, -1111 (653) | 370, -1176 (604) |
| Juno III | -81, -1023 | 320 | -609, -782 (580) | -504, -721 (519) | -614, -788 (583) | -373, -773 (384) |
| Prometheus | -476, 307 | 348 | -444, 153 (157) | -417, 133 (183) | -487, 166 (141) | -519, 210 (106) |
<!-- end -->

The wind near the ground decides where these rockets go, and the reanalysis knows it only roughly. With the same
drag curve RocketPy comes closer to the record than Ember on all three, but on Hedy and Prometheus all programs
differ by far less than the doubt.

Juno III is the one flight that could tell the lift models apart. Ember misses by 1.8 times the doubt of the
inputs, because it turns the rocket further upwind than it went. A part of the reason was found: at such angles
the vortices that leave the body take lift from the fins, which Ember did not know. With this and the other
changes the miss went from 756 to 580 m, and the apogee from -6.0 to -3.5 percent. The rest may be the wind near
the ground, which the reanalysis knows only roughly, or the way the fins stall. RocketPy comes closest, with
neither the lift that fins induce on the body, which is real (see the Basic Finner below), nor the vortices. So
the flight is a hint and not a verdict.

## Wind tunnels

Root mean square errors on shapes that were measured in tunnels, on ballistic ranges and in free flight. All three
programs got the same shapes and Reynolds numbers. RocketPy has no drag model.

<!-- campaign: tunnel -->
| Shape | Quantity | Mach number | Points | Ember | OpenRocket | RocketPy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Basic Finner | slope (%) | 0.05 to 0.92 | 4 | 7 | 7 | 28 |
| Basic Finner | slope (%) | 1.077 to 3.147 | 6 | 9 | 39 | 26 |
| Basic Finner | centre of pressure (cal) | 0.05 to 0.92 | 4 | 0.10 | 0.05 | 0.27 |
| Basic Finner | centre of pressure (cal) | 1.077 to 3.147 | 6 | 0.18 | 0.62 | 0.25 |
| Arcas Robin | slope (%) | 0.6 to 0.95 | 4 | 14 | 35 | 11 |
| Arcas Robin | slope (%) | 1 to 2.96 | 6 | 7 | 30 | 32 |
| Arcas Robin | centre of pressure (cal) | 0.6 to 0.95 | 4 | 0.39 | 0.63 | 0.32 |
| Arcas Robin | centre of pressure (cal) | 1 to 2.96 | 6 | 0.20 | 1.67 | 0.55 |
| Arcas Robin | axial force without base (%) | 0.6 to 0.95 | 4 | 4 | 14 |  |
| Arcas Robin | axial force without base (%) | 1 to 2.96 | 6 | 6 | 35 |  |
| Arcas Robin, long | slope (%) | 0.6 to 0.9 | 3 | 11 | 31 | 14 |
| Arcas Robin, long | slope (%) | 1.2 to 2.96 | 4 | 4 | 30 | 31 |
| Arcas Robin, long | centre of pressure (cal) | 0.6 to 0.9 | 3 | 0.26 | 0.53 | 0.29 |
| Arcas Robin, long | centre of pressure (cal) | 1.2 to 2.96 | 4 | 0.41 | 2.76 | 0.60 |
| AEDC missiles, 3 sets of fins | slope (%) | 0.59 to 0.98 | 13 | 7 | 16 | 21 |
| AEDC missiles, 3 sets of fins | slope (%) | 1.05 to 1.3 | 8 | 19 | 6 | 27 |
| AEDC missiles, 3 sets of fins | centre of pressure (cal) | 0.59 to 0.98 | 13 | 0.18 | 0.15 | 0.53 |
| AEDC missiles, 3 sets of fins | centre of pressure (cal) | 1.05 to 1.3 | 8 | 0.30 | 0.13 | 0.41 |
| Cranfield rocket, 3 sets of fins | slope (%) | 0.118 | 3 | 6 | 11 | 23 |
| Cranfield rocket, 3 sets of fins | centre of pressure (cal) | 0.118 | 3 | 0.16 | 0.11 | 0.52 |
| Hart's flight model | axial force (%) | 0.8 to 0.9 | 2 | 2 | 31 |  |
| Hart's flight model | axial force (%) | 1 to 1.2 | 3 | 6 | 27 |  |
| Stoney's flight models, 3 lengths | axial force (%) | 0.8 to 0.9 | 6 | 19 | 55 |  |
| Stoney's flight models, 3 lengths | axial force (%) | 1 to 1.2 | 9 | 17 | 30 |  |
| Body held by magnets, 22 mm | axial force (%) | 0.17 | 1 | 0 | 1 |  |
| Aerobee 350 | centre of pressure (cal) | 0.6 | 1 | 0.01 | 0.11 | 0.07 |
| Ogives on tubes, 5 bodies | slope (%) | 0.118 to 0.92 | 8 | 6 | 16 | 19 |
| Ogives on tubes, 5 bodies | centre of pressure (cal) | 0.118 to 0.92 | 8 | 0.32 | 0.42 | 1.43 |
<!-- end -->

![Basic Finner and Arcas Robin](figures/tunnel.png)

* Above Mach 1.4 Ember's slopes are off by up to 14 percent and its centres of pressure by up to 0.6 calibres.
  OpenRocket's are off by 28 to 47 percent and 0.6 to 3.4 calibres: with increasing speed it gives the fins only
  half the lift of linear theory.
* Between Mach 1.05 and 1.3 Ember gives the AEDC missiles 19 percent too much lift, where OpenRocket is 6
  percent off. On the Basic Finner and the Arcas Robin it is the other way around.
* Below Mach 1, fins on a tube: Ember's slopes are off by 6 to 7 percent and OpenRocket's by 7 to 16. Both have
  the centre of pressure within 0.05 to 0.18 calibres. RocketPy is a quarter low in slope and has the centre 0.3
  to 0.5 calibres off.
* Below Mach 1, fins that reach onto a boattail: on the Arcas Robin Ember has 14 percent too much lift and the
  centre 0.4 calibres off, at worst 0.6 too far aft at Mach 0.8. Within 2 degrees of incidence the tunnel has
  the centre of the short model another 0.2 to 0.6 calibres further forward. OpenRocket has twice as large
  errors, RocketPy about the same.
* Ember gives Stoney's polished models 17 to 19 percent too much drag, and OpenRocket 30 to 55. Their thin fins
  may have been laminar; Ember takes fins to be turbulent.
* Bodies without fins, the closest to a thrust-vectored rocket: Ember is off by 6 percent in slope and
  OpenRocket by 16, with the centre of pressure 0.3 and 0.4 calibres off.

Not all of this is independent of Ember. Its base drag is a mean of several tests, Hart's flights among them;
the lift of its boattails was set on the Arcas bodies without fins; and the loss of lift by sharp fins near Mach
1 comes from other wings but was sought with the finned Arcas in view. By its source code the Basic Finner, the
Aerobee, the AEDC missiles, the Cranfield rocket, Stoney's models, the body held by magnets and the ogives were
not used. All values are second-hand, from the reference files of the HPR Sim project.

### At large angles of attack

A rocket at 15 m/s that meets a gust of 5 m/s flies at 18 degrees of incidence. Force at right angles to the
body, and where it acts, below Mach 1. Root mean square errors, and the mean error in brackets; a positive one
means too much force, or a centre too far aft:

<!-- campaign: steep -->
| Shape | Mach number | Reynolds number, 10⁵ | Angle (°) | Points | Force: Ember (%) | Force: OpenRocket (%) | Force: RocketPy (%) | Centre: Ember (cal) | Centre: OpenRocket (cal) | Centre: RocketPy (cal) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Body B3, laminar | 0.59 | 1 to 1.33 | 9.4 to 19.5 | 12 | 6 (-2) | 38 (+35) | 48 (-46) |  |  |  |
| Ogive of TM X-3128, laminar | 0.6 | 2.2 | 10 to 26.2 | 7 | 13 (-6) | 28 (+21) | 60 (-58) |  |  |  |
| Cranfield body | 0.118 | 1.6 | 10 to 17.6 | 3 | 33 (+27) | 83 (+80) | 20 (-20) |  |  |  |
| Three bodies, turbulent | 0.3 to 0.6 | 6.5 to 30 | 9.4 to 26.2 | 18 | 4 (+0) | 49 (+49) | 48 (-47) |  |  |  |
| Arcas Robin without fins, 2 lengths | 0.6 | 5.6 | 10 to 20 | 6 | 14 (-12) | 34 (+33) | 84 (-84) | 0.59 (+0.33) | 0.78 (-0.63) | 30.55 (-30.12) |
| Cranfield rocket | 0.118 | 1.6 | 10 to 17.4 | 6 | 11 (+10) | 25 (+24) | 24 (-24) | 0.21 (+0.20) | 0.25 (-0.24) | 0.26 (-0.26) |
| Hobby rocket, 44 mm | 0.05 | 0.5 | 5.4 to 23.4 | 4 | 19 (+19) | 28 (+27) | 15 (-14) |  |  |  |
| Arcas Robin, 2 lengths | 0.6 | 5.6 | 10 to 20 | 12 | 9 (-6) | 25 (+22) | 40 (-40) | 0.74 (+0.51) | 0.59 (-0.53) | 0.87 (+0.58) |
<!-- end -->

* Ember has the smallest errors in force in six of the eight rows, OpenRocket in none. OpenRocket gives every
  body the same drag across the wind, 1.1 on its side view, whatever the angle and the Reynolds number. That is
  right for 26 degrees and laminar flow, and up to twice too much otherwise. RocketPy has no such drag at all,
  and with it misses about half of the force on a body without fins.
* The first row is not a test, because Ember's rule for the growth of a laminar wake was fitted to it, and its
  level behind a turbulent layer is a mean that includes the three bodies of the fourth. No number in the model
  comes from the other rows, but the Arcas with fins showed that the vortices of the body were missing.
* The Cranfield body is the hard case. At a Reynolds number of 1.6e5 its open jet found the wake turbulent
  already, where other tunnels do so at 2 to 4e5. Between 1.5 and 3.5e5 the force of a body without fins is
  uncertain by a factor of 1.5, whoever computes it. A rocket of 76 mm is there between 30 and 70 m/s.
* Where the force acts was measured on the Arcas Robin and the Cranfield rocket only. On the Arcas with fins
  Ember has it half a calibre too far aft, so such a rocket is a little less stable in a gust than Ember says;
  OpenRocket errs by as much to the safe side. The fins of the Arcas stall sooner than Ember's.

## Other evidence, part by part

The tests hold these limits; the numbers are those found when this page was written.

| Part | Compared with | Result | Where |
| --- | --- | --- | --- |
| Equations of motion | conservation laws, rocket equation, flights in closed form | to the tolerance of the integrator | `tests/dynamics/test_plant.py`, `tests/sim/test_flight.py` |
| Whole flight of Calisto, equal aerodynamics | RocketPy | speeds within 0.2 %, apogee and its time within 0.3 %, landing point within 1.5 % | `tests/sim/test_flight_against_rocketpy.py` |
| Integrator | itself at a tolerance of 1e-9 | apogee of Andromeda (3.6 km) 0.4 m low, of Bella Lui (460 m) 17 mm low. OpenRocket at its usual 0.05 s: 0.16 m low, 69 mm high against 0.002 s | `tests/sim/test_adaptive.py` |
| Air | US Standard Atmosphere 1976 up to 60 km | temperature within 0.002 %, pressure 0.02 %, density 0.03 % | `tests/environment/test_atmosphere.py` |
| Mass and balance | OpenRocket, on its own 16 example designs | mass within 0.13 %, CG within 0.03 % of the length | `tests/validation/test_openrocket_oracle.py` |
| Mass and balance | RocketPy, Calisto | equal | `tests/geometry/test_example_vehicles.py` |
| Motor | certification data of the F15 | impulse, average thrust and burn time within 2 % | `tests/propulsion/test_f15_against_v1.py` |
| Bodies at 6 to 22° incidence | NASA TN D-4014, 36 readings, Mach 1.5 to 4.6 | normal force 10 % root mean square, 2 % too high on average | `tests/aero/test_body_normal_force.py` |
| Fins alone at 10 to 25° incidence | seven wings in tunnels, sharp and round-nosed | normal force over slope times incidence within 0.2 root mean square | `tests/aero/test_fins_lifting_surface.py` |
| Laminar flow on the nose | 22 mm body held by magnets, smooth and with a trip wire | drag coefficient 0.26 and 0.28 against 0.26 and 0.29 | `tests/aero/test_drag_buildup.py` |
| Drag on a ballistic range | Basic Finner, Mach 1.08 to 3.15 | within 6 %, with its wedge-shaped fins and the friction of a cold wall put in by hand | `tests/aero/test_model_validation.py` |
| Roll damping | ballistic range, Basic Finner | 2 to 6 % low at Mach 1.5 to 2.8; 16 % low at Mach 0.22 | `tests/aero/test_model_validation.py` |
| Pitch damping | ballistic range, Basic Finner | -13 to +5 % at Mach 1.8 to 3.1, where repeated tests scatter by 30 % | same file |
| Pressure drag of noses | free flights, NASA TR R-100 | within 15 % from Mach 1.5, 20 % at Mach 1.2 | `tests/aero/test_drag_buildup.py` |
| Fins behind fins | panel method | slope within 12 %, centre of pressure within 0.2 calibres | `tests/aero/test_model_validation.py` |
| Fins right ahead of a steep boattail | panel method, on the shape of Calisto | slope within 5 %, centre of pressure at most 0.15 calibres too far forward | same file |
| Panel method, Euler and lattice Boltzmann solvers, SU2 | exact solutions, drag of a sphere | see the tests | `tests/aero/panel`, `cfd`, `su2` |

At its default settings Ember's integrator is not more accurate than OpenRocket's. Both are hundreds of times
better than the inputs.

## Where Ember is worse

* **Than OpenRocket, in apogee:** Andromeda (+9.8 against +1.8 percent), Lince (+9.5 against -0.8) and Valkyrie
  (+5.2 against -0.9), and NDRT and Defiance by little. Andromeda and Lince are the two clean flights that reach
  Mach 1. Between Mach 0.7 and 0.9 Ember gives them 15 to 25 percent less drag than OpenRocket does. On Hart's
  and Stoney's models Ember's level is right or still too high at these speeds; the coast of Lince sides with
  OpenRocket.
* **Than OpenRocket, in height during the climb:** Andromeda, Lince and Valkyrie. In time of apogee: Lince,
  Astra and Juno III. In largest speed: Halcyon, Hedy and Prometheus, by up to 2 percent.
* **Than OpenRocket, in drag:** Lince.
* **Than OpenRocket, in drift:** Juno III (580 against 519 m) and Hedy (588 against 546 m).
* **Than OpenRocket, in tunnels:** the slope of the AEDC missiles between Mach 1.05 and 1.3 (19 against 6
  percent) and their centre of pressure (0.30 against 0.13 calibres); below Mach 1 the centre of pressure of
  rockets with fins on a tube, by 0.05 calibres; and that of the Arcas Robin at 10 to 20 degrees (0.74 against
  0.59 calibres).
* **Than RocketPy, with the same drag curve:** the apogees of Juno III (-2.9 against -1.3 percent), Defiance
  (-2.2 against +0.1), Valetudo (-2.5 against +2.1) and of six of the ten clean flights, by 0.6 percent for NDRT
  and 0.2 or less for the others. All of this is within the doubt of the inputs. Also the drift of all three
  satellite flights.
* **Than RocketPy, in tunnels:** the Arcas Robin below Mach 1, in slope (14 against 11 percent) and centre of
  pressure (0.39 against 0.32 calibres), and the force on the Cranfield body and the hobby rocket at large
  angles (33 against 20 and 19 against 15 percent).

## Errors found, and where they come from

Found by this comparison and mended:

* **Drag rose too little with speed below Mach 1**, by 6 ± 2 percent between the halves of the coast. Ember took
  the boundary layer to be turbulent from the tip on. In fact it stays laminar on a smooth nose, with a quarter
  of the friction, until the flow is fast enough or the paint trips it. A painted nose is laminar below about
  100 m/s and turbulent above 250, so the drag coefficient rises with speed. The limits come from tunnels and
  flights of cones and plates; none was chosen from the coasts, where 2 ± 2 percent are left. A body held by
  magnets, Hart's and Stoney's models all fit better than before. OpenRocket gets its rise from a base drag of
  0.12 + 0.13 M². Tests without a sting contradict that formula, so Ember does without it.
* **In a gust, bodies had the wrong side force, and fins too much lift.** A wake with laminar separation has to
  build up along the body: slow bodies had up to 60 percent too much force at 9 to 15 degrees and 24 percent too
  little at 26. And the vortices of the body take lift from the fins behind it: at 15 to 20 degrees Ember had
  the centre of pressure of the Arcas Robin 0.4 to 2.1 calibres too far aft, now 0.1 to 1.7. For a rocket like
  Atlas, 76 mm and without fins, the moment that turns it over at 25 to 30 degrees is now 1.3 to 2 times as
  large as before, and that is what its gimbal has to hold. In 3 m/s of wind it leans by a fifth more under a
  plain regulator, and of 1000 flights of `atlas-monte-carlo.yaml` 18 lost control, where 1 did before. It is 33
  now that the side force of a body without fins and the place where it acts vary by as much as they are in
  doubt (below), and not by as much as those of fins.

Found and left, because the evidence is too thin:

* **Fins on a boattail or right ahead of one.** On the Arcas Robin at Mach 0.8 to 0.9 the centre of pressure
  lies 0.2 to 0.6 calibres ahead of where Ember has it, and up to 1.2 within 2 degrees of incidence. This was
  thought to concern every rocket with fins near a boattail, Juno III and Calisto among them. But potential
  flow, solved by the panel method on the real shapes, gives fins ahead of a boattail their full lift, and
  Calisto the centre of Ember within 0.15 calibres. Eight models with fins on a tube agree with Ember, too. So
  the loss on the Arcas is the work of its boundary layer or its sharp fins, and one shape is too little to say
  how much another rocket would lose. Ember says instead how far to trust the number: `aero.centre_doubt` gives
  one standard deviation of the centre of pressure at small angles below Mach 1, 0.15 calibres for fins on a
  tube, 0.5 near a boattail and 0.4 without fins. `ember vehicle info` and the design page show it next to the
  static margin. With `aero.side_force_doubt`, 6 percent for fins on a tube and 12 for all others, it also says by
  how much batches of flights, searches and trainings vary the two.
* **Lift just above Mach 1.** The fins of the AEDC missiles have 19 percent less than Ember says between Mach
  1.05 and 1.3.
* **Thrust at altitude while a motor burns out.** Ember differs from both other programs and is right in
  principle, but its fading follows the flow in a nozzle at sea level. Higher up a nozzle stays full longer, so
  Ember loses a little too much. This matters for motors with a long tail at high sites, up to 5 percent of the
  apogee for Valetudo.

No other systematic error of Ember stands out from the scatter of these flights. Whoever mends one of these
should take the new numbers from tunnels or from theory: once Ember is adjusted to these flights, they no longer
test it.

## Not validated at all

* **Thrust-vectored flight.** Gimbal, servo, estimator and controllers are tested against closed forms and against the
  code of the flight computer, never against a flight.
* **The size and speed of a model rocket, in flight.** A rocket of 76 mm on an F15 stays below Mach 0.3 and
  below a Reynolds number of about 4e5 on the diameter. The flights here reach 7e5 to 4e6. Tunnels cover its
  size: the force on bodies at 1 to 2.2e5 is right within 6 to 13 percent, but between 1.5 and 3.5e5 tunnels
  disagree by a factor of 1.5. None of them measured where the force on a slow body without fins acts, nor how it
  damps a turn.
* **Rockets without fins in flight**, and any rocket that tumbles. For bodies alone there are tunnel tests up to 26° of
  incidence, and of cylinders across the wind. In between, from 26 to 90°, is only the usual rule for slender bodies.
* **Descents.** The records have them, but the drag areas of the parachutes are the teams' own numbers. Opening
  shocks and swinging are only compared with closed forms and RocketPy.
* **Landing points, gusts and turbulence.**
* **Staging, clusters, control fins, airbrakes, reaction wheel and bending.** Camoes flew with airbrakes, whose
  drag its team computed.
* **Motors computed from grains**, other than against RocketPy and closed forms.
* **Speeds above Mach 1.4 in flight**, and the panel method, CFD and SU2 on any real rocket.

A flight of the TVC rocket itself would say more about it than all of this. It takes the mass and balance as
flown, a static test of the motor from the same batch, and accelerometer and gyro logged at 100 Hz or more from
before the ignition to the apogee.

## Run it again

`ember verify` takes a minute and needs nothing else. It compares a few flights with theory, the native code with the
Python it came from, and a slope with the difference of two flights, on the computer where it runs. The rest compares
Ember with other programs and with recorded flights:

```bash
export EMBER_OPENROCKET_JAR=/path/to/OpenRocket.jar     # 26.11 or newer, and a JDK
pip install rocketpy
python -m ember_sim.validation.campaign                 # some 10 minutes, more the first time; renews the tables and figures here
python -m ember_sim.validation.campaign astra lince     # only these, printed
pytest tests/validation                                 # add -m slow for the long ones
```

`ember_sim.validation.campaign.write_design(case, "x.ork")` writes a flight as an OpenRocket design with its
motor inside, to look at it there.
