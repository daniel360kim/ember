# Validation

How far can Ember be trusted, and is it more accurate than OpenRocket? This page compares it with
rockets that flew, with wind tunnels, and with two other simulators: OpenRocket (development version
26.11, commit e91a3a2) and RocketPy 1.14.0. The tables and figures come from
`python -m ember_sim.validation.campaign`. The text around them does not: read it again when a table
has changed.

## Short answer

* **Apogees of stable student rockets: not shown to be better.** On the ten recorded flights that allow
  a conclusion, the apogee that Ember predicts from shape, masses and motor is off by 4.6 percent on
  average, OpenRocket's by 5.5. Ember is closer on seven of the ten. With so few flights the 95 percent
  interval of the difference runs from -3.7 to +2.3 percentage points, which includes zero.
* **The inputs set the limit.** What the teams did not know before the launch, mostly the impulse of the
  motor, moves the apogee by 3 to 8 percent. The surface finish, which nobody wrote down, moves it by another
  7 to 12, which is more than the two programs differ. If all rockets had been polished, the two would be equally far off.
* **The flight mechanics agree.** With the same drag curve, Ember's apogee is within 0.6 percent of RocketPy's
  on 12 of 16 flights and of OpenRocket's on 11 of 15. Without the effects of the nozzle exit, which each program
  treats in its own way, it is 14 of 16 and 14 of 15; the two rockets left were slow off the rail for the wind they met.
  What separates the programs on such rockets is the drag coefficient.
* **Drag in flight leans toward Ember.** Five rockets carried an accelerometer up to the apogee. Their
  drag was 0.92 ± 0.11 times what Ember predicts and 0.79 ± 0.09 times what OpenRocket predicts, if the
  surfaces were as assumed. If they were smoother, the two are equally far off.
* **Wind tunnels favour Ember.** Its errors in drag from Mach 0.8 on, and in lift and centre of pressure above
  Mach 1, are about a third of OpenRocket's or less. Below Mach 1 Ember is about as good or better in lift, and the two
  are equal in centre of pressure. Some of these data went into Ember's model. The Basic Finner did not, and shows
  the same above Mach 1.
* **Nothing here tests a thrust-vectored rocket.** There is no record of such a flight in the data. Neither
  OpenRocket nor RocketPy has thrust vectoring, so Ember is the only one with an answer. That does not make it right.

So: a better aerodynamic model than OpenRocket's where measurements exist, mostly at higher speeds than a
model rocket reaches; the same mechanics; no proof of better apogees; and no evidence yet for the rocket
that Ember was written for.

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

**What was fixed beforehand.** Groups, measures, rule and doubts were written down before this comparison was run for the
first time. (What RocketPy's own notebooks compute for these flights was known from the dataset.) Three things were changed after
the first results. They do not touch the comparison of apogees between Ember and OpenRocket:

* Speeds were to come from the altimeters. By these, all simulators alike were off by -30 to +13 percent, and comparing the
  instruments with each other showed why: altimeters misread by hundreds of metres at speed (see
  [below](#an-altimeter-is-a-poor-witness-of-a-climb)). Speeds now come from accelerometers, and so do heights during the climb where the
  accelerometer finds the rocket at rest at liftoff, within 10 m/s. With altimeters alone the mean errors in height are the same,
  3.3 percent for Ember and 3.5 for OpenRocket.
* Drag in the coast was to be fitted to the heights of the altimeters, and is now taken from the accelerometers.
* RocketPy now gets only the motor-off curve of the four teams that also have a motor-on curve, as Ember does.

## Apogee

![Errors of the apogee by flight](figures/apogee.png)

<!-- campaign: apogee -->
| Flight | Group | Recorded (m) | Input doubt (%) | Ember (%) | OpenRocket (%) | Ember, team's drag (%) | RocketPy, team's drag (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Andromeda | clean | 3579 | 2.7 | +9.0 | +1.8 | +1.5 | +1.4 |
| Astra | clean | 3377 | 4.0 | -1.0 | -6.3 | -9.5 | -9.6 |
| Bella Lui | clean | 459 | 7.4 | -0.5 | -1.6 | -1.9 | -1.7 |
| Cavour | clean | 2887 | 3.6 | +0.6 | -4.5 | -2.2 | -2.0 |
| EREBUS-11 | clean | 3126 | 3.4 | -4.8 | -11.3 | -11.6 | -11.5 |
| Genesis | clean | 3051 | 4.1 | -3.8 | -7.7 | +0.3 | +0.5 |
| Halcyon | clean | 3590 | 7.9 | -5.5 | -10.6 | -10.0 | -9.7 |
| Lince | clean | 3745 | 3.5 | +8.4 | -0.8 | -11.9 | -11.9 |
| NDRT 2020 | clean | 1297 | 5.6 | +8.3 | +9.3 | -1.3 | -0.4 |
| Valkyrie | clean | 2156 | 4.4 | +3.9 | -0.9 | +4.9 | +5.2 |
| **clean: mean, standard error** |  |  |  | **+1.5** ± 1.8 | **-3.2** ± 2.0 | **-4.2** ± 1.9 | **-4.0** ± 1.9 |
| **clean: mean size** |  |  |  | **4.6** | **5.5** | **5.5** | **5.4** |
| Defiance Mk. IV | doubtful | 9308 | 8.3 | +4.3 | +4.4 | -2.4 | +0.1 |
| Valetudo | doubtful | 860 | 9.7 | +8.6 | +14.4 | -2.5 | +2.1 |
| Camoes | tuned | 3108 | 5.1 | +13.0 |  | -2.7 | -2.8 |
| Hedy | tuned | 5399 | 5.7 | -8.4 | -13.5 | +0.0 | -0.2 |
| Juno III | tuned | 3369 | 9.4 | -6.0 | -7.6 | -5.2 | -1.3 |
| Prometheus | tuned | 4132 | 3.7 | +0.0 | -6.9 | +8.4 | +8.3 |
| **tuned: mean, standard error** |  |  |  | **-0.4** ± 4.8 | **-9.3** ± 2.1 | **+0.1** ± 2.9 | **+1.0** ± 2.5 |
| **tuned: mean size** |  |  |  | **6.8** | **9.3** | **4.1** | **3.2** |
<!-- end -->

<!-- campaign: rivals -->
| Measure | Mean size of the error | Ember closer | Difference and its 95 % interval | Shown? |
| --- | ---: | ---: | ---: | ---: |
| Apogee (%) | Ember 4.6, OpenRocket 5.5 | 7 of 10 | -0.9 (-3.7 to +2.3) | no |
| Time of apogee (s) | Ember 0.58, OpenRocket 0.80 | 7 of 9 | -0.23 (-0.62 to +0.26) | no |
| Height during the climb (%) | Ember 3.3, OpenRocket 3.5 | 6 of 9 | -0.2 (-1.5 to +1.2) | no |
| Apogee (%), all flights | Ember 4.9, OpenRocket 6.8 | 12 of 15 | -1.9 (-4.0 to +0.6) | no |
| Apogee (%), drag of the team | Ember 5.51, RocketPy 5.39 | 3 of 10 | +0.13 (-0.05 to +0.34) | no |
<!-- end -->

* No difference between Ember and OpenRocket passes the test, in apogee, in its time or in the heights on the
  way. Taking all 15 flights that both have flown makes the case for Ember stronger, but not strong enough. To show
  a difference as small as this one would take more than a hundred flights.
* Neither program has a bias that these flights could prove: +1.5 ± 1.8 percent for Ember, -3.2 ± 2.0 for OpenRocket.
* Compared with the doubt of each flight, the errors of both are one and a half times as large as the inputs explain.
  The unknown surface can account for the rest.
* The drag curves of the teams do no better than either prediction. They leave the apogee 4 percent too low on average.

The assumed surface also decides which program looks better. The same ten flights, if all rockets had been smoother or rougher:

<!-- campaign: surfaces -->
| Surface | Ember, mean error (%) | OpenRocket, mean error (%) | Ember, mean size (%) | OpenRocket, mean size (%) | Ember closer |
| --- | ---: | ---: | ---: | ---: | ---: |
| polished, thin airfoil fins | +8.8 ± 1.9 | +8.5 ± 1.9 | 8.8 | 8.5 | 5 of 10 |
| as assumed | +1.5 ± 1.8 | -3.2 ± 2.0 | 4.6 | 5.5 | 7 of 10 |
| raw, thick square fins | -9.2 ± 2.1 | -13.5 ± 2.3 | 9.2 | 13.5 | 10 of 10 |
<!-- end -->

Contribution of each input, percent of the apogee for one standard deviation:

<!-- campaign: doubts -->
| Flight | impulse | mass | wind | rail | all |
| --- | ---: | ---: | ---: | ---: | ---: |
| Andromeda | 2.5 | 0.8 | 0.5 | 0.4 | 2.7 |
| Astra | 3.6 | 1.6 | 0.3 | 0.3 | 4.0 |
| Bella Lui | 6.2 | 4.0 | 0.5 | 0.1 | 7.4 |
| Cavour | 3.2 | 1.1 | 0.8 | 0.6 | 3.6 |
| EREBUS-11 | 3.2 | 1.2 | 0.4 | 0.3 | 3.4 |
| Genesis | 3.7 | 1.6 | 0.7 | 0.6 | 4.1 |
| Halcyon | 7.7 | 1.5 | 1.1 | 0.7 | 7.9 |
| Lince | 3.1 | 1.2 | 0.9 | 0.6 | 3.5 |
| NDRT 2020 | 4.7 | 2.3 | 1.8 | 0.8 | 5.6 |
| Valkyrie | 3.9 | 1.7 | 1.1 | 0.3 | 4.4 |
| Defiance Mk. IV | 7.9 | 1.8 | 1.8 | 0.7 | 8.3 |
| Valetudo | 9.0 | 3.4 | 0.9 | 0.4 | 9.7 |
| Camoes | 4.9 | 1.0 | 0.7 | 0.5 | 5.1 |
| Hedy | 5.3 | 1.3 | 1.3 | 0.7 | 5.7 |
| Juno III | 8.5 | 3.0 | 2.3 | 1.1 | 9.4 |
| Prometheus | 3.4 | 1.3 | 0.5 | 0.3 | 3.7 |
<!-- end -->

## Time and height on the way up

![Simulated minus recorded height over time](figures/climb.png)

Time of apogee, simulated minus recorded. Astra's clock shows whole seconds only.

<!-- campaign: time -->
| Flight | Group | Recorded (s) | Input doubt (s) | Ember (s) | OpenRocket (s) | Ember, team's drag (s) | RocketPy, team's drag (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Andromeda | clean | 27.2 | 0.3 | -0.2 | -1.2 | -1.3 | -1.4 |
| Astra | clean | 24.8 | 0.4 | +0.4 | -0.3 | -0.7 | -0.8 |
| Bella Lui | clean | 10.6 | 0.3 | +0.0 | -0.1 | -0.1 | -0.1 |
| Cavour | clean | 23.3 | 0.3 | -0.6 | -1.2 | -0.9 | -0.8 |
| Genesis | clean | 24.2 | 0.4 | -0.7 | -1.2 | +0.0 | +0.0 |
| Halcyon | clean | 27.9 | 0.9 | -0.8 | -1.7 | -1.5 | -1.5 |
| Lince | clean | 25.9 | 0.4 | +2.1 | +0.7 | -1.2 | -1.2 |
| NDRT 2020 | clean | 17.2 | 0.4 | +0.2 | +0.3 | -0.8 | -0.7 |
| Valkyrie | clean | 20.9 | 0.4 | -0.1 | -0.6 | +0.0 | +0.0 |
| **clean: mean, standard error** |  |  |  | **+0.0** ± 0.3 | **-0.6** ± 0.3 | **-0.7** ± 0.2 | **-0.7** ± 0.2 |
| **clean: mean size** |  |  |  | **0.6** | **0.8** | **0.7** | **0.7** |
| Camoes | tuned | 24.3 | 0.5 | +1.2 |  | -1.2 | -1.3 |
| Hedy | tuned | 33.7 | 0.6 | -1.7 | -2.8 | +0.0 | +0.0 |
| Juno III | tuned | 26.2 | 1.1 | +0.5 | +0.2 | +0.6 | +1.2 |
| Prometheus | tuned | 29.2 | 0.4 | -0.5 | -1.6 | +0.7 | +0.7 |
| **tuned: mean, standard error** |  |  |  | **-0.1** ± 0.6 | **-1.4** ± 0.9 | **+0.0** ± 0.5 | **+0.2** ± 0.5 |
| **tuned: mean size** |  |  |  | **1.0** | **1.5** | **0.7** | **0.8** |
<!-- end -->

Root mean square difference of height from liftoff to the recorded apogee, percent of the apogee:

<!-- campaign: height -->
| Flight | Group | Recorded by | Ember (%) | OpenRocket (%) | Ember, team's drag (%) | RocketPy, team's drag (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Andromeda | clean | altimeter | 6.7 | 2.9 | 2.9 | 2.8 |
| Astra | clean | altimeter | 1.4 | 4.2 | 6.0 | 6.0 |
| Bella Lui | clean | altimeter | 0.8 | 1.1 | 1.3 | 1.2 |
| Cavour | clean | altimeter | 1.6 | 2.2 | 1.0 | 1.0 |
| Genesis | clean | accelerometer | 2.0 | 4.2 | 0.9 | 0.9 |
| Halcyon | clean | accelerometer | 3.2 | 5.9 | 5.6 | 5.4 |
| Lince | clean | altimeter | 3.5 | 2.0 | 7.6 | 7.6 |
| NDRT 2020 | clean | altimeter | 6.9 | 7.3 | 3.4 | 3.6 |
| Valkyrie | clean | altimeter | 3.8 | 1.9 | 4.2 | 4.4 |
| Camoes | tuned | accelerometer | 9.2 |  | 3.8 | 3.8 |
| Hedy | tuned | accelerometer | 4.7 | 7.5 | 0.8 | 0.9 |
| Juno III | tuned | altimeter | 6.8 | 7.4 | 6.5 | 4.8 |
| Prometheus | tuned | accelerometer | 1.1 | 3.4 | 5.3 | 5.3 |
<!-- end -->

Largest vertical speed and largest vertical acceleration over half a second, where an accelerometer was logged:

<!-- campaign: speed -->
| Flight | Largest speed (m/s) | Ember (%) | OpenRocket (%) | RocketPy, team's drag (%) | Hardest push (m/s²) | Ember (%) | OpenRocket (%) | RocketPy, team's drag (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Genesis | 294 | -1.4 | -2.6 | -0.6 | 95 | +13.2 | +13.1 | +13.6 |
| Halcyon | 277 | +0.6 | -0.4 | -0.2 | 72 | -18.5 | -18.7 | -18.2 |
| Lince |  |  |  |  | 95 | -4.7 | -5.2 | -6.6 |
| NDRT 2020 |  |  |  |  | 59 | +2.2 | +2.5 | +2.6 |
| Camoes | 309 | +10.2 |  | +6.4 | 91 | +53.2 |  | +49.6 |
| Hedy | 356 | +1.5 | +0.2 | +3.9 | 56 | -1.1 | -1.4 | -0.8 |
| Prometheus | 316 | +5.1 | +3.2 | +6.7 | 79 | +5.5 | +5.4 | +5.5 |
<!-- end -->

The speeds are right within 5 percent but for Camoes, and do not tell the simulators apart. The push only shows how good the
thrust curve is: all simulators are off alike, by half for Camoes, whose curve looks computed, and by a fifth for Halcyon, whose
engine pushed harder at the start than in its hot fire.

### An altimeter is a poor witness of a climb

Integrating the accelerometers of Camoes, Genesis, Halcyon, Hedy and Prometheus twice, back from the apogee,
finds the rockets at rest on their pads at liftoff: within 5 m/s and 65 m, after a climb of 3 to 5 km. Against
these heights the altimeters read low while the rocket is fast, by 100 to 400 m around the largest speed (grey
lines in the figure), and right again near the apogee. For Halcyon, Hedy and Prometheus the error is about 5
percent of the dynamic pressure, as if some of the oncoming air pressed into the vents. The apogees are not affected.
The satellite receivers do not settle it: of the two on Prometheus, allowing for their delay, one follows the
accelerometer (17 m root mean square, against 40 m for the altimeter) and the other the altimeter (19 against 50 m).

So the climb of an altimeter must not be used to judge or to calibrate drag. A ballistic path fitted to the
altimeters of the five coasts below gives 0.15 to 0.45 more drag, relative to Ember's, than the accelerometers of the
same flights. Lince's accelerometer misses by 44 m/s at liftoff, probably during the burn; its coast is used, its climb is not.

## Drag in flight

After burnout an accelerometer feels nothing but drag. Mass times its reading, over the drag that a program
predicts at the same speed and height, is a test of the drag coefficient that does not involve the motor:

<!-- campaign: drag -->
| Flight | Mach number | Ember | OpenRocket | Team's curve | Ember, smooth / rough | OpenRocket, smooth / rough | Ember, fast over slow | OpenRocket, fast over slow |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Genesis | 0.30 to 0.76 | 1.00 | 0.93 | 1.11 | 1.21 / 0.73 | 1.29 / 0.67 | 1.01 | 0.94 |
| Halcyon | 0.30 to 0.72 | 0.67 | 0.58 | 0.59 | 0.81 / 0.53 | 0.82 / 0.45 | 1.03 | 0.99 |
| Lince | 0.30 to 0.79 | 1.29 | 1.07 | 0.83 | 1.57 / 0.99 | 1.46 / 0.86 | 1.11 | 1.03 |
| Hedy | 0.30 to 0.96 | 0.80 | 0.67 | 0.96 | 0.95 / 0.63 | 0.93 / 0.55 | 1.06 | 0.99 |
| Prometheus | 0.30 to 0.82 | 0.82 | 0.71 | 0.95 | 0.94 / 0.63 | 0.91 / 0.55 | 1.07 | 0.95 |
| **mean, standard error** |  | **0.92** ± 0.11 | **0.79** ± 0.09 | **0.89** ± 0.09 | **1.10** ± 0.14 / **0.70** ± 0.08 | **1.08** ± 0.12 / **0.61** ± 0.07 | **1.06** ± 0.02 | **0.98** ± 0.02 |
<!-- end -->

![Drag coefficients in the coast](figures/drag.png)

* Above 1 the rocket had more drag than predicted, below 1 less. Mass, tilt and accelerometer make each
  number uncertain by about 0.04. The scatter between the rockets is much larger: 0.67 to 1.29 for Ember.
* With the assumed surface Ember is closer on four of the five, and OpenRocket's drag is on average a quarter
  too high. With polished surfaces both are 8 to 9 percent too low. Without knowing the surfaces, this cannot decide.
* From the slow half of the coast to the fast half, the drag of all five rockets rises more than Ember says, by 6
  ± 2 percent on average. OpenRocket has this about right. See [below](#errors-found-and-where-they-come-from).

## The same drag in two simulators

Ember's apogee minus that of the other program: with the curve of the team in Ember and RocketPy, then with
OpenRocket's coefficients in Ember and OpenRocket, each time also without what depends on the nozzle exit, and last
with each program's own drag.

<!-- campaign: mechanics -->
| Flight | RocketPy, team's drag (%) | the same, no nozzle effects (%) | OpenRocket, its drag (%) | the same, no nozzle effects (%) | OpenRocket, each its own drag (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Andromeda | +0.1 | +0.1 | +0.0 | +0.1 | +7.1 |
| Astra | +0.0 | +0.1 | -0.4 | -0.2 | +5.6 |
| Bella Lui | -0.1 | -0.1 | -0.1 | +0.0 | +1.0 |
| Cavour | -0.2 | -0.2 | +0.0 | +0.2 | +5.4 |
| EREBUS-11 | +0.0 | +0.1 | -0.5 | +0.0 | +7.3 |
| Genesis | -0.1 | -0.1 | -0.3 | -0.1 | +4.2 |
| Halcyon | -0.3 | -0.3 | +0.1 | +0.3 | +5.7 |
| Lince | +0.0 | +0.0 | +0.2 | +0.6 | +9.3 |
| NDRT 2020 | -0.9 | -0.9 | +0.1 | +0.1 | -0.9 |
| Valkyrie | -0.3 | +0.0 | -0.5 | +0.1 | +4.8 |
| Defiance Mk. IV | -2.5 | -0.5 | -3.8 | -0.1 | -0.1 |
| Valetudo | -4.5 | +0.1 | -5.2 | +0.0 | -5.1 |
| Camoes | +0.1 | +0.1 |  |  |  |
| Hedy | +0.2 | +0.2 | -1.1 | -0.3 | +5.8 |
| Juno III | -3.9 | -3.3 | -3.7 | -2.4 | +1.8 |
| Prometheus | +0.0 | +0.1 | -0.3 | +0.0 | +7.4 |
<!-- end -->

With equal drag, equations of motion, rail, variable mass, gravity, wind and integration make no difference
that matters. The exceptions:

* **Valetudo and Defiance**, and **Hedy** against OpenRocket, differ by what the nozzle exit does. Thin air adds thrust, by
  the pressure difference times the exit area. OpenRocket and RocketPy add all of it as long as there is any thrust. Ember
  fades it out below 30 percent of the largest thrust, when the nozzle no longer flows full; Valetudo's motor smoulders
  for 2.3 s. The exhaust also fills a part of the base and saves drag there, by each program's own estimate. Leaving out
  both brings the difference down to half a percent or less.
* **Juno III** leaves the rail at 16 m/s in a wind of 10 m/s. Ember turns it further into the wind than both others; see
  the next section.
* **NDRT** leaves it at 13 m/s in a wind of 6 m/s. OpenRocket turns it as Ember does, RocketPy less.

## Drift

The dataset has the place of three apogees by satellite, all in the tuned group. East and north of the pad, and in brackets how
far from the recorded place:

<!-- campaign: drift -->
| Flight | Recorded: east, north (m) | Input doubt (m) | Ember: east, north (miss) | OpenRocket: east, north (miss) | Ember, team's drag: east, north (miss) | RocketPy, team's drag: east, north (miss) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Hedy | -187, -942 | 531 | 406, -989 (595) | 359, -942 (546) | 458, -1101 (664) | 370, -1176 (604) |
| Juno III | -81, -1023 | 365 | -829, -914 (756) | -504, -721 (519) | -841, -926 (766) | -373, -773 (384) |
| Prometheus | -476, 307 | 355 | -439, 148 (164) | -417, 133 (183) | -484, 161 (147) | -519, 210 (106) |
<!-- end -->

The wind near the ground decides where these rockets go, and the reanalysis knows it only roughly. With the same drag curve RocketPy
comes closer to the record than Ember on all three, but on Hedy and Prometheus all programs differ by far less than the doubt.

Juno III is the one flight that could tell the lift models apart. Ember misses by twice the doubt of the inputs, because it
turns the rocket further upwind than it went. Its static margins are larger than RocketPy's, which leaves out the lift that
fins induce on the body. That lift is real (see the Basic Finner below), but Juno III has its fins right ahead of a
boattail, where Ember has too much of it (see the Arcas Robin). The wind decides here too: given the wind of the reanalysis down
to the ground, Ember's way upwind is half too long and RocketPy's right; slowed near the ground as over open terrain,
Ember's is a quarter too long and RocketPy's a quarter too short. So the flight is a hint and not a verdict.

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
| Arcas Robin | slope (%) | 0.6 to 0.95 | 4 | 17 | 35 | 11 |
| Arcas Robin | slope (%) | 1 to 2.96 | 6 | 7 | 30 | 32 |
| Arcas Robin | centre of pressure (cal) | 0.6 to 0.95 | 4 | 0.94 | 1.12 | 0.79 |
| Arcas Robin | centre of pressure (cal) | 1 to 2.96 | 6 | 0.38 | 1.75 | 0.82 |
| Arcas Robin | axial force without base (%) | 0.6 to 0.95 | 4 | 4 | 14 |  |
| Arcas Robin | axial force without base (%) | 1 to 2.96 | 6 | 6 | 35 |  |
| Arcas Robin, long | slope (%) | 0.6 to 0.9 | 3 | 14 | 31 | 14 |
| Arcas Robin, long | slope (%) | 1.2 to 2.96 | 4 | 7 | 30 | 31 |
| Arcas Robin, long | centre of pressure (cal) | 0.6 to 0.9 | 3 | 0.49 | 0.62 | 0.37 |
| Arcas Robin, long | centre of pressure (cal) | 1.2 to 2.96 | 4 | 0.28 | 2.78 | 0.68 |
| Hart's flight model | axial force (%) | 0.8 to 0.9 | 2 | 2 | 31 |  |
| Hart's flight model | axial force (%) | 1 to 1.2 | 3 | 10 | 27 |  |
| Aerobee 350 | centre of pressure (cal) | 0.6 | 1 | 0.03 | 0.11 | 0.07 |
| Ogive on a tube, 12 long | slope (%) | 0.6 to 0.9 | 2 | 5 | 15 | 21 |
| Ogive on a tube, 12 long | centre of pressure (cal) | 0.6 to 0.9 | 2 | 0.10 | 0.09 | 1.58 |
| Ogive on a tube, 9.5 long | slope (%) | 0.8 to 0.92 | 2 | 5 | 4 | 23 |
| Ogive on a tube, 9.5 long | centre of pressure (cal) | 0.8 to 0.92 | 2 | 0.53 | 0.64 | 1.68 |
| Ogive on a tube, 10.4 long | slope (%) | 0.7 to 0.9 | 2 | 7 | 16 | 17 |
| Ogive on a tube, 10.4 long | centre of pressure (cal) | 0.7 to 0.9 | 2 | 0.17 | 0.14 | 1.18 |
<!-- end -->

![Basic Finner and Arcas Robin](figures/tunnel.png)

* Above Mach 1 Ember's slopes are off by less than 10 percent and its centres of pressure by less than 0.4 calibres. OpenRocket's
  are off by 30 to 40 percent and 0.6 to 2.8 calibres: with increasing speed it gives the fins only half the lift of linear theory.
* Below Mach 1 the two are equal on the Basic Finner. RocketPy is a quarter low in slope.
* On the Arcas Robin below Mach 1 all three put the centre of pressure 0.4 to 1.1 calibres too far aft. Ember and OpenRocket
  have too much lift as well, by about 15 and 33 percent.
* Ogives on tubes come closest to a rocket without fins: Ember is off by 5 to 7 percent in slope and OpenRocket by 4 to 16,
  both by the same in centre of pressure.

Not all of this is independent of Ember. Its base drag is a mean of several tests, Hart's flights among them; the
lift of its boattails was set on the Arcas bodies without fins; and the lift that fins hand to a body with a
boattail was chosen with the finned Arcas in view. By its source code the Basic Finner, the Aerobee and the ogives were
not used. All values are second-hand, from the reference files of the HPR Sim project.

### At large angles of attack

<!-- campaign: steep -->

<!-- end -->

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
| Roll damping | ballistic range, Basic Finner | 2 to 6 % low at Mach 1.5 to 2.8; 16 % low at Mach 0.22 | `tests/aero/test_model_validation.py` |
| Pitch damping | ballistic range, Basic Finner | -13 to +5 % at Mach 1.8 to 3.1, where repeated tests scatter by 30 % | same file |
| Pressure drag of noses | free flights, NASA TR R-100 | within 15 % from Mach 1.5, 20 % at Mach 1.2 | `tests/aero/test_drag_buildup.py` |
| Fins behind fins | panel method | slope within 12 %, centre of pressure within 0.2 calibres | `tests/aero/test_model_validation.py` |
| Panel method, Euler and lattice Boltzmann solvers, SU2 | exact solutions, drag of a sphere | see the tests | `tests/aero/panel`, `cfd`, `su2` |

At its default settings Ember's integrator is not more accurate than OpenRocket's. Both are hundreds of times better than the inputs.

## Where Ember is worse

* **Than OpenRocket, in apogee:** Andromeda (+9.0 against +1.8 percent), Lince (+8.4 against -0.8) and Valkyrie
  (+3.9 against -0.9). Andromeda and Lince are the two clean flights that reach Mach 1. Between Mach 0.7 and 0.9 Ember gives them
  15 to 25 percent less drag than OpenRocket does. On Hart's model Ember's level is right at these speeds, but Hart's flights also
  went into it; the coast of Lince sides with OpenRocket.
* **Than OpenRocket, in height during the climb:** the same three. In time of apogee: Lince, Astra and Juno III. In largest
  speed: Halcyon, Hedy and Prometheus, by up to 2 percent.
* **Than OpenRocket, in drag:** Lince, and the rise of drag with speed below Mach 0.8 on four of the five rockets.
* **Than OpenRocket, in drift:** Juno III (756 against 519 m) and Hedy (595 against 546 m).
* **Than OpenRocket, in tunnels:** below Mach 1 the centre of pressure of the Basic Finner and of two ogives, by 0.05 calibres
  or less, and the slope of the third ogive, by 1 percent.
* **Than RocketPy, with the same drag curve:** the apogees of Juno III (-5.2 against -1.3 percent), Defiance (-2.4 against +0.1),
  Valetudo (-2.5 against +2.1) and seven of the ten clean flights, by 0.9 percent for NDRT and 0.3 or less for the others. All
  of this is within the doubt of the inputs. Also the drift of all three satellite flights.
* **Than RocketPy, in tunnels:** the Arcas Robin below Mach 1, in slope (17 against 11 percent) and centre of pressure (0.94
  against 0.79 calibres, 0.49 against 0.37 for the long one).

## Errors found, and where they come from

* **Base drag rises too little with speed below Mach 1.** The drag of all five rockets with an accelerometer rises more between Mach
  0.3 and 0.8 than Ember says, by 6 ± 2 percent between the halves of the coast. With 0.12 + 0.13 M² as base drag, the usual
  engineering formula that OpenRocket has too, the difference shrinks to 1 ± 2 percent (tried in `_BASE` of `aero/drag.py`). Surface
  finish, laminar flow and Reynolds number do not remove it. If the rockets flew half as far off the vertical as simulated, it is 4
  instead of 6. Ember's base drag is the nearly constant one of tests without a sting. The flights contradict these tests, and we do not
  know why; the nozzle in the base is one candidate. The apogees would be no better with the formula (4.6 percent either way), and
  the only evidence for it is these flights, so nothing was changed.
* **Fins right ahead of a boattail are too effective below Mach 1.** On the Arcas Robin Ember has up to 25 percent more slope than was
  measured and a centre of pressure up to 1.3 calibres too far aft. Juno III turned less into the wind than Ember says. The likely reason
  is dead air over the boattail that reaches forward to the fins, of which Ember models only a part. Take the static margin of such a
  rocket to be half a calibre to a calibre smaller than Ember says. The tests cover Mach 0.6 to 0.95; nothing was measured below.
* **Thrust at altitude while a motor burns out.** Ember differs from both other programs and is right in principle, but its fading follows
  the flow in a nozzle at sea level. Higher up a nozzle stays full longer, so Ember loses a little too much. This matters for
  motors with a long tail at high sites, up to 5 percent of the apogee for Valetudo.

No other systematic error of Ember stands out from the scatter of these flights. Whoever mends one of these should take the new
numbers from tunnels or from theory: once Ember is adjusted to these flights, they no longer test it.

## Not validated at all

* **Thrust-vectored flight.** Gimbal, servo, estimator and controllers are tested against closed forms and against the
  code of the flight computer, never against a flight.
* **The size and speed of a model rocket.** A rocket of 76 mm on an F15 stays below Mach 0.3 and below a Reynolds number of about 4e5
  on the diameter. The flights here reach 7e5 to 4e6, and the tunnel tests start at 4e5. The drag of a body across the wind changes by
  40 percent between 1.5e5 and 3.5e5, right where such a rocket flies.
* **Rockets without fins in flight**, and any rocket that tumbles. For bodies alone there are tunnel tests up to 22° of
  incidence at Mach 1.5 and more, up to 4° at Mach 0.6 to 0.9, and of cylinders across the wind.
* **Descents.** The records have them, but the drag areas of the parachutes are the teams' own numbers. Opening shocks and swinging are
  only compared with closed forms and RocketPy.
* **Landing points, gusts and turbulence.**
* **Staging, clusters, control fins, airbrakes, reaction wheel and bending.** Camoes flew with airbrakes, whose drag its team computed.
* **Motors computed from grains**, other than against RocketPy and closed forms.
* **Speeds above Mach 1.4 in flight**, and the panel method, CFD and SU2 on any real rocket.

A flight of the TVC rocket itself would say more about it than all of this. It takes the mass and balance as flown, a static test of the
motor from the same batch, and accelerometer and gyro logged at 100 Hz or more from before the ignition to the apogee.

## Run it again

```bash
export EMBER_OPENROCKET_JAR=/path/to/OpenRocket.jar     # 26.11 or newer, and a JDK
pip install rocketpy
python -m ember_sim.validation.campaign                 # some 10 minutes, more the first time; renews the tables and figures here
python -m ember_sim.validation.campaign astra lince     # only these, printed
pytest tests/validation                                 # add -m slow for the long ones
```

`ember_sim.validation.campaign.write_design(case, "x.ork")` writes a flight as an OpenRocket design with its motor inside, to look at it there.
