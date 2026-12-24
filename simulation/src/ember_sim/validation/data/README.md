# Recorded flights

Sixteen flights of student rockets with a known apogee, thirteen of them with an altitude record.
Rockets, motors, drag curves, weather and records come from the example notebooks and data files of
[RocketPy](https://github.com/RocketPy-Team/RocketPy), commit `d703905`. `ember_sim.validation.dataset`
loads them.

| Folder | Rocket, flight | Motor | True apogee (m) | Altimeter (m) | Weather | Record |
|---|---|---|---|---|---|---|
| `andromeda` | Andromeda, EuRoC 2022 | Cesaroni M2020 | 3579 | 3437 | ERA5 | to 318 s |
| `astra` | Astra, EuRoC 2022 | Cesaroni L1350 | 3377 | 3249 | ERA5 | whole flight, 1 Hz |
| `bella_lui` | Bella Lui, Kaltbrunn 2020 | AeroTech K828FJ | 459 | 459 | ERA5 | whole flight |
| `camoes` | Camoes, EuRoC 2023 | Mariachi | 3108 | 3015 | ERA5 | whole flight |
| `cavour` | Cavour, EuRoC 2023 | Cesaroni L995 | 2887 | 2785 | ERA5 | whole flight |
| `defiance` | Defiance Mk. IV, Launch Canada 2024 | hybrid, 38 kN s | 9308, unsure | 9308 | none | apogee only |
| `erebus` | EREBUS-11, EuRoC 2022 | Cesaroni Pro54 K | 3126 | 3020 | ERA5 | apogee only |
| `genesis` | Genesis, EuRoC 2023 | Cesaroni L995 | 3051 | 2914 | ERA5 | whole flight |
| `halcyon` | Halcyon, EuRoC 2023 | hybrid, 9.8 kN s | 3590 | 3467 | ERA5 | to 658 s |
| `hedy` | Hedy, EuRoC 2025 | Skuld, liquid | 5399 | 5231 | ERA5 | whole flight |
| `juno3` | Juno III, Spaceport America Cup 2023 | Mandioca | 3369 (satellite) | 3152 | ERA5 | to 30 s |
| `lince` | Lince, EuRoC 2023 | Cesaroni M1101 | 3745 | 3586 | ERA5 | whole flight |
| `ndrt` | NDRT 2020, Three Oaks | Cesaroni L1395 | 1297 | 1320 | ERA5 | whole flight |
| `prometheus` | Prometheus, Spaceport America Cup 2022 | Cesaroni M1520 | 4132 (satellite) | 3893 | by the rocket | whole flight |
| `valetudo` | Valetudo, Tatui 2019 | Keron | 860, unsure | 860 | none | apogee only |
| `valkyrie` | Valkyrie, Dima 2025 | Cesaroni K650 | 2156 | 2059 | forecast, other year | whole flight |

Without weather the air is standard; EuRoC is the European Rocketry Challenge in Portugal.

## Files

| File | Content |
|---|---|
| `flight.yaml` | site, time, rail, headline numbers, what was tuned after the flight, remarks |
| `vehicle.yaml` | the vehicle; comments say where it departs from the notebook |
| `drag.csv` | zero-lift drag coefficient that the team used, on the body cross-section |
| `weather.csv` | pressure, temperature and wind against height above sea level |
| `record.csv` | what the flight computer logged; time 0 is liftoff, altitudes count from the pad |

`extract.py` makes the last three from a checkout of RocketPy and documents each step: source file,
columns, units, time shift, thinning to 20 Hz. The yaml files, and the drag of `bella_lui`, `ndrt`,
`prometheus` and `valkyrie`, were written by hand from the notebooks.

## An altimeter does not show the height

A rocket altimeter turns pressure into height with the standard atmosphere, whatever the weather. In
warm air a given pressure is found higher up, so it reads low: by 3 to 4.5 percent for the flights in
Portugal and by 6 to 8 percent in New Mexico. On the cold day of `ndrt` it reads 2 percent high. The
notebooks compare their computed heights with these readings directly.

Three logs hold the raw pressure next to the altitude: `juno3`, `hedy` and `prometheus`. In all of them
the altitude is the difference of two standard-atmosphere altitudes. The independent check is `juno3`: its
reading of 3152 m, converted with ERA5 air, is 3419 m, and its satellite receiver says 3369 m. For
`prometheus` it is 4152 m against 4132 m, but that air was itself fitted to satellite heights. The other
records are treated alike. For `defiance` and `valetudo` the instrument is unknown, and the published apogee
is taken as it is.

`FlightCase.apogee` and `FlightRecord.altitude` are true heights, `apogee_reading` and
`FlightRecord.reading` are what the instrument showed.

## Before drawing conclusions

*Not predictions.* `flight.yaml` lists under `tuned` what was measured in the flight or adjusted after
it: the airbrake deployment of `camoes`, the thrust of `hedy`, thrust and drag of `juno3`, launch
direction and air of `prometheus`.

*The motor is often the largest unknown.* Where the log has an accelerometer, mass times acceleration
plus gravity and a small drag term gives the impulse to a few percent:

| | Thrust curve (N s) | From the accelerometer (N s) |
|---|---|---|
| `camoes` | 11004 in 3.7 s | 10200 in 4.7 s |
| `genesis` | 3618 | 3700 |
| `halcyon` | 9756 in 5.0 s | 9500 in 4.3 s |
| `hedy` | 10716 | 10900 |
| `lince` | 5200 | 5700 |
| `prometheus` | 7579 | 7470 |

*Heights are too low while the rocket is fast.* Integrated back from the apogee, the accelerometers of five
flights show their altimeters to read 100 to 400 m low around the largest speed, for three of them in
proportion to its square: the vents do not see the pressure of the air at rest. The apogees are right.
Do not fit drag to the height of a climb; use the acceleration. `docs/validation.md` has the evidence.

*The drag curves are the teams' own.* They come from OpenRocket, RASAero or CFD. `genesis`, `ndrt` and
`valkyrie` use one value at every speed. No curve was measured. Four flights have a second one for the time
while the motor burns; `FlightCase` explains what is used when.

*Descents.* The main parachutes of `hedy` and `valkyrie` did not open, and that of `andromeda` opened at
apogee instead of at 500 m.

## What the notebooks do not say

They give RocketPy what it needs, which is less than a vehicle file here holds. For all vehicles we assume

- walls of 2 mm fiberglass, only to have something to display: mass, CG and inertia of the airframe are given;
- the finish `regular_paint`;
- fins 4 mm thick with rounded edges;
- rail buttons of the default size, 9.7 mm;
- parachutes with a drag coefficient of 1.5 and the diameter that this gives for the published drag area,
  unless the notebook has both;
- one propellant cylinder in place of the tanks and grains of liquid and hybrid motors, with the mass,
  CG and transverse inertia they have together at ignition.

Finish, fins and buttons matter for a drag prediction, not for a flight with the team's drag curve.

Lengths of rails are the distance that the rocket travels until the upper button leaves, as RocketPy
computes it: the length of the rail minus the distance from the nozzle to that button.

## Where we depart from the notebooks

| | Notebook | Here | Reason |
|---|---|---|---|
| `bella_lui` propellant | 0.824 kg | 1.373 kg | from a comment in the notebook; its grains do not fit into the motor |
| `bella_lui` transverse inertia | 0.783 kg m^2 | 10.9 | too small for a rocket of 18 kg and 2.7 m; this is a uniform rod |
| `ndrt` transverse inertia | 73.3 kg m^2 | 18.2 | larger than possible at this mass and length; this is a uniform rod |
| `halcyon` axial inertia | 70.074 kg m^2 | 0.070 | evidently in g m^2 |
| `valetudo` nose tip | at 1.134 m | 0.274 m further forward | the value is the base of the nose, as in the notebooks that share the variable |
| `defiance` fins | 0.27 m behind the rocket | on the tail | leading and trailing edge confused |
| `defiance` elevation | 1383.4 m | 421.7 m | the value is in feet |
| elevations in Portugal | 107 to 160 m | 158 to 160 m | one launch site |
| `juno3` elevation | 1480 m | 1397 m | satellite receiver, pad pressure |
| `prometheus` rail | 80 deg up, toward 75 deg | 86 deg, toward 305 deg | satellite track |
| `prometheus` weather | same day of the year after | measured on the way down | the notebook has none for the right day |

`FlightCase.as_published()` brings the notebook's values back, except for the weather of `prometheus`
and the axial inertia of `halcyon`.

The inertias of `astra` and `genesis` look too large as well: the axial one is 1.7 and 2.1 times that of a
thin shell of the same mass. They are kept, since they hardly matter. With the transverse inertia of a
uniform rod instead, the apogee changes by less than 0.1 percent.

## Check of the transcription

With the published values, without altitude correction of the thrust and with the teams' drag, RocketPy
1.14.0 has to reproduce the apogee of each notebook. "Rerun" is the notebook itself executed with that
version. Those of `halcyon` and `valkyrie` did not run: one does not finish, the other downloads weather.

| | Stored in the notebook (m) | Rerun (m) | From these files (m) | Difference |
|---|---|---|---|---|
| `andromeda` | 3614.9 | 3613.5 | 3621.1 | +0.2 % |
| `astra` | 3043.1 | 3041.6 | 3044.7 | +0.1 % |
| `bella_lui` | 460.5 | 460.4 | 462.2 | +0.4 % |
| `camoes` | 3003.3 | 3004.9 | 3001.4 | -0.1 % |
| `cavour` | 2817.4 | 2821.2 | 2815.9 | -0.2 % |
| `defiance` | 9238.0 | 9248.0 | 9224.9 | -0.2 % |
| `erebus` | 2750.9 | 2748.9 | 2751.1 | +0.1 % |
| `genesis` | 3044.1 | 3046.2 | 3049.6 | +0.1 % |
| `halcyon` | 3212.9 | | 3223.8 | +0.3 % |
| `hedy` | 5246.9 | 5239.6 | 5272.7 | +0.6 % |
| `juno3` | 2976.8 | 3111.1 | 3101.0 | -0.3 % |
| `lince` | 3284.1 | 3285.2 | 3286.1 | +0.0 % |
| `ndrt` | 1293.4 | 1297.5 | 1300.5 | +0.2 % |
| `prometheus` | 4188.8 | 4181.1 | 4156.2 | -0.6 %, in other weather |
| `valetudo` | 815.3 | 812.6 | 813.2 | +0.1 % |
| `valkyrie` | 2247.8 | | 2238.9 | -0.4 % |

What remains is thinning of tables, interpolation of the weather in time, and the single propellant
cylinder. `tests/validation/test_dataset.py` repeats this check, and compares mass, CG and impulse.

The rocket objects of 15 notebooks also give a centre of pressure and a lift slope. Built from these files,
they agree to four digits for 13 of them. The notebook of `juno3` uses the lift slope of an airfoil, which a
vehicle file cannot hold, and that of `hedy` puts the fins on a thinner body.

## Licence

RocketPy and the data in its repository are under the MIT licence, see `LICENSE`. The teams named in each
`flight.yaml` flew the rockets and published the data there. The ERA5 profiles contain modified Copernicus
Climate Change Service information (2020, 2022, 2023, 2025). Neither the European Commission nor ECMWF is
responsible for any use that may be made of it.
