# Flow solvers

Every flight uses the built-in aerodynamic model: formulas for round bodies and flat fins, compared with many wind tunnel
tests ([validation.md](validation.md)). It answers at once and covers every angle and speed. A flow solver computes the air
around the shape as it is drawn. It shows what happens there, checks the model, and can correct it.

Start one on the Aero page or with `ember aero configs/studies/sparrow-flow.yaml`.

## Which one

| Solver | What it is good for | What it leaves out | Time per condition, one core |
| --- | --- | --- | --- |
| Panel method (`panel`) | Normal force and centre of pressure of the actual shape below Mach 0.9, up to some 10° | Friction, drag, separation | Seconds |
| Built-in CFD, Euler (`auto`, `euler`) | The same at any speed up to Mach 5, with shock waves, for any closed shape | Friction, so also separation from smooth sides. Friction, base and thin edges in its axial force are those of the built-in model | Under a minute with 12 cells across the body, 1 to 5 min with 24 |
| Built-in CFD, lattice Boltzmann (`lbm`) | Bodies without fins up to Mach 0.3 | The same, at the Reynolds numbers of a flight | 2 to 5 min with 12 cells, sixteen times that with 24 |
| SU2, body alone (`su2_axisymmetric`) | Friction, pressure and base drag of the body flying straight | Fins, which are added from the built-in model | 1 to 2 min |
| SU2, whole vehicle (`su2_3d`) | Turbulent flow around body and fins at an angle | Small parts. On a mesh that a desktop can afford its drag reads about 16% high, and the normal force of a body without fins still changes with the mesh | Hours, or 5 min without friction (`turbulence: euler`) |

Begin with the panel method. Take Euler from Mach 0.8, for shapes that are not a body with fins, and for a second opinion. Give it
20 cells or more for a body without fins: with 12, Atlas has 13 percent more normal force than with 24. SU2 is the only one that computes
drag. Take it from the body alone, which agrees with the laws for plates and with exact solutions for cones within 3 percent; its base drag is
14 percent below what was measured on other bodies at low speed.

## How far to trust it

The Basic Finner, a cone on a tube with four square fins, at 2° of incidence. Slope of the normal force per radian, and centre
of pressure in diameters from the tip:

| | Mach 0.5 | | Mach 1.83 | |
| --- | --- | --- | --- | --- |
| Measured in a tunnel and on a range | 15.0 | 8.14 | 11.78 | 7.87 |
| Built-in model | 14.4 | 8.12 | 11.0 | 7.60 |
| Panel method, 2500 panels | 13.1 | 8.05 | | |
| Euler, 12 cells across the body | 14.6 | 8.09 | 12.2 | 7.84 |
| Euler, 20 cells | 14.6 | 8.13 | 12.2 | 7.88 |
| SU2 without friction, 230,000 cells | 15.4 | 8.33 | 10.2 | 7.70 |

SU2 could not mesh the wedge-shaped fins and took plates with square edges instead, and at Mach 1.83 its forces still moved after
1500 iterations. In slow air the tunnel read 13.9 and 8.09. Euler with 12 cells finds 13.9 and 8.02 in 40 s, lattice Boltzmann 13.0
and 7.68 in 5 min.

Fins thinner than a cell are the weak spot of the Euler solver. A rocket with such fins has 15 percent more normal force than SU2
finds without friction with 12 cells, and 12 percent more with 20. A thin flat wing of aspect ratio 2 reads 11 percent above
lifting-surface theory with 12 cells along its chord and 8 with 24, of which vortices at its edges explain up to 4.

## Flying with it

A solution becomes a correction: the difference between solver and model at the same condition is added to the model. It fades out
over 10° and Mach 0.2 beyond the conditions that were solved. Solvers without friction are compared with the model without its
friction and separation, count up to 5° only, and leave the drag alone, so one solution at 2° for each Mach number is enough.
At larger angles a flight is that of the built-in model. A slow rocket in wind stays there: without steering, Atlas flies through a
side wind of 6 m/s exactly alike with and without a correction.

Whether that helps was tried on rockets that were measured. Root mean square errors of the normal force and of the centre of
pressure in calibres, for the built-in model alone and corrected:

| | Tests | Model | With the panel method | Tests | Model | With Euler |
| --- | --- | --- | --- | --- | --- | --- |
| Fins on a tube, below Mach 1 | 15 | 6%, 0.12 | 5%, 0.16 | 3 | 5%, 0.15 | 15%, 0.18 |
| Fins on a boat-tail, below Mach 1 | 6 | 14%, 0.36 | 24%, 0.58 | 1 | 9%, 0.11 | 29%, 0.46 |
| No fins, below Mach 1 | 5 | 5%, 0.32 | 5%, 0.37 | 2 | 7%, 0.33 | 14%, 0.45 |
| Fins on a tube, above Mach 1 | | | | 3 | 9%, 0.19 | 3%, 0.07 |
| Fins on a boat-tail, above Mach 1 | | | | 2 | 1%, 0.14 | 2%, 0.10 |

- **Below Mach 1, fly an ordinary rocket with the built-in model.** It knows what the boundary layer does, which these solvers do
  not. Fins on a boat-tail are the worst case: they stand in slowed air and carry less than any such solver says.
- **Above Mach 1, correct it with Euler** if the fins are thick or the shape is unusual.
- **The further a shape is from a round body with flat fins, the more a solver knows better.** No such shape was measured, so there
  is no number for it. Solve it with two solvers, and believe them where they agree.

Euler was tried on the Basic Finner at Mach 0.5, 1.29, 1.83 and 2.38, the missile B4 F13 at Mach 0.8, the Arcas Robin at Mach 0.6,
1.5 and 2.3, a body 12 diameters long at Mach 0.6, and the Cranfield model rocket at Mach 0.12 with and without its fins; the
readings are in `tests/aero/test_model_validation.py`. Lattice Boltzmann took two rockets with fins from 7% to 18%, and one without
from 10% to 9%. Corrections by SU2 have not been compared. The Aero page and `ember aero` say this for the rocket at hand
(`aero/advice.py`).
