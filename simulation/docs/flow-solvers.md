# Flow solvers

Every flight uses the built-in aerodynamic model: formulas for round bodies and flat fins, compared with many wind tunnel
tests ([validation.md](validation.md)). It answers at once and covers every angle and speed. A flow solver computes the air
around the shape as it is drawn. It shows what happens there, checks the model, and can correct it.

Start one on the Aero page or with `ember aero configs/studies/sparrow-flow.yaml`.

## Which one

| Solver | What it is good for | What it leaves out | Computing time per condition, one core |
| --- | --- | --- | --- |
| Panel method (`panel`) | Normal force and centre of pressure of the actual shape below Mach 0.9, up to some 10° | Friction, drag, separation | 3 s, and 4 s for each Mach number |
| Built-in CFD (`auto`, `euler`, `lbm`) | The same at any speed up to Mach 5, with shock waves, for any closed shape | Friction at flight speed, so also separation from smooth sides. Friction, base and thin edges in its axial force are those of the built-in model | Euler: half a minute with 12 cells across the body, 1 to 2 min with 20. Lattice Boltzmann: four times that |
| SU2, body alone (`su2_axisymmetric`) | Friction, pressure and base drag of the body flying straight | Fins, which are added from the built-in model | minutes |
| SU2, whole vehicle (`su2_3d`) | Turbulent flow around body and fins at an angle | Nothing in principle, as far as the mesh is fine enough | hours, or 5 to 15 min without friction (`turbulence: euler`) |

Twice the cells across the body take the CFD about six times as long. `auto` takes lattice Boltzmann below Mach 0.3 and Euler
from there. For a finned rocket below that, `euler` gives the same answer sooner. Without fins lattice Boltzmann is the better
one: with 12 cells its air stays on the body, where Euler needs 20.

## How far to trust it

The Basic Finner, a cone on a tube with four square wedge fins, at 2° of incidence. Slope of the normal force per radian, and
centre of pressure in diameters from the tip:

| | Mach 0.5 | | Mach 1.83 | |
| --- | --- | --- | --- | --- |
| Measured in a tunnel and on a range | 15.0 | 8.14 | 11.78 | 7.87 |
| Built-in model | 14.4 | 8.12 | 11.0 | 7.60 |
| Panel method, 2500 panels | 13.1 | 8.05 | | |
| Built-in CFD, 12 cells across the body | 14.6 | 8.09 | 12.2 | 7.84 |
| Built-in CFD, 20 cells | 14.6 | 8.13 | 12.2 | 7.88 |

Its fins are thick enough for the grid. Fins thinner than a cell are the weak spot of the CFD: a rocket with such fins had 10 to 14
percent more normal force than SU2 found without friction, with 20 and 12 cells. A thin flat wing of aspect ratio 2 reads 11
percent above lifting-surface theory with 12 cells along its chord and 8 with 24. Up to 4 of these can be real, from vortices at
its edges that the theory leaves out.

## Flying with it

A solution becomes a correction: the difference between solver and model at the same condition is added to the model, and fades
out away from the conditions that were solved. Solvers without friction are compared with the model without its friction and
separation, count up to 5° only, and leave the drag alone. One solution at 2° for each Mach number is enough.

Whether that helps was tried on rockets that were measured. Root mean square errors of the normal force and of the centre of
pressure in calibres, for the built-in model alone and corrected:

| | Tests | Built-in model | With the panel method | Tests | Built-in model | With the built-in CFD |
| --- | --- | --- | --- | --- | --- | --- |
| Fins on a tube, below Mach 1 | 15 | 6%, 0.12 | 5%, 0.16 | 3 | 5%, 0.15 | 15%, 0.18 |
| Fins on a boat-tail, below Mach 1 | 6 | 14%, 0.36 | 24%, 0.58 | 1 | 9%, 0.11 | 29%, 0.46 |
| No fins, below Mach 1 | 5 | 5%, 0.32 | 5%, 0.37 | 2 | 6%, 0.29 | 13%, 0.43 |
| Fins on a tube, above Mach 1 | | | | 3 | 9%, 0.19 | 3%, 0.07 |
| Fins on a boat-tail, above Mach 1 | | | | 2 | 1%, 0.14 | 2%, 0.10 |

- **Below Mach 1, fly an ordinary rocket with the built-in model.** It has been fitted to what the boundary layer does, which these
  solvers do not know. Fins on a boat-tail are the worst case: they stand in slowed air and carry less than any such solver says.
- **Above Mach 1, correct it with the CFD** if the fins are thick or the shape is unusual.
- **The further a shape is from a round body with flat fins, the more a solver knows better.** No such shape was measured, so there
  is no number for it. Solve it with two solvers, and believe them where they agree.

The Aero page and `ember aero` repeat this for the rocket at hand (`aero/advice.py`). Corrections by SU2 have not been compared.
