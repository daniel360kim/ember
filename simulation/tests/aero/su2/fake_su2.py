"""Stands in for SU2_CFD: reads a configuration and writes the files SU2 would, with made-up convergence.

The behaviour is chosen by the environment variable FAKE_SU2:

  converges   the residual falls by a tenth of a decade per iteration and the force approaches a limit
  oscillates  the force never settles
  diverges    fails, unless the configuration asks for careful time steps
  breaks      always fails
  crawls      converges, but takes a while per iteration, so that it can be interrupted
  floors      the force approaches a limit, but the residual gets stuck after 1.7 decades, and SU2 would go on for ever
"""

import os
import signal
import sys
import time
from pathlib import Path

import numpy as np

HEADER = '"Time_Iter","Outer_Iter","Inner_Iter",    "rms[Rho]"    ,       "CFx"      ,       "CFy"      ,       "CFz"      ,       "CMx"      ,       "CMy"      '


def points_of(mesh: Path) -> np.ndarray:
    lines = mesh.read_text().splitlines()
    at = next(i for i, line in enumerate(lines) if line.startswith("NPOIN="))
    return np.array([line.split() for line in lines[at + 1:at + 1 + int(lines[at].split()[1])]], float)


def write_solution(path: str, fields: dict) -> None:
    """The layout of SU2 8: five integers, names of 33 bytes, then all variables point by point."""
    values = np.column_stack([np.asarray(v, float) for v in fields.values()])
    with open(path, "wb") as f:
        np.array([535532, values.shape[1], len(values), 0, 0], np.int32).tofile(f)
        f.write(b"".join(name.encode().ljust(33, b"\0") for name in fields))
        values.tofile(f)


def main() -> int:
    e = dict(line.split("= ", 1) for line in Path(sys.argv[1]).read_text().splitlines())
    behaviour = os.environ["FAKE_SU2"]
    print("| Release 8.5.0 \"Harrier\" |", flush=True)
    if behaviour == "breaks" or (behaviour == "diverges" and float(e["CFL_NUMBER"]) > 1.0):
        print('Error in "void CSolver::SetResidual_RMS()": \n----\nSU2 has diverged (NaN detected).\n----')
        return 1
    done = int(np.fromfile(e["SOLUTION_FILENAME"] + ".count", int)[0]) if e["RESTART_SOL"] == "YES" and Path(e["SOLUTION_FILENAME"] + ".count").exists() else 0
    stop = []
    signal.signal(signal.SIGTERM, lambda *_: stop.append(True))
    walls = e["MARKER_MONITORING"].strip("( )").split(", ")
    with open(e["CONV_FILENAME"] + ".csv", "w") as f:
        f.write(HEADER + "\n")
        for k in range(int(e["ITER"])):
            n = done + k
            force = 0.4 + 0.3 * np.exp(-0.05 * n) + (0.05 * np.sin(n) if behaviour == "oscillates" else 0.0)
            residual = max(-3.0 - 0.1 * n, -4.7) + 0.05 * np.sin(n) if behaviour == "floors" else max(-3.0 - 0.1 * n, -14.0)
            f.write(f"0, 0, {k}, {residual}, {force}, 0.02, {2 * force}, 0.01, {5 * force}\n")
            f.flush()
            time.sleep({"crawls": 0.01, "floors": 0.001}.get(behaviour, 0.0))
            if stop:
                break
            if behaviour not in ("oscillates", "floors") and n > 160:
                print("All convergence criteria satisfied.")
                break
    p = points_of(Path(sys.argv[1]).parent / e["MESH_FILENAME"])
    one, zero = np.ones(len(p)), np.zeros(len(p))
    names = ["x", "y", "z"][:p.shape[1]]
    fields = dict(zip(names, p.T)) | {"Density": one, "Momentum_x": one} | {f"Momentum_{a}": zero for a in names[1:]}
    fields |= {"Energy": one, "Turb_Kin_Energy": zero, "Omega": one, "Pressure_Coefficient": p[:, 0], "Mach": one, "Velocity_x": one}
    fields |= {f"Velocity_{a}": zero for a in names[1:]} | {"Y_Plus": one}
    write_solution("restart.dat", fields)
    np.array([n + 1]).tofile("start.dat.count")
    with open("forces_breakdown.dat", "w") as f:
        for w in walls:
            f.write(f"Surface name: {w}\n\nTotal CFx   (  100%): {force / len(walls)} | Pressure (  75%): {0.75 * force / len(walls)} | Friction (  25%): {0.25 * force / len(walls)} |\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
