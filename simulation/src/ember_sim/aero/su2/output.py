"""Reading and writing SU2's files."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

_MAGIC = 535532         # first number of a binary solution file
_NAME = 33              # bytes per variable name


def read_solution(path: Path) -> dict[str, np.ndarray]:
    """Nodal values by variable name, in the order of the mesh file's points."""
    with open(path, "rb") as f:
        head = np.fromfile(f, np.int32, 5)
        if len(head) < 5 or head[0] != _MAGIC:
            raise ValueError(f"{path} is not a binary SU2 solution file")
        count, points = int(head[1]), int(head[2])
        names = [f.read(_NAME).split(b"\0")[0].decode("ascii") for _ in range(count)]
        values = np.fromfile(f, np.float64, count * points)
    if len(values) < count * points:
        raise ValueError(f"{path} ends early; SU2 was interrupted while writing it")
    return dict(zip(names, values.reshape(points, count).T))


def write_solution(path: Path, fields: dict[str, np.ndarray]) -> None:
    """Write nodal values that SU2 can start from. The order has to be coordinates, flow, turbulence variables."""
    values = np.column_stack(list(fields.values()))
    with open(path, "wb") as f:
        np.array([_MAGIC, values.shape[1], len(values), 0, 0], np.int32).tofile(f)
        for name in fields:
            f.write(name.encode("ascii").ljust(_NAME, b"\0"))
        values.astype(np.float64).tofile(f)


def read_history(path: Path) -> dict[str, np.ndarray]:
    """Convergence history by column name. A last line that is still being written is skipped."""
    lines = path.read_text(encoding="ascii", errors="replace").splitlines() if path.exists() else []
    if len(lines) < 2:
        return {}
    names = [n.strip(' "\t') for n in lines[0].split(",")]
    rows = [r for r in (line.split(",") for line in lines[1:]) if len(r) == len(names)]
    try:
        table = np.array(rows, float).reshape(-1, len(names))
    except ValueError:
        table = np.array(rows[:-1], float).reshape(-1, len(names))
    return dict(zip(names, table.T))


def read_breakdown(path: Path) -> dict[str, dict[str, float]]:
    """Axial force coefficient of every surface, split into "pressure" and "friction"."""
    out: dict[str, dict[str, float]] = {}
    surface = None
    for line in path.read_text(encoding="ascii", errors="replace").splitlines():
        if line.startswith("Surface name:"):
            surface = line.split(":", 1)[1].strip()
        elif surface and line.startswith("Total CFx"):
            _, pressure, friction = (float(v) for v in re.findall(r"\):\s+(\S+)", line)[:3])
            out[surface] = {"pressure": pressure, "friction": friction}
    if not out:
        raise ValueError(f"{path} lists no surfaces")
    return out


def read_version(log: Path) -> str:
    """SU2 release from the header of its log."""
    found = re.search(r"Release (\S+)", log.read_text(encoding="utf-8", errors="replace")) if log.exists() else None
    return found.group(1) if found else ""


def failure(log: Path) -> str:
    """The error SU2 reports at the end of its log, or the last lines."""
    text = log.read_text(encoding="utf-8", errors="replace") if log.exists() else ""
    found = re.search(r'Error in "[^\n]*\n-+\n(.*?)\n-+', text, re.S)
    return found.group(1).strip() if found else "\n".join(text.strip().splitlines()[-8:])
