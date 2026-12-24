"""Access to the gmsh library, which holds one global model."""

from __future__ import annotations

import threading
from contextlib import contextmanager

from .meshfile import MeshingError

_BUSY = threading.Lock()


@contextmanager
def gmsh_session():
    """Yield gmsh with an empty model and quiet output, and clean up afterwards.

    Failures inside gmsh are raised as :class:`MeshingError`.
    """
    try:
        import gmsh
    except ImportError as e:
        raise ImportError("meshing for SU2 needs gmsh: pip install 'ember-sim[cfd]'") from e
    with _BUSY:
        gmsh.initialize(interruptible=False)
        try:
            gmsh.option.setNumber("General.Terminal", 0)
            gmsh.option.setNumber("General.NumThreads", 1)
            yield gmsh
        except Exception as e:
            if type(e) is Exception:        # how gmsh's interface reports its errors
                raise MeshingError(f"gmsh could not mesh this shape: {e}") from e
            raise
        finally:
            gmsh.finalize()


def outside(quantity: str, low: float, high: float) -> str:
    """Expression for gmsh: how far a ``quantity`` is from the interval, 0 inside."""
    return f"0.5 * (Fabs({quantity} - {low:.9g}) + Fabs({quantity} - {high:.9g}) - {high - low:.9g})"
