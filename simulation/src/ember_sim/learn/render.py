"""Pictures of a flying rocket, drawn in software.

A camera follows the rocket at constant distance and looks north along the horizon. The grid on
the ground has 10 m squares and shows height and drift, the numbers in the corner say the rest.
Nothing here needs a display except :class:`Window`.
"""

from __future__ import annotations

import math
import warnings
from typing import Mapping, Sequence

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon, Rectangle
from scipy.spatial.transform import Rotation

# Colours of web/src/styles/tokens.css
_SKY, _GROUND, _GRID, _PAD = "#11151E", "#0B0E14", "#232A38", "#33D6FF"
_BODY, _NOSE, _TRAIL, _PLUME, _CORE, _TEXT = "#E6EAF2", "#8B94A7", "#8B94A7", "#FF7A2E", "#FFB454", "#E6EAF2"

_SQUARE = 10.0          # m, side of a grid square
_NEAR = 0.3             # m, nothing closer to the camera is drawn
_FINEST = 0.012         # half picture heights between two lines of the grid; closer ones would merge into a band
_FIELD = math.tan(math.radians(20.0))   # half the height of the picture at unit distance
_PLUME_LENGTH = 0.8     # rocket lengths at full thrust
_TRAIL_POINTS = 400


class Renderer:
    """Draws one rocket at a time.

    Args:
        length, diameter: of the rocket, m.
        full_thrust: thrust with the longest plume, N.
        size: width and height of the picture in pixels.
    """

    def __init__(self, length: float, diameter: float, full_thrust: float, *, size: tuple[int, int] = (640, 480)):
        self.length, self.diameter, self.full_thrust = length, diameter, max(full_thrust, 1e-6)
        self.distance = 5.0 * length
        width, height = size
        figure = Figure(figsize=(width / 100, height / 100), dpi=100, facecolor=_SKY)
        self._canvas = FigureCanvasAgg(figure)
        axes = figure.add_axes((0, 0, 1, 1), xlim=(-width / height, width / height), ylim=(-1, 1), frame_on=False, xticks=[], yticks=[])
        edge = width / height
        axes.add_patch(Rectangle((-edge, -1), 2 * edge, 1, color=_GROUND, zorder=0))
        self._grid = axes.add_collection(LineCollection([], colors=_GRID, linewidths=0.8, zorder=1))
        self._pad = axes.add_patch(Polygon([(0, 0)] * 3, closed=True, fill=False, edgecolor=_PAD, linewidth=1.2, zorder=2))
        self._trail = axes.add_line(Line2D([], [], color=_TRAIL, linewidth=1.0, alpha=0.7, zorder=3))
        shape = lambda color, order: axes.add_patch(Polygon([(0, 0)] * 3, closed=True, color=color, linewidth=0, zorder=order))  # noqa: E731
        self._plume, self._core = shape(_PLUME, 4), shape(_CORE, 5)
        self._body, self._nose = shape(_BODY, 6), shape(_NOSE, 7)
        self._text = axes.text(-edge + 0.06, 0.94, "", color=_TEXT, family="monospace", fontsize=10, va="top", zorder=8)

    def frame(self, position: np.ndarray, quaternion: np.ndarray, gimbal: np.ndarray, thrust: float, cg: float,
              *, trail: Sequence[np.ndarray] = (), telemetry: Mapping[str, str] | None = None) -> np.ndarray:
        """One picture, (height, width, 3) uint8.

        Args:
            position: centre of mass, m, ENU.
            quaternion: body to world, scalar last.
            gimbal: nozzle deflection toward body x and y, rad.
            cg: m from the aft end to the centre of mass.
            trail: earlier positions, oldest first.
            telemetry: lines of text, label to value.
        """
        turn = Rotation.from_quat(quaternion)
        axis = turn.apply([0.0, 0.0, 1.0])
        aft = position - cg * axis
        eye = aft + 0.5 * self.length * axis + np.array([0.0, -self.distance, 0.0])
        eye[2] = max(eye[2], 0.1 * self.length)     # not below the ground

        see = lambda points: _project(np.atleast_2d(points) - eye)  # noqa: E731
        self._grid.set_segments(_ground_lines(eye))
        self._pad.set_xy(see(_circle(1.0)))
        path = np.array([*trail[:: max(1, len(trail) // _TRAIL_POINTS)], position])
        path = path[path[:, 1] - eye[1] > _NEAR]
        self._trail.set_data(*see(path).T)

        shoulder = 0.84 * self.length
        self._body.set_xy(self._tube(see, aft, axis, [(0.0, 1.0), (shoulder, 1.0)]))
        self._nose.set_xy(self._tube(see, aft, axis, [(shoulder, 1.0), (0.93 * self.length, 0.62), (self.length, 0.0)]))
        dx, dy = gimbal
        jet = turn.apply([-math.sin(dx), -math.sin(dy) * math.cos(dx), -math.cos(dy) * math.cos(dx)])
        reach = _PLUME_LENGTH * self.length * min(thrust / self.full_thrust, 1.2)
        for shape, size in ((self._plume, 1.0), (self._core, 0.5)):
            shape.set_xy(self._tube(see, aft, jet, [(0.0, 0.5 * size), (0.3 * reach * size, 0.8 * size), (reach * size, 0.0)]))
            shape.set_visible(reach > 0.02 * self.length)
        self._text.set_text("\n".join(f"{name:<9}{value:>9}" for name, value in (telemetry or {}).items()))
        self._canvas.draw()
        return np.asarray(self._canvas.buffer_rgba())[..., :3].copy()

    def _tube(self, see, start: np.ndarray, axis: np.ndarray, outline: Sequence[tuple[float, float]]) -> np.ndarray:
        """Silhouette of a body of revolution; ``outline`` gives (distance along the axis, radius over the rocket's)."""
        centre = see(np.array([start + s * axis for s, _ in outline]))
        toward = centre[-1] - centre[0]
        size = np.hypot(*toward)
        across = np.array([-toward[1], toward[0]]) / size if size > 1e-6 else np.array([1.0, 0.0])
        radius = np.array([[r * 0.5 * self.diameter / (self.distance * _FIELD)] for _, r in outline])
        return np.concatenate([centre + radius * across, (centre - radius * across)[::-1]])


def _project(p: np.ndarray) -> np.ndarray:
    """Points (N, 3) relative to the camera, which looks north, to picture coordinates with height -1 to 1."""
    depth = np.maximum(p[:, 1], _NEAR)
    return np.stack([p[:, 0], p[:, 2]], axis=1) / (depth * _FIELD)[:, None]


def _circle(radius: float) -> np.ndarray:
    a = np.linspace(0.0, 2 * np.pi, 33)
    return radius * np.stack([np.cos(a), np.sin(a), 0 * a], axis=1)


def _ground_lines(eye: np.ndarray) -> list[np.ndarray]:
    """The grid on the ground as seen from ``eye``: lines to the north and lines to the east."""
    far = max(math.sqrt(eye[2] * _SQUARE / (_FINEST * _FIELD)), 2 * _SQUARE)
    north = np.arange(math.ceil((eye[1] + _NEAR) / _SQUARE), (eye[1] + far) // _SQUARE + 1) * _SQUARE
    east = (np.round(eye[0] / _SQUARE) + np.arange(-30, 31)) * _SQUARE
    ends = [((e, eye[1] + _NEAR, 0.0), (e, eye[1] + far, 0.0)) for e in east] + [((east[0], n, 0.0), (east[-1], n, 0.0)) for n in north]
    points = _project(np.array(ends).reshape(-1, 3) - eye)
    return list(points.reshape(-1, 2, 2))


class Window:
    """Shows pictures on the screen, through whatever window system matplotlib finds."""

    def __init__(self, title: str):
        import matplotlib.pyplot as plt

        self._plt = plt
        self._figure, self._image = plt.figure(title, frameon=False), None
        if getattr(self._figure.canvas, "required_interactive_framework", None) is None:
            warnings.warn("there is no display to open a window on, so nothing is shown; render_mode='rgb_array' gives pictures as arrays", stacklevel=2)
            self.close()

    def show(self, frame: np.ndarray) -> None:
        if self._figure is None:
            return
        if self._image is None:
            self._image = self._figure.add_axes((0, 0, 1, 1), frame_on=False, xticks=[], yticks=[]).imshow(frame)
            self._figure.show()
        self._image.set_data(frame)
        self._figure.canvas.draw_idle()
        self._figure.canvas.flush_events()

    def close(self) -> None:
        if self._figure is not None:
            self._plt.close(self._figure)
            self._figure = None
