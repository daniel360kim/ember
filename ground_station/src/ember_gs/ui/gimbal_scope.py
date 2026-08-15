"""Gimbal/TVC scope: circular deflection display + optional jog input.

Shows the actual gimbal deflection as an accent-cyan dot with a ~1 s fading
trail, and the commanded target as a hollow amber ring. In interactive mode
(Tools panel, disarmed only) clicking/dragging inside the scope sends live
CMD_GIMBAL_JOG updates; releasing inside the deadzone re-centers, and a
double-click always re-centers.
"""

from __future__ import annotations

import time
from collections import deque

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QWidget

from . import theme

LIMIT_DEG = 5.0     # firmware clamps gimbal deflection to +/-5 deg
TRAIL_S = 1.0       # trail length in seconds
DEADZONE_DEG = 0.2  # release closer than this to center -> snap to zero


def deg_to_px(x_deg: float, y_deg: float, radius_px: float,
              limit_deg: float = LIMIT_DEG) -> tuple[float, float]:
    """Map a gimbal deflection to pixel offsets from the scope center.

    +X deg is right, +Y deg is up (screen y grows down). Deflections beyond
    the limit are clamped radially so the marker stays on the outer ring."""
    mag = (x_deg * x_deg + y_deg * y_deg) ** 0.5
    if mag > limit_deg > 0:
        scale = limit_deg / mag
        x_deg, y_deg = x_deg * scale, y_deg * scale
    k = radius_px / limit_deg
    return (x_deg * k, -y_deg * k)


def px_to_deg(dx_px: float, dy_px: float, radius_px: float,
              limit_deg: float = LIMIT_DEG) -> tuple[float, float]:
    """Inverse of deg_to_px (also radially clamped to the limit)."""
    if radius_px <= 0:
        return (0.0, 0.0)
    x = dx_px * limit_deg / radius_px
    y = -dy_px * limit_deg / radius_px
    mag = (x * x + y * y) ** 0.5
    if mag > limit_deg:
        scale = limit_deg / mag
        x, y = x * scale, y * scale
    return (x, y)


class GimbalScope(QWidget):
    jog = Signal(float, float)        # live drag (fire-and-forget sends)
    jog_final = Signal(float, float)  # release/center (tracked send, acked)

    def __init__(self, interactive: bool = False) -> None:
        super().__init__()
        self._interactive = interactive
        self._input_enabled = False
        self._actual = (0.0, 0.0)
        self._cmd: tuple[float, float] | None = None
        self._trail: deque[tuple[float, float, float]] = deque(maxlen=120)
        self._dragging = False
        self._last_emit = 0.0
        self._dirty = False
        self.setMinimumSize(160, 180)
        if interactive:
            self.setCursor(Qt.CursorShape.CrossCursor)
        # Telemetry pushes set_actual at up to 50 Hz; repainting per call
        # floods the event loop. Repaint from a ~30 fps timer instead, and
        # only while the widget is actually visible.
        self._repaint_timer = QTimer(self)
        self._repaint_timer.setInterval(33)
        self._repaint_timer.timeout.connect(self._maybe_repaint)
        self._repaint_timer.start()

    # -- data ------------------------------------------------------------

    def set_actual(self, x_deg: float, y_deg: float) -> None:
        self._actual = (x_deg, y_deg)
        self._trail.append((time.monotonic(), x_deg, y_deg))
        self._dirty = True

    def set_command(self, x_deg: float, y_deg: float) -> None:
        self._cmd = (x_deg, y_deg)
        self._dirty = True

    def clear_command(self) -> None:
        """Remove the commanded-target marker (e.g. on a new connection)."""
        self._cmd = None
        self._dirty = True

    def _maybe_repaint(self) -> None:
        # `self._trail` keeps the fade animating for ~1 s after the last point.
        if (self._dirty or self._trail) and not self.visibleRegion().isEmpty():
            self._dirty = False
            self.update()

    def set_input_enabled(self, enabled: bool) -> None:
        self._input_enabled = enabled
        if self._interactive:
            self.setCursor(Qt.CursorShape.CrossCursor if enabled
                           else Qt.CursorShape.ForbiddenCursor)

    # -- geometry ----------------------------------------------------------

    def _scope(self) -> tuple[QPointF, float]:
        w, h = self.width(), self.height()
        radius = max(10.0, min(w, h - 26) / 2.0 - 12.0)
        return QPointF(w / 2.0, (h - 22) / 2.0), radius

    # -- painting ----------------------------------------------------------

    def paintEvent(self, _event) -> None:  # noqa: N802 (Qt naming)
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), QColor(theme.CARD))
        center, radius = self._scope()

        # Concentric 1-degree rings, outer ring = the +/-5 deg limit.
        ring = QColor(theme.BORDER)
        ring.setAlpha(110)
        p.setPen(QPen(ring, 1.0))
        for d in range(1, int(LIMIT_DEG)):
            r = radius * d / LIMIT_DEG
            p.drawEllipse(center, r, r)
        p.setPen(QPen(QColor(theme.BORDER), 1.5))
        p.drawEllipse(center, radius, radius)

        # Crosshair.
        cross = QColor(theme.BORDER)
        cross.setAlpha(150)
        p.setPen(QPen(cross, 1.0))
        p.drawLine(QPointF(center.x() - radius, center.y()),
                   QPointF(center.x() + radius, center.y()))
        p.drawLine(QPointF(center.x(), center.y() - radius),
                   QPointF(center.x(), center.y() + radius))

        # Limit label.
        p.setPen(QColor(theme.TEXT_DIM))
        p.setFont(theme.mono_font(px=9))
        p.drawText(QRectF(center.x() + radius * 0.55, center.y() - radius,
                          radius * 0.6, 14),
                   Qt.AlignmentFlag.AlignRight, f"±{LIMIT_DEG:.0f}°")

        # Fading trail of recent actual positions.
        now = time.monotonic()
        while self._trail and now - self._trail[0][0] > TRAIL_S:
            self._trail.popleft()
        accent = QColor(theme.ACCENT)
        p.setPen(Qt.PenStyle.NoPen)
        for ts, x, y in self._trail:
            age = (now - ts) / TRAIL_S  # 0 new .. 1 old
            accent.setAlpha(int(140 * (1.0 - age)))
            p.setBrush(accent)
            dx, dy = deg_to_px(x, y, radius)
            p.drawEllipse(QPointF(center.x() + dx, center.y() + dy), 2.5, 2.5)

        # Commanded target: hollow amber ring.
        if self._cmd is not None:
            dx, dy = deg_to_px(*self._cmd, radius)
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(QColor(theme.WARN), 1.6))
            p.drawEllipse(QPointF(center.x() + dx, center.y() + dy), 6.0, 6.0)

        # Actual: filled accent dot.
        dx, dy = deg_to_px(*self._actual, radius)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(theme.ACCENT))
        p.drawEllipse(QPointF(center.x() + dx, center.y() + dy), 4.5, 4.5)

        # Mono readout under the scope.
        x, y = self._actual
        p.setPen(QColor(theme.TEXT))
        p.setFont(theme.mono_font(px=12, weight=500))
        p.drawText(QRectF(0, self.height() - 20, self.width(), 18),
                   Qt.AlignmentFlag.AlignCenter, f"X {x:+.2f}°  Y {y:+.2f}°")
        p.end()

    # -- interaction ---------------------------------------------------------

    def _emit_from_pos(self, pos, *, force: bool = False) -> None:
        now = time.monotonic()
        if not force and now - self._last_emit < 0.033:
            return  # throttle live-drag jogs to ~30 Hz
        self._last_emit = now
        center, radius = self._scope()
        x, y = px_to_deg(pos.x() - center.x(), pos.y() - center.y(), radius)
        self.jog.emit(x, y)

    def mousePressEvent(self, event) -> None:  # noqa: N802 (Qt naming)
        if self._interactive and self._input_enabled:
            self._dragging = True
            self._emit_from_pos(event.position(), force=True)
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802 (Qt naming)
        if self._dragging:
            self._emit_from_pos(event.position())
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802 (Qt naming)
        if self._dragging:
            self._dragging = False
            center, radius = self._scope()
            pos = event.position()
            x, y = px_to_deg(pos.x() - center.x(), pos.y() - center.y(), radius)
            if (x * x + y * y) ** 0.5 < DEADZONE_DEG:
                self.jog_final.emit(0.0, 0.0)  # release near center -> snap to zero
            else:
                self.jog_final.emit(x, y)  # release outside deadzone keeps it
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802 (Qt naming)
        if self._interactive and self._input_enabled:
            self._dragging = False
            self.jog_final.emit(0.0, 0.0)
        super().mouseDoubleClickEvent(event)
