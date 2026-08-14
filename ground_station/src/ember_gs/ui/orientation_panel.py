"""3D rocket orientation view (pyqtgraph.opengl) with a 2D fallback.

The GL path renders a stylized rocket driven by the TELEM_FAST quaternion and
an exaggerated thrust-vector cone driven by the gimbal angles. If OpenGL is
unavailable (context failure, missing driver, headless platform quirks) the
dock swaps in a QPainter artificial-horizon indicator instead — the dock is
never blank and a GL failure never crashes the app.
"""

from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import Qt, QPointF, QRectF, QTimer
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget

from ember_proto import messages as m
from ember_gs.core.attitude import quat_to_euler_deg, quat_to_matrix4

from . import theme

TVC_EXAGGERATION = 4.0  # visual multiplier on gimbal deflection
REDRAW_MS = 33  # ~30 fps; telemetry may arrive at 50 Hz


# --- GL scene construction ---------------------------------------------------


def _mesh_item(gl, md, color, translate_z: float = 0.0):
    if translate_z:
        verts = md.vertexes()
        verts[:, 2] += translate_z
        md.setVertexes(verts)
    item = gl.GLMeshItem(meshdata=md, smooth=False, shader="shaded",
                         color=color, computeNormals=True)
    return item


def _fin_mesh(gl, angle_deg: float):
    """One thin triangular fin in the XZ plane, rotated about Z."""
    a = math.radians(angle_deg)
    ca, sa = math.cos(a), math.sin(a)
    pts = [(0.5, -0.6), (0.5, -2.0), (1.15, -2.0)]  # (radius, z)
    verts = np.array([[r * ca, r * sa, z] for r, z in pts])
    faces = np.array([[0, 1, 2]])
    md = gl.MeshData(vertexes=verts, faces=faces)
    return gl.GLMeshItem(meshdata=md, smooth=False, drawEdges=True,
                         color=(0.12, 0.55, 0.70, 1.0),
                         edgeColor=(0.20, 0.84, 1.00, 1.0),
                         glOptions="opaque")


class _GlRocketView(QWidget):
    """Owns the GLViewWidget and the rocket/thrust items."""

    def __init__(self) -> None:
        super().__init__()
        import pyqtgraph.opengl as gl  # may raise -> caught by OrientationView

        self._gl = gl
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self.view = gl.GLViewWidget()
        self.view.setBackgroundColor(theme.BG)
        self.view.setCameraPosition(distance=13.0, elevation=16.0, azimuth=42.0)
        layout.addWidget(self.view, 1)

        grid = gl.GLGridItem()
        grid.setSize(12, 12)
        grid.setSpacing(1, 1)
        grid.setColor((139, 148, 167, 28))  # TEXT_DIM at low alpha
        self.view.addItem(grid)

        axes = gl.GLAxisItem()
        axes.setSize(1.4, 1.4, 1.4)
        axes.translate(-5.0, -5.0, 0.0)
        self.view.addItem(axes)

        # Rocket in body frame, Z up, roughly centered on its CG (origin).
        body_gray = (0.72, 0.75, 0.80, 1.0)
        accent = (0.20, 0.84, 1.00, 1.0)
        self._rocket_items = []

        body = gl.MeshData.cylinder(rows=1, cols=24, radius=[0.5, 0.5], length=4.0)
        self._rocket_items.append(_mesh_item(gl, body, body_gray, translate_z=-2.0))
        nose = gl.MeshData.cylinder(rows=1, cols=24, radius=[0.5, 0.03], length=1.3)
        self._rocket_items.append(_mesh_item(gl, nose, accent, translate_z=2.0))
        for ang in (0.0, 90.0, 180.0, 270.0):
            self._rocket_items.append(_fin_mesh(gl, ang))
        for item in self._rocket_items:
            self.view.addItem(item)

        # Thrust-vector cone: baked pointing down from the origin; positioned
        # at the rocket base and tilted by the (exaggerated) gimbal angles.
        thrust = gl.MeshData.cylinder(rows=1, cols=16, radius=[0.16, 0.0], length=1.1)
        verts = thrust.vertexes()
        verts[:, 2] = -verts[:, 2]  # point down (-Z)
        thrust.setVertexes(verts)
        self.thrust_item = gl.GLMeshItem(meshdata=thrust, smooth=False, shader="shaded",
                                         color=(1.0, 0.71, 0.33, 1.0), computeNormals=True)
        self.view.addItem(self.thrust_item)

        tvc_lbl = QLabel(f"TVC cone ×{TVC_EXAGGERATION:.0f} · drag to orbit", self.view)
        tvc_lbl.setFont(theme.mono_font(px=10))
        tvc_lbl.setStyleSheet(
            f"color: {theme.WARN}; background: transparent; padding: 4px 8px;")
        tvc_lbl.move(6, 4)
        tvc_lbl.show()

    def set_attitude(self, quat, gimbal_x_deg: float, gimbal_y_deg: float) -> None:
        import pyqtgraph as pg

        rot = quat_to_matrix4(*quat)
        tf = pg.Transform3D(*rot.flatten().tolist())
        for item in self._rocket_items:
            item.setTransform(tf)

        # Thrust cone: body rotation, then offset to the base, then TVC tilt.
        gx = math.radians(gimbal_x_deg * TVC_EXAGGERATION)
        gy = math.radians(gimbal_y_deg * TVC_EXAGGERATION)
        tvc = np.eye(4)
        cx, sx = math.cos(gy), math.sin(gy)  # gimbal Y tilts about X axis
        cy, sy = math.cos(gx), math.sin(gx)  # gimbal X tilts about Y axis
        rot_x = np.array([[1, 0, 0, 0], [0, cx, -sx, 0], [0, sx, cx, 0], [0, 0, 0, 1]])
        rot_y = np.array([[cy, 0, sy, 0], [0, 1, 0, 0], [-sy, 0, cy, 0], [0, 0, 0, 1]])
        trans = np.eye(4)
        trans[2, 3] = -2.0
        mat = rot @ trans @ rot_y @ rot_x @ tvc
        self.thrust_item.setTransform(pg.Transform3D(*mat.flatten().tolist()))


# --- 2D fallback --------------------------------------------------------------


class AttitudeIndicator2D(QWidget):
    """QPainter artificial horizon + mono roll/pitch/yaw readouts."""

    def __init__(self) -> None:
        super().__init__()
        self._euler = (0.0, 0.0, 0.0)  # roll, pitch, yaw deg
        self.setMinimumSize(180, 180)

    def set_euler(self, roll: float, pitch: float, yaw: float) -> None:
        self._euler = (roll, pitch, yaw)
        self.update()

    def paintEvent(self, _event) -> None:  # noqa: N802 (Qt naming)
        roll, pitch, yaw = self._euler
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), QColor(theme.CARD))

        w, h = self.width(), self.height()
        size = min(w, h - 48)
        radius = size * 0.42
        cx, cy = w / 2.0, (h - 40) / 2.0

        circle = QPainterPath()
        circle.addEllipse(QPointF(cx, cy), radius, radius)
        p.save()
        p.setClipPath(circle)
        p.translate(cx, cy)
        p.rotate(-roll)
        # 1 degree of pitch = radius/45 px of horizon shift.
        shift = max(-radius, min(radius, pitch * radius / 45.0))
        sky = QColor(theme.ACCENT_DIM)
        ground = QColor("#1F1A14")
        p.fillRect(QRectF(-radius * 2, -radius * 2, radius * 4, radius * 2 + shift), sky)
        p.fillRect(QRectF(-radius * 2, shift, radius * 4, radius * 2), ground)
        p.setPen(QPen(QColor(theme.TEXT_DIM), 1.5))
        p.drawLine(QPointF(-radius, shift), QPointF(radius, shift))
        # Pitch ladder every 10 deg.
        p.setPen(QPen(QColor(theme.TEXT_DIM), 1.0))
        for step in (-20, -10, 10, 20):
            y = shift + step * radius / 45.0
            p.drawLine(QPointF(-radius * 0.28, y), QPointF(radius * 0.28, y))
        p.restore()

        # Fixed aircraft reference + outer ring.
        p.setPen(QPen(QColor(theme.BORDER), 1.5))
        p.drawEllipse(QPointF(cx, cy), radius, radius)
        p.setPen(QPen(QColor(theme.ACCENT), 2.0))
        p.drawLine(QPointF(cx - radius * 0.35, cy), QPointF(cx - radius * 0.10, cy))
        p.drawLine(QPointF(cx + radius * 0.10, cy), QPointF(cx + radius * 0.35, cy))
        p.drawPoint(QPointF(cx, cy))
        # Roll pointer at the top of the ring.
        a = math.radians(-roll - 90.0)
        p.drawLine(QPointF(cx + radius * 0.92 * math.cos(a), cy + radius * 0.92 * math.sin(a)),
                   QPointF(cx + radius * 1.04 * math.cos(a), cy + radius * 1.04 * math.sin(a)))

        p.setPen(QColor(theme.TEXT))
        p.setFont(theme.mono_font(px=12, weight=500))
        p.drawText(QRectF(0, h - 44, w, 20), Qt.AlignmentFlag.AlignCenter,
                   f"R {roll:+06.1f}°  P {pitch:+06.1f}°  Y {yaw:+06.1f}°")
        p.setPen(QColor(theme.TEXT_DIM))
        p.setFont(theme.mono_font(px=10))
        p.drawText(QRectF(0, h - 24, w, 18), Qt.AlignmentFlag.AlignCenter,
                   "GL unavailable — fallback view")
        p.end()


# --- Dock widget ---------------------------------------------------------------


class OrientationView(QWidget):
    """Hosts the GL rocket view, or the 2D fallback if GL init/draw fails."""

    def __init__(self, win) -> None:
        super().__init__()
        self._quat = (1.0, 0.0, 0.0, 0.0)
        self._gimbal = (0.0, 0.0)
        self._dirty = False
        self._applied: tuple | None = None  # last (quat, gimbal) actually drawn

        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._gl_view: _GlRocketView | None = None
        self._fallback: AttitudeIndicator2D | None = None
        try:
            if not self._context_ok():
                raise RuntimeError("QOpenGLContext.create() failed")
            self._gl_view = _GlRocketView()
            self._layout.addWidget(self._gl_view)
        except Exception:
            self._use_fallback()

        win.bus.telem_fast.connect(self._on_fast)
        self._timer = QTimer(self)
        self._timer.setInterval(REDRAW_MS)  # throttle: never redraw per-frame
        self._timer.timeout.connect(self._apply)
        self._timer.start()

    @property
    def gl_active(self) -> bool:
        return self._gl_view is not None

    @staticmethod
    def _context_ok() -> bool:
        try:
            from PySide6.QtGui import QOpenGLContext

            ctx = QOpenGLContext()
            return bool(ctx.create())
        except Exception:
            return False

    def _use_fallback(self) -> None:
        if self._gl_view is not None:
            self._gl_view.setParent(None)
            self._gl_view.deleteLater()
            self._gl_view = None
        if self._fallback is None:
            self._fallback = AttitudeIndicator2D()
            self._layout.addWidget(self._fallback)

    def _on_fast(self, t: m.TelemFast) -> None:
        self._quat = t.quat
        self._gimbal = (t.gimbal_x / 100.0, t.gimbal_y / 100.0)
        self._dirty = True

    def _apply(self) -> None:
        if not self._dirty:
            return
        # Hidden/tabbed-behind dock: skip the work, stay dirty for showtime.
        if self.visibleRegion().isEmpty():
            return
        if self._applied is not None:
            lq, lg = self._applied
            if (all(abs(a - b) < 1e-4 for a, b in zip(self._quat, lq))
                    and all(abs(a - b) < 1e-3 for a, b in zip(self._gimbal, lg))):
                self._dirty = False
                return
        self._applied = (self._quat, self._gimbal)
        self._dirty = False
        if self._gl_view is not None:
            try:
                self._gl_view.set_attitude(self._quat, *self._gimbal)
            except Exception:
                # Any GL failure downgrades to the 2D indicator, never a crash.
                self._use_fallback()
        if self._fallback is not None:
            self._fallback.set_euler(*quat_to_euler_deg(*self._quat))
