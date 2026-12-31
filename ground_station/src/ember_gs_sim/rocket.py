"""The rocket around the simulated board: on the pad, in a hand, in the air and back on the ground.

Rough, but closed: the thrust passes through the nozzle as the servos and the real linkage have put it, so
the rocket flies upright only if the mount and the calibration that the board believes in are the real ones.

Axes and signs are those of ``ground_station/docs/design.md``. Quaternions are (w, x, y, z), body to world.
"""

from __future__ import annotations

import math
import random
from bisect import bisect_right

G = 9.80665
CHUTE, J6, J7 = 0, 1, 2     # servos, with the numbers of the protocol

BURN = 3.4                  # s
# An F-class motor (80 Ns at most) would take 1.2 kg to some 110 m. This one has 94 Ns, for a flight worth watching.
THRUST = (      # s, N
    (0.0, 0.0), (0.05, 30.0), (0.15, 48.0), (0.35, 46.0), (0.6, 36.0), (1.0, 29.0), (2.0, 25.0), (3.0, 22.0), (3.25, 18.0), (BURN, 0.0),
)
MASS, PROPELLANT = 1.2, 0.06    # kg at launch, and what of it burns
INERTIA = 0.075             # kg m^2 across the long axis
ARM = 0.4                   # m from the nozzle to the centre of mass
AREA = 0.0043               # m^2, a tube of 74 mm
DRAG, SIDE_FORCE = 0.6, 8.0     # coefficients, the second per rad
STATIC_MARGIN = 0.05        # m from the centre of mass to the centre of pressure: hardly stable without the nozzle
RAIL = 1.0                  # m, no turning before that
SINK = 6.0                  # m/s under the parachute
CHUTE_LETS_GO = 118.0       # deg of the servo
SERVO_SPEED = 500.0         # deg/s

# What the nozzle can hang in. XY: J6 deflects it in x and J7 in y. Polar: J6 turns the plane in which J7 tilts it, to both sides.
MOUNTS = ("xy", "polar")
POLAR = {J6: (97.0, 1.0, -1.0), J7: (86.5, 5.2, 1.0)}       # linkages: centre, ratio, sign
POLAR_TURN = (4.0, 176.0)   # deg, all that the servo that turns the plane really reaches; it stalls there
NOZZLE_STOP = {"xy": 7.0, "polar": 9.0}     # deg


class Rocket:
    """A linkage is how a servo and the mount really go together: angle of the mount = sign * (servo - centre) / ratio."""

    def __init__(self, dice: random.Random, linkage_x: tuple[float, float, float], linkage_y: tuple[float, float, float], mount: str = "xy"):
        self._dice = dice
        self._linkages = {"xy": {J6: linkage_x, J7: linkage_y}, "polar": POLAR}
        self.battery = True                     # servos need it
        self._told = [0.0, 0.0, 0.0]            # deg, where the board wants the servos
        self._goal = [0.0, 0.0, 0.0]            # deg, how far towards that they can go
        self.servo = [0.0, 0.0, 0.0]            # deg, where they are
        self.mount = mount
        self._time = 0.0
        self._wind = [dice.uniform(1.5, 3.5) * f(dice.uniform(0, math.tau)) for f in (math.cos, math.sin)]      # m/s
        self._gust = [0.0, 0.0]                 # m/s
        self._upset = [0.0, 0.0]                # rad/s^2, uneven thrust and air
        self.stand_on_pad()

    def stand_on_pad(self) -> None:
        """Upright, with a new motor and a packed parachute."""
        self.airborne = self.spent = self.chute_out = False
        self.height, self._velocity = 0.0, (0.0, 0.0, 0.0)      # m, m/s
        self.attitude, self._heading = (1.0, 0.0, 0.0, 0.0), 0.0
        self.rate = (0.0, 0.0, 0.0)             # rad/s about body axes
        self.force = (0.0, 0.0, G)              # m/s^2, what an accelerometer feels
        self.rough = (0.0, 0.0)                 # deg/s and m/s^2 rms, vibration on top of the noise of the sensors
        self.lean_to = self._lean = (0.0, 0.0)  # deg
        self._lean_speed, self._held, self._tremor = 40.0, False, 0.0       # deg/s, whether by a hand, deg
        self._shaken = self._burning = self._open = 0.0     # s that are left, since ignition, since the parachute came out
        self._rail = RAIL                       # m of it still ahead
        self._strength = self._dice.uniform(0.96, 1.04)     # no two motors are equal

    # --- what the board can do --------------------------------------------------------------

    def drive(self, servo: int, angle: float) -> None:
        """The signal to a servo: go there, in deg."""
        self._told[servo] = angle
        if servo == J6 and self._mount == "polar":
            angle = min(POLAR_TURN[1], max(POLAR_TURN[0], angle))
        self._goal[servo] = angle

    def jump(self) -> None:
        """The servos are where they are to be, because that was long ago."""
        self.servo = list(self._goal)

    # --- what somebody can do ---------------------------------------------------------------

    @property
    def mount(self) -> str:
        return self._mount

    @mount.setter
    def mount(self, kind: str) -> None:
        if kind not in MOUNTS:
            raise ValueError(f"no nozzle mount is called {kind!r}, only {' and '.join(MOUNTS)}")
        self._mount, self.linkage = kind, self._linkages[kind]
        self.drive(J6, self._told[J6])

    def lean(self, x: float, y: float) -> None:
        if not self.airborne:
            self.lean_to, self._lean_speed = (float(x), float(y)), 40.0
            self._held = self.lean_to != (0.0, 0.0)

    def shake(self, seconds: float) -> None:
        if not self.airborne:
            self._shaken = seconds

    def launch(self) -> None:
        if not self.airborne and not self.spent:
            self.airborne = self.spent = True

    # --- what somebody can see --------------------------------------------------------------

    @property
    def moving(self) -> bool:
        """Whether something goes on that takes short steps to follow."""
        return (
            (self.airborne and not self.chute_out) or self._shaken > 0 or self._lean != self.lean_to
            or (self.battery and self.servo != self._goal)
        )

    @property
    def leaning(self) -> tuple[float, float]:
        """Where the nose leans to, deg in body axes."""
        ux, uy, uz = up(self.attitude)
        across = math.hypot(ux, uy)
        size = math.degrees(math.atan2(across, uz))
        return (-ux / across * size, -uy / across * size) if across > 1e-9 else (0.0, 0.0)

    @property
    def nozzle(self) -> tuple[float, float]:
        """Where the horns have put it, deg, with the signs of ``gimbal``. At its stop the rods give way."""
        first, second = (sign * (self.servo[servo] - centre) / ratio for servo, (centre, ratio, sign) in self.linkage.items())
        stop = NOZZLE_STOP[self._mount]
        if self._mount == "polar":
            return polar_nozzle(first, clamp(second, stop))
        return clamp(first, stop), clamp(second, stop)

    # --- time --------------------------------------------------------------------------------

    def step(self, dt: float) -> None:
        self._time += dt
        if self.battery and self.servo != self._goal:
            self.servo = [at + clamp(to - at, SERVO_SPEED * dt) for at, to in zip(self.servo, self._goal)]
        if self.airborne:
            self._fly(dt)
        else:
            self._rest(dt)

    def _rest(self, dt: float) -> None:
        """On the ground, moved by a hand or by nobody."""
        shaking, self._shaken = self._shaken > 0, max(0.0, self._shaken - dt)
        x, y = self._lean
        gap = math.hypot(self.lean_to[0] - x, self.lean_to[1] - y)
        tremor = 1.5 if shaking else 0.25 if gap and self._held else 0.06 if self._held else 0.0     # deg
        if not gap and tremor == self._tremor == 0.0:
            self.rate, self.rough = (0.0, 0.0, 0.0), (0.0, 0.0)
            self.force = tuple(G * u for u in up(self.attitude))
            return
        if gap:
            part = min(1.0, self._lean_speed * dt / gap)
            self._lean = self.lean_to if part == 1.0 else (x + part * (self.lean_to[0] - x), y + part * (self.lean_to[1] - y))
        self._tremor += (tremor - self._tremor) * min(1.0, 10.0 * dt)
        if self._tremor < 1e-3:
            self._tremor = 0.0
        t = self._time * (4.0 if shaking else 1.0)
        before, (x, y) = self.attitude, self._lean
        self.attitude = _leaned(x + self._tremor * math.sin(8.1 * t), y + self._tremor * math.sin(9.7 * t + 1.0), self._heading)
        self.rate = _rate_between(before, self.attitude, dt)
        lift = 12.0 + 1.5 * self._dice.gauss(0, 1) if shaking else 0.0
        self.force = tuple((G + lift) * u for u in up(self.attitude))
        self.rough = (3.0, 1.0) if shaking else (0.3, 0.1)

    def _fly(self, dt: float) -> None:
        q, (wx, wy, wz) = self.attitude, self.rate
        self._burning += dt
        thrust, mass = self._strength * _thrust(self._burning), MASS - PROPELLANT * min(1.0, self._burning / BURN)
        gauss = self._dice.gauss
        for k in (0, 1):
            self._gust[k] += -self._gust[k] * dt / 1.5 + 0.7 * math.sqrt(2 * dt / 1.5) * gauss(0, 1)
            self._upset[k] += -self._upset[k] * dt / 0.3 + (0.4 + 0.08 * thrust) * math.sqrt(2 * dt / 0.3) * gauss(0, 1)

        if self._rail > 0.0 and self._burning < BURN:
            ux, uy, uz = up(q)
            pull = max(0.0, thrust / mass - G * uz)
            speed = math.hypot(*self._velocity) + pull * dt
            self._rail -= speed * dt
            self._velocity = to_world(q, 0.0, 0.0, speed)
            self.height = max(0.0, self.height + self._velocity[2] * dt)
            self.force, self.rate, self.rough = (G * ux, G * uy, G * uz + pull), (0.0, 0.0, 0.0), (1.0, 2.0)
            return

        vx, vy, vz = self._velocity
        # m/s, the rocket through the air, in body axes
        ax, ay, az = to_body(q, vx - self._wind[0] - self._gust[0], vy - self._wind[1] - self._gust[1], vz)
        fast = math.sqrt(ax * ax + ay * ay + az * az)
        if self.chute_out:
            self._open += dt
            drag = min(G * min(1.0, self._open / 0.6) * fast / SINK**2, 0.5 / dt)       # 1/s, never more than would stop it within the step
            fx, fy, fz = -drag * ax, -drag * ay, -drag * az
            # It hangs from its nose and swings. Up, seen from the body, is where the line pulls the nose.
            ux, uy, _ = up(q)
            bx, by, bz = 4.8 * -uy - 0.35 * wx + self._upset[0], 4.8 * ux - 0.35 * wy + self._upset[1], 0.4 * (0.5 - wz)
            self.rough = (1.0, 0.4)
        else:
            gx, gy = map(math.radians, self.nozzle)
            press = 0.5 * 1.2 * AREA * fast             # N per m/s
            fx = (-thrust * math.sin(gx) - press * SIDE_FORCE * ax) / mass
            fy = (thrust * math.sin(gy) - press * SIDE_FORCE * ay) / mass
            fz = (thrust * math.cos(gx) * math.cos(gy) - press * DRAG * az) / mass
            turn, damp = press * SIDE_FORCE * STATIC_MARGIN / INERTIA, 0.02 * fast
            bx = ARM * thrust * math.sin(gy) / INERTIA - turn * ay - damp * wx + self._upset[0]
            by = ARM * thrust * math.sin(gx) / INERTIA + turn * ax - damp * wy + self._upset[1]
            bz = 0.05 * fast * (0.3 - wz)
            self.rough = (1.5, 2.5) if thrust else (0.4, 0.02 + 0.004 * fast)
        self.force = (fx, fy, fz)
        self.rate = wx, wy, wz = wx + bx * dt, wy + by * dt, wz + bz * dt
        cx, cy, cz = to_world(q, fx, fy, fz)
        self._velocity = vx + cx * dt, vy + cy * dt, vz + (cz - G) * dt
        self.height += self._velocity[2] * dt
        self.attitude = turned(q, wx, wy, wz, dt)

        self.chute_out = self.chute_out or self.servo[CHUTE] > CHUTE_LETS_GO
        if self.height <= 0.0 and self._velocity[2] < 0.0:
            self._hit_ground()

    def _hit_ground(self) -> None:
        """One jolt, then it falls over and lies there."""
        jolt = math.hypot(*self._velocity) / 0.02
        self.force = (0.3 * jolt, 0.2 * jolt, 0.9 * jolt)
        self.airborne, self.height, self._velocity = False, 0.0, (0.0, 0.0, 0.0)
        x, y = self._lean = self.leaning
        w, qx, qy, qz = _leaned(x, y, 0.0)
        w, _, _, z = _times(self.attitude, (w, -qx, -qy, -qz))
        self._heading = 2 * math.atan2(z, w)
        size = math.hypot(x, y)
        self.lean_to = (round(88.0 * x / size, 1), round(88.0 * y / size, 1)) if size else (88.0, 0.0)
        self._lean_speed, self._held, self._tremor = 150.0, False, 0.0


def _thrust(t: float) -> float:
    """N at ``t`` s after ignition."""
    if t >= BURN:
        return 0.0
    k = bisect_right(THRUST, (t, math.inf))
    (t0, f0), (t1, f1) = THRUST[k - 1], THRUST[k]
    return f0 + (f1 - f0) * (t - t0) / (t1 - t0)


def clamp(value: float, limit: float) -> float:
    return -limit if value < -limit else limit if value > limit else value


def polar_nozzle(turn: float, tilt: float) -> tuple[float, float]:
    """x and y, with the signs of ``gimbal``, of a nozzle tilted towards ``turn``, which counts from body +x towards +y. All in deg."""
    r = math.radians(turn)
    return tilt * math.cos(r), -tilt * math.sin(r)


# --- rotations --------------------------------------------------------------------------------


def up(q: tuple) -> tuple[float, float, float]:
    """World z in body axes."""
    w, x, y, z = q
    return 2 * (x * z - w * y), 2 * (w * x + y * z), 1 - 2 * (x * x + y * y)


def to_world(q: tuple, a: float, b: float, c: float) -> tuple[float, float, float]:
    w, x, y, z = q
    p, r, s = 2 * (y * c - z * b), 2 * (z * a - x * c), 2 * (x * b - y * a)
    return a + w * p + y * s - z * r, b + w * r + z * p - x * s, c + w * s + x * r - y * p


def to_body(q: tuple, a: float, b: float, c: float) -> tuple[float, float, float]:
    return to_world((-q[0], q[1], q[2], q[3]), a, b, c)


def turned(q: tuple, wx: float, wy: float, wz: float, dt: float) -> tuple[float, float, float, float]:
    """``q`` after turning at these rates about its own axes, rad/s."""
    h = 0.5 * dt
    w, x, y, z = _times(q, (1.0, h * wx, h * wy, h * wz))
    n = 1 / math.sqrt(w * w + x * x + y * y + z * z)
    return w * n, x * n, y * n, z * n


def _times(p: tuple, q: tuple) -> tuple[float, float, float, float]:
    a, b, c, d = p
    w, x, y, z = q
    return a * w - b * x - c * y - d * z, a * x + b * w + c * z - d * y, a * y - b * z + c * w + d * x, a * z + b * y - c * x + d * w


def _leaned(x: float, y: float, heading: float) -> tuple[float, float, float, float]:
    """Attitude with the nose leaned to (x, y) deg in body axes: to the side of +x is a turn about +y."""
    size = math.radians(math.hypot(x, y))
    along = math.radians(1) * math.sin(size / 2) / size if size else 0.0
    return _times((math.cos(heading / 2), 0.0, 0.0, math.sin(heading / 2)), (math.cos(size / 2), -y * along, x * along, 0.0))


def _rate_between(before: tuple, after: tuple, dt: float) -> tuple[float, float, float]:
    """rad/s about body axes."""
    w, x, y, z = _times((before[0], -before[1], -before[2], -before[3]), after)
    scale = math.copysign(2 / dt, w)
    return scale * x, scale * y, scale * z
