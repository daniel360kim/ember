"""C++ versions of the classical controllers that a residual policy can correct.

Each function adds the steps of one controller to a program. It finds the attitude ``error``, which
is minus the tilt, and leaves its command, the angles ``(dx, dy)`` in rad, in ``nozzle``.
"""

from __future__ import annotations

import math
from typing import Callable

import torch

from ..control.base import Controller, ZeroController
from ..control.guidance import AttitudeProfile
from ..control.indi import IndiController
from ..control.linearize import ServoObserver
from ..control.lqr import LqrController
from ..control.pid import PidController
from ..core.interp import Table1D
from .cpp_code import Code, Member, NotExportable


def add_controller(code: Code, controller: Controller) -> None:
    try:
        add = _CONTROLLERS[type(controller)]
    except KeyError:
        raise NotExportable(f"the policy corrects a {type(controller).__name__}, of which there is no C++ version; "
                            "correct a 'pid', 'lqr' or 'indi' controller instead") from None
    add(code, controller)


def add_schedule(code: Code, name: str, table: Table1D, comment: str) -> None:
    """Numbers against time for ``Interpolate(name, nameStart, nameRate, time, out)``."""
    axis = table.axis
    if not axis.uniform or table.method != "linear":
        raise NotExportable(f"the table {name} is not made of evenly spaced straight pieces, which is all its C++ version can read")
    code.uses("Interpolate")
    code.constant(f"{name}Start", axis.x0, "s, first row")
    code.constant(f"{name}Rate", axis.inv_step, "rows per second")
    code.table(name, table.y, f"{comment}, against time.")


def reference_rate(code: Code) -> tuple[str, str]:
    """Body rate about x and y at which the wanted attitude turns, rad/s."""
    moves = isinstance(code.surroundings.guidance, AttitudeProfile)
    return ("wanted_rate[0]", "wanted_rate[1]") if moves else ("0.0f", "0.0f")


def _nothing(code: Code, controller: ZeroController) -> None:
    code.step("nozzle[0] = nozzle[1] = 0.0f;")


def _pid(code: Code, pid: PidController) -> None:
    code.remember("pid_integral", 2, "rad")
    code.remember("pid_tilt", 2, "in the run before, rad")
    code.constant("kKp", pid.kp.item(), "nozzle angle per tilt")
    code.constant("kKi", pid.ki.item(), "per tilt and second")
    code.constant("kKd", pid.kd.item(), "per tilt rate")
    code.constant("kPeriod", pid.dt, "s")
    code.constant("kPidIntegralLimit", pid.integral_limit, "rad")
    code.constant("kPidLimit", pid.limit, "rad")
    gain = ""
    if pid.schedule is not None:
        code.needs_time()
        add_schedule(code, "kGain", pid.schedule, "Factor on the gains of the PID")
        code.step("float gain[1];\nInterpolate(kGain, kGainStart, kGainRate, time, gain);")
        gain = "gain[0] * "
    code.step("""
        // PID on the sine of the tilt, as in ember_sim.control.pid.
        for (int i = 0; i < 2; ++i) {
          const float tilt = -cos_half * error[i];
          const float grown = m.pid_integral[i] - @gain@kKi * kPeriod * tilt;
          m.pid_integral[i] = std::clamp(grown, -kPidIntegralLimit, kPidIntegralLimit);
          const float tilt_rate = m.running ? (tilt - m.pid_tilt[i]) / kPeriod : 0.0f;
          m.pid_tilt[i] = tilt;
          const float push = m.pid_integral[i] - @gain@(kKp * tilt + kKd * tilt_rate);
          nozzle[1 - i] = std::clamp(i == 0 ? push : -push, -kPidLimit, kPidLimit);
        }
        """, gain=gain)


def _lqr(code: Code, lqr: LqrController) -> None:
    states, observer = len(lqr.states), lqr.observer
    code.reads("gyro_rps")
    code.needs_time()
    code.remember("lqr_integral", 2, "of the tilt, rad s")
    code.constant("kPeriod", lqr.dt, "s")
    code.constant("kLqrIntegralLimit", lqr.integral_limit, "rad s")
    add_schedule(code, "kLqrGain", lqr.table, "Gains of the LQR for the nozzle angle toward x, then for that toward y")
    code.multiply_adds += 2 * states
    rate = reference_rate(code)
    code.step("""
        // Time-varying LQR, as in ember_sim.control.lqr.
        float state[@states@] = {-error[0], -error[1]};
        state[2] = in.gyro_rps[0] - @rate_x@;
        state[3] = in.gyro_rps[1] - @rate_y@;
        std::copy(std::begin(m.lqr_integral), std::end(m.lqr_integral), state + 4);@servo@
        float gain[@gains@];
        Interpolate(kLqrGain, kLqrGainStart, kLqrGainRate, time, gain);
        for (int i = 0; i < 2; ++i) {
          nozzle[i] = 0.0f;
          for (int j = 0; j < @states@; ++j)
            nozzle[i] -= gain[@states@ * i + j] * state[j];
          const float grown = m.lqr_integral[i] - kPeriod * error[i];
          m.lqr_integral[i] = std::clamp(grown, -kLqrIntegralLimit, kLqrIntegralLimit);
        }
        """, states=states, gains=2 * states, rate_x=rate[0], rate_y=rate[1],
              servo=f"\nstd::copy(std::begin(m.servo), std::end(m.servo), state + 6);\nstd::copy(m.sent, m.sent + {states - 10}, state + 10);" if observer else "")
    if observer:
        _servo_observer(code, observer)
        code.step("TrackServo(nozzle);")


def _indi(code: Code, indi: IndiController) -> None:
    code.reads("gyro_rps")
    code.needs_time()
    code.remember("indi_state", 4, "in the run before, see Run()")
    code.memory.append(Member("float filter[2][4] = {}", "of the low-pass", 32))
    code.constant("kPeriod", indi.dt, "s")
    code.constant("kAttitudeBandwidth", indi.attitude_bandwidth, "rad/s")
    code.constant("kRateBandwidth", indi.rate_bandwidth, "rad/s")
    code.table("kFilterB", indi.numerator, "Low-pass for angular acceleration and deflection.")
    code.table("kFilterA", indi.denominator)
    add_schedule(code, "kEffectiveness", indi.effectiveness, "Angular acceleration per radian of nozzle angle, rad/s^2")
    _servo_observer(code, indi.observer)
    rate = reference_rate(code)
    code.step("""
        // Incremental dynamic inversion, as in ember_sim.control.indi, on the body rates and the nozzle
        // angles that turn the rocket about body x and y, which are dy and -dx.
        const float state[4] = {in.gyro_rps[0], in.gyro_rps[1], m.servo[1], -m.servo[0]};
        float smooth[4];  // angular acceleration instead of the rates
        for (int i = 0; i < 4; ++i) {
          const float change = m.running ? (state[i] - m.indi_state[i]) / kPeriod : 0.0f;
          const float raw = i < 2 ? change : 0.5f * (state[i] + m.indi_state[i]);
          smooth[i] = kFilterB[0] * raw + m.filter[0][i];
          m.filter[0][i] = kFilterB[1] * raw - kFilterA[0] * smooth[i] + m.filter[1][i];
          m.filter[1][i] = kFilterB[2] * raw - kFilterA[1] * smooth[i];
          m.indi_state[i] = state[i];
        }
        float effectiveness[2];
        Interpolate(kEffectiveness, kEffectivenessStart, kEffectivenessRate, time, effectiveness);
        const float reference_rate[2] = {@rate_x@, @rate_y@};
        for (int i = 0; i < 2; ++i) {
          const float rate = reference_rate[i] + kAttitudeBandwidth * error[i];
          const float acceleration = kRateBandwidth * (rate - in.gyro_rps[i]);
          const float push = smooth[2 + i] + (acceleration - smooth[i]) / effectiveness[i];
          nozzle[1 - i] = i == 0 ? push : -push;
        }
        TrackServo(nozzle);
        """, rate_x=rate[0], rate_y=rate[1])


def _servo_observer(code: Code, observer: ServoObserver) -> None:
    """Adds ``TrackServo(command)``, which keeps ``m.servo``, angles and rates of the nozzle, and ``m.sent``, the commands under way."""
    commands, slews = len(observer.taps), math.isfinite(observer.reach)
    code.uses("Multiply")
    code.remember("servo", 4, "angles of the nozzle, rad, and their rates")
    code.remember("sent", 2 * commands, "commands to it, newest first, rad")
    code.constant("kServoLimit", observer.limit, "rad")
    code.table("kServoShare", observer.taps[:, 0], "Share of each command, newest first, in what reaches the servo during a run.")
    code.table("kServoStep", torch.cat([observer.step, observer.drive]).T, "What a run makes of angles, rates and command of the servo.")
    code.multiply_adds += 24
    slewing = ""
    if slews:
        code.constant("kServoReach", observer.reach, "rad, from here on it turns at top speed")
        code.table("kServoSlew", torch.cat([observer.slewing_step, observer.slewing_drive]).T, "The same for a servo that turns at its top speed.")
        code.multiply_adds += 24
        slewing = """

  // Far from its target it turns at its top speed instead.
  const float missing[2] = {state[4] - m.servo[0], state[5] - m.servo[1]};
  state[4] = std::clamp(missing[0], -kServoReach, kServoReach);
  state[5] = std::clamp(missing[1], -kServoReach, kServoReach);
  float slewed[4];
  Multiply(kServoSlew, state, slewed);
  for (int i = 0; i < 4; ++i) {
    if (std::abs(missing[i % 2]) > kServoReach)
      next[i] = slewed[i];
  }"""
    code.method("void TrackServo(const float (&command)[2]);", """
// Works out where the nozzle is from what it was sent, because servos do not report back.
void @cls@::TrackServo(const float (&command)[2]) {
  Memory& m = memory_;
  std::copy_backward(m.sent, std::end(m.sent) - 2, std::end(m.sent));
  float state[6] = {m.servo[0], m.servo[1], m.servo[2], m.servo[3]};
  for (int i = 0; i < 2; ++i) {
    m.sent[i] = std::clamp(command[i], -kServoLimit, kServoLimit);
    for (int k = 0; k < @commands@; ++k)
      state[4 + i] += kServoShare[k] * m.sent[2 * k + i];
  }
  float next[4];
  Multiply(kServoStep, state, next);@slewing@
  std::copy(std::begin(next), std::end(next), m.servo);
}
""", commands=commands, slewing=slewing)


_CONTROLLERS: dict[type[Controller], Callable[[Code, Controller], None]] = {
    ZeroController: _nothing, PidController: _pid, LqrController: _lqr, IndiController: _indi,
}
