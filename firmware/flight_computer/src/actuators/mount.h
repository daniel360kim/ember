// Where the nozzle is and where J6 and J7 have to stand for it, for both kinds
// of mount. Pure — no Arduino.h, no heap; unit-tested on native. GimbalServos
// (servos.h) puts the angles on the pins.
//
// Everything above this file, from the controller to telemetry, counts the
// deflection of the nozzle in x_deg and y_deg whatever it hangs in; signs per
// control/pid_controller.h. In body axes it takes the end of the nozzle to
// p = [x, -y].
//
// XY mount: J6 deflects the nozzle in x, J7 in y.
//
// Polar mount: J6 turns the plane in which J7 tilts the nozzle. r is the angle
// of that plane from body +x towards body +y, counted about +z, which is the
// nose. t is the tilt of the end of the nozzle towards r, to either side:
// p = t [cos r, sin r], hence x = t cos r and y = -t sin r. As t has both signs,
// half a turn of r reaches every direction.

#pragma once

#include <cmath>

#include "calibration.h"
#include "gimbal_math.h"

namespace actuators {

// --- Turning the plane of a polar mount -------------------------------------------

// Smaller deflections than this are not worth turning the plane for: near the
// centre their direction is mostly noise.
inline constexpr float kPlaneDeadbandDeg = 0.25f;
// A direction up to this far past a stop is served from the stop, where the
// nozzle can go cos 20° = 94% of the way, up to 20° off. Beyond that the plane
// goes round to the other side. So it stays put while a demand sways about a
// stop, instead of going round and back.
inline constexpr float kPlaneOvershootDeg = 20.0f;
// With less than 140° of range a direction can lie equally far past both stops.
// The plane then stays on its side: without this, rounding would send it back
// and forth.
inline constexpr float kPlaneBetterDeg = 0.5f;

// The values of r that J6 reaches, deg.
struct PlaneRange {
  float lo, hi;
};

// `low_deg` and `high_deg` are the limits of J6.
inline PlaneRange RangeOfPlane(const AxisCal& j6, float low_deg, float high_deg) {
  const float a = ServoToMountDeg(low_deg, j6), b = ServoToMountDeg(high_deg, j6);
  return {std::fmax(std::fmin(a, b), -180.0f), std::fmin(std::fmax(a, b), 180.0f)};
}

// Which way to turn the plane, which is at `r_deg`, for a deflection towards
// `direction_deg`. ground_station/docs/protocol.md has this in words, and the
// simulator does the same: change them together.
inline float PlaneTarget(float direction_deg, float r_deg, const PlaneRange& range) {
  // The nozzle tilts to both sides, so that the direction counts modulo 180°.
  // c is the one of those angles that is nearest to where the plane is.
  const float c = direction_deg - 180.0f * std::rint((direction_deg - r_deg) / 180.0f);
  const auto outside = [&](float deg) { return std::fmax(range.lo - deg, deg - range.hi); };
  if (outside(c) <= kPlaneOvershootDeg)
    return Clamp(c, range.lo, range.hi);
  const float other_side = c > range.hi ? c - 180.0f : c + 180.0f;
  const bool better = outside(other_side) < outside(c) - kPlaneBetterDeg;
  return Clamp(better ? other_side : c, range.lo, range.hi);
}

// --- The mount with its two servos ---------------------------------------------------

// Servos are numbered 0 = J6, 1 = J7. Angles of a servo are within its limits.
class NozzleMount {
public:
  // Takes another mount with the calibrations that J6 and J7 have on it, ends
  // holds and centres the nozzle. All have to be valid (ValidMount, ValidCal).
  void Set(const Mount& mount, const ServoCal& j6, const ServoCal& j7) {
    mount_ = mount;
    servos_[0].angle = SlewLimiter(polar() ? mount.turn_dps : kSlewDps);
    servos_[1].angle = SlewLimiter(polar() ? kTiltDps : kSlewDps);
    servos_[0].Calibrate(j6);
    servos_[1].Calibrate(j7);
    Center();
  }

  // Keeps the nozzle where it is, as far as the new limits allow. A servo that
  // is held keeps its angle instead, again within the limits, and that now means
  // another deflection.
  void SetCalibration(int servo, const ServoCal& cal) {
    Servo& s = servos_[servo];
    s.Calibrate(cal);
    if (s.held)
      Hold(servo, s.held_deg);
    else if (servo == 0 && polar())
      s.angle.Reset(ClampToRange(s.angle.current()));
  }

  // One control tick: moves the nozzle towards a deflection, no faster than the
  // slew limit. `dt_s` is the time since the last call.
  void SetDeflection(float x_deg, float y_deg, float dt_s) {
    if (polar()) {
      SetPolar(x_deg, -y_deg, dt_s);
      return;
    }
    const float limit = mount_.limit_deg;
    servos_[0].MoveTo(Clamp(x_deg, -limit, limit), dt_s);
    servos_[1].MoveTo(Clamp(y_deg, -limit, limit), dt_s);
  }

  // The nozzle straight, at once, and a polar mount at r = 0. Ends holds.
  void Center() {
    servos_[0].held = servos_[1].held = false;
    servos_[0].angle.Reset(polar() ? ClampToRange(0.0f) : 0.0f);
    servos_[1].angle.Reset();
  }

  // Holds a servo at an angle of its own, which SetDeflection() then leaves
  // alone. The nozzle is where the calibration says that this puts it, so that
  // the way back starts there.
  void Hold(int servo, float servo_deg) {
    Servo& s = servos_[servo];
    s.held = true;
    s.held_deg = Clamp(servo_deg, s.low_deg, s.high_deg);
    s.angle.Reset(ServoToMountDeg(s.held_deg, s.cal));
  }

  // Hands the nozzle's x (axis 0) or y (axis 1) back to SetDeflection(). That is
  // one servo of an XY mount and both of a polar one. Moves nothing.
  void EndHold(int axis) {
    servos_[axis].held = false;
    if (polar())
      servos_[1 - axis].held = false;
  }

  bool held(int servo) const {
    return servos_[servo].held;
  }
  const Mount& mount() const {
    return mount_;
  }

  // Where the servo has to stand.
  float servo_deg(int servo) const {
    const Servo& s = servos_[servo];
    return s.held ? s.held_deg
                  : Clamp(MountToServoDeg(s.angle.current(), s.cal), s.low_deg, s.high_deg);
  }

  // The deflection as commanded, behind the slew limit. If the limits of a servo
  // cut some of it off, that does not show here but in servo_deg().
  float x_deg() const {
    return polar() ? tilt() * std::cos(kRadPerDeg * plane()) : servos_[0].angle.current();
  }
  float y_deg() const {
    return polar() ? -tilt() * std::sin(kRadPerDeg * plane()) : servos_[1].angle.current();
  }

private:
  static constexpr float kSlewDps = 200.0f;  // of the nozzle, on each axis of an XY mount
  static constexpr float kTiltDps = 130.0f;  // and on a polar one: as fast as J7 tilts the real mount
  static constexpr float kRadPerDeg = 0.017453292519943295f;

  struct Servo {
    AxisCal cal{};
    float low_deg = 0.0f, high_deg = 180.0f;
    SlewLimiter angle{};  // of the mount: x or y of an XY mount, r or t of a polar one
    bool held = false;
    float held_deg = 0.0f;

    void Calibrate(const ServoCal& c) {
      cal = ToAxisCal(c);
      low_deg = c.low_deg();
      high_deg = c.high_deg();
    }
    void MoveTo(float target_deg, float dt_s) {
      if (!held)
        angle.Update(target_deg, dt_s);
    }
  };

  // Brings the end of the nozzle towards [px, py], deg in body axes.
  void SetPolar(float px, float py, float dt_s) {
    float size = std::sqrt(px * px + py * py);
    if (!std::isfinite(size))
      return;  // a direction that is none would stay in r and t for good
    if (size > mount_.limit_deg) {
      px *= mount_.limit_deg / size;
      py *= mount_.limit_deg / size;
      size = mount_.limit_deg;
    }
    if (size > kPlaneDeadbandDeg) {
      const float direction = std::atan2(py, px) / kRadPerDeg;
      servos_[0].MoveTo(PlaneTarget(direction, plane(), range()), dt_s);
    }
    // Only the part of the deflection that lies in the plane, wherever that is on
    // its way: the nozzle never leans to the side that is not asked for.
    const float r = kRadPerDeg * plane();
    servos_[1].MoveTo(px * std::cos(r) + py * std::sin(r), dt_s);
  }

  bool polar() const {
    return mount_.kind == kMountPolar;
  }
  float plane() const {
    return servos_[0].angle.current();
  }
  float tilt() const {
    return servos_[1].angle.current();
  }
  PlaneRange range() const {
    const Servo& j6 = servos_[0];
    return RangeOfPlane(j6.cal, j6.low_deg, j6.high_deg);
  }
  float ClampToRange(float r_deg) const {
    const PlaneRange reach = range();
    return Clamp(r_deg, reach.lo, reach.hi);
  }

  Mount mount_ = kDefaultMount;
  Servo servos_[2];
};

}  // namespace actuators
