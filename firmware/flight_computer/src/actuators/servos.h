// Servo actuators. Safety-critical — read .claude/docs/safety.md first.
//
// DeployServo holds the parachute; STOWED is the safe state and is commanded
// on attach. Release() checks its precondition immediately before the write —
// callers must pass the check itself, never a cached result.
//
// GimbalServos are J6 and J7, which move the nozzle, in an XY or a polar mount
// (mount.h). Deflections are clamped to the limit of the mount and slew-limited;
// Center() is the safe state.
//
// No servo ever goes past the limits in its calibration. Call SetCalibration()
// and SetMount() with what the EEPROM holds, or else the defaults below, before
// Begin(), so that the first pulse is already right.

#pragma once

#include <Arduino.h>

#include "calibration.h"
#include "gimbal_math.h"
#include "mount.h"
#include "pins.h"
#include "servo_output.h"

namespace actuators {

// J6 and J7 on an XY mount without a calibration in the EEPROM. Ember Studio
// reads this line and proposes another one if the linkage of a rocket is off
// (linkage() in simulation/src/ember_sim/deploy/firmware.py).
inline constexpr AxisCal kXyJ6{}, kXyJ7{};
// On a polar mount J6 turns the plane one to one, and ±90° are all directions. J7 was measured on a video of
// the mount: 4.5 commanded degrees for one of the nozzle, of which its arm really turns 0.87 each. The arm
// touches the body tube at 21.7°, which is 25 commanded ones; the limits end at 23.
inline constexpr AxisCal kPolarJ6{90.0f, 1.0f, 1.0f}, kPolarJ7{90.0f, 4.5f, 1.0f};

// The calibration of a servo that has none in the EEPROM.
inline ServoCal DefaultCal(uint8_t mount_kind, uint8_t servo) {
  if (servo == kServoDeploy)
    return {pins::DEPLOY_ANGLE_STOWED, pins::DEPLOY_ANGLE_RELEASED, 0.0f, 0, kServoMaxCdeg};
  const bool polar = mount_kind == kMountPolar, j6 = servo == kServoJ6;
  const AxisCal& c = polar ? (j6 ? kPolarJ6 : kPolarJ7) : (j6 ? kXyJ6 : kXyJ7);
  if (polar)
    return {c.center_deg, c.deg_per_deg, c.sign, static_cast<uint16_t>(j6 ? 0 : 6700),
            static_cast<uint16_t>(j6 ? kServoMaxCdeg : 11300)};
  return {c.center_deg, c.deg_per_deg, c.sign, 3000, 15000};
}

class DeployServo {
public:
  using Precondition = bool (*)();

  // `cal` must be valid (ValidCal), which also makes sure that the limits let
  // the servo reach both of its angles. A stowed servo moves to the new stowed
  // angle at once; one that stands anywhere else stays there, unless that is
  // past the new limits.
  void SetCalibration(const ServoCal& cal);

  // Attaches and immediately commands STOWED (safety.md: stowed on boot).
  void Begin();

  // Commands the release angle iff precondition() returns true at the moment
  // of the call. Returns whether the release was actually commanded.
  bool Release(Precondition precondition);

  // Always allowed — stowed is the safe state.
  void Stow();

  // Ground-test only: arbitrary angle (servo degrees) within the limits. Caller
  // gates this on disarmed + on-ground (command layer enforces).
  void TestAngle(float deg);

  // Whether Release() was the last command. Decides if an error may still stow
  // the servo: never after a release in flight.
  bool released() const {
    return released_;
  }

  // Whether the last command, whichever it was, left the servo at its stowed
  // angle.
  bool stowed() const {
    return fabsf(servo_.angle_deg() - stowed_deg_) <= kStowedToleranceDeg;
  }

  // Whether the servo stands where TestAngle() has put it.
  bool held() const {
    return held_;
  }

  float servo_deg() const {
    return servo_.angle_deg();
  }

private:
  static constexpr float kStowedToleranceDeg = 0.5f;

  ServoOutput servo_;
  float stowed_deg_ = pins::DEPLOY_ANGLE_STOWED;
  float released_deg_ = pins::DEPLOY_ANGLE_RELEASED;
  bool released_ = false;
  bool held_ = false;
};

// Servos are numbered 0 = J6, 1 = J7.
class GimbalServos {
public:
  // Takes another mount with the calibrations of J6 and J7 for it, and centers
  // the nozzle. All must be valid (ValidMount, ValidCal).
  void SetMount(const Mount& mount, const ServoCal& j6, const ServoCal& j7);
  const Mount& mount() const {
    return nozzle_.mount();
  }

  // `cal` must be valid (ValidCal). The servo moves at once to where the
  // present deflection now lies, or stays if HoldRaw() holds it, within the new
  // limits either way.
  void SetCalibration(int servo, const ServoCal& cal);

  // Attaches both servos and centers the nozzle.
  void Begin();

  // Clamp + slew-limit + geometry + calibration, then write both servos, except
  // one that HoldRaw() holds. dt_s is the time since the previous call (for the
  // slew limiter).
  void SetDeflection(float x_deg, float y_deg, float dt_s);

  // Immediate center (also resets the slew limiters and ends holds). Safe state.
  void Center();

  // Ground-test only: puts one servo at a servo angle within its limits, past
  // the calibration and the limit of the mount, and keeps it there until
  // EndHold() or Center(). Caller gates this like DeployServo::TestAngle().
  void HoldRaw(int servo, float servo_deg);

  // Hands what deflects the nozzle in x (axis 0) or y (axis 1) back to
  // SetDeflection(): one servo of an XY mount, both of a polar one. Does not
  // move them.
  void EndHold(int axis) {
    nozzle_.EndHold(axis);
  }

  bool held(int servo) const {
    return nozzle_.held(servo);
  }

  // The nozzle as commanded, whatever the mount.
  float x_deg() const {
    return nozzle_.x_deg();
  }
  float y_deg() const {
    return nozzle_.y_deg();
  }

  float servo_deg(int servo) const {
    return servos_[servo].angle_deg();
  }

private:
  void Write();

  NozzleMount nozzle_;
  ServoOutput servos_[2];
};

}  // namespace actuators
