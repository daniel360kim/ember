#include "servos.h"

namespace actuators {

void DeployServo::SetCalibration(const ServoCal& cal) {
  const bool was_stowed = stowed();
  stowed_deg_ = cal.a;
  released_deg_ = cal.b;
  servo_.SetLimits(cal.low_deg(), cal.high_deg());
  if (was_stowed)
    Stow();
  else
    servo_.Write(servo_.angle_deg());  // moves it only if a limit has passed it
}

void DeployServo::Begin() {
  servo_.Attach(pins::DEPLOY_SERVO);
  Stow();
}

bool DeployServo::Release(Precondition precondition) {
  // safety.md: the precondition is evaluated here, immediately before the
  // write — never accept a cached answer.
  if (precondition == nullptr || !precondition())
    return false;
  servo_.Write(released_deg_);
  released_ = true;
  held_ = false;
  return true;
}

void DeployServo::Stow() {
  servo_.Write(stowed_deg_);
  released_ = held_ = false;
}

void DeployServo::TestAngle(float deg) {
  servo_.Write(deg);
  released_ = false;
  held_ = true;
}

void GimbalServos::SetMount(const Mount& mount, const ServoCal& j6, const ServoCal& j7) {
  nozzle_.Set(mount, j6, j7);
  servos_[0].SetLimits(j6.low_deg(), j6.high_deg());
  servos_[1].SetLimits(j7.low_deg(), j7.high_deg());
  Write();
}

void GimbalServos::SetCalibration(int servo, const ServoCal& cal) {
  nozzle_.SetCalibration(servo, cal);
  servos_[servo].SetLimits(cal.low_deg(), cal.high_deg());
  Write();
}

void GimbalServos::Begin() {
  servos_[0].Attach(pins::NOZZLE_SERVO_J6);
  servos_[1].Attach(pins::NOZZLE_SERVO_J7);
  Center();
}

void GimbalServos::SetDeflection(float x_deg, float y_deg, float dt_s) {
  nozzle_.SetDeflection(x_deg, y_deg, dt_s);
  Write();
}

void GimbalServos::Center() {
  nozzle_.Center();
  Write();
}

void GimbalServos::HoldRaw(int servo, float servo_deg) {
  nozzle_.Hold(servo, servo_deg);
  Write();
}

void GimbalServos::Write() {
  for (int servo = 0; servo < 2; ++servo)
    servos_[servo].Write(nozzle_.servo_deg(servo));
}

}  // namespace actuators
