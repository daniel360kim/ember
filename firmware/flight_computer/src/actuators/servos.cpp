#include "servos.h"

namespace actuators {

void DeployServo::Begin() {
  servo_.attach(pins::DEPLOY_SERVO);
  Stow();
}

bool DeployServo::Release(Precondition precondition) {
  // safety.md: the precondition is evaluated here, immediately before the
  // write — never accept a cached answer.
  if (precondition == nullptr || !precondition())
    return false;
  servo_.write(pins::DEPLOY_ANGLE_RELEASED);
  released_ = true;
  return true;
}

void DeployServo::Stow() {
  servo_.write(pins::DEPLOY_ANGLE_STOWED);
  released_ = false;
}

void DeployServo::TestAngle(int deg) {
  servo_.write(constrain(deg, 0, 180));
  released_ = false;
}

void GimbalServos::Begin() {
  x_.attach(pins::GIMBAL_SERVO_X);
  y_.attach(pins::GIMBAL_SERVO_Y);
  Center();
}

void GimbalServos::SetDeflection(float x_deg, float y_deg, float dt_s) {
  const float sx = slew_x_.Update(Clamp(x_deg, -kMaxGimbalDeg, kMaxGimbalDeg), dt_s);
  const float sy = slew_y_.Update(Clamp(y_deg, -kMaxGimbalDeg, kMaxGimbalDeg), dt_s);
  x_.write(GimbalToServoDeg(sx, cal_x_));
  y_.write(GimbalToServoDeg(sy, cal_y_));
}

void GimbalServos::Center() {
  slew_x_.Reset();
  slew_y_.Reset();
  x_.write(GimbalToServoDeg(0.0f, cal_x_));
  y_.write(GimbalToServoDeg(0.0f, cal_y_));
}

}  // namespace actuators
