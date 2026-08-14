#include "state_machine.h"

namespace flight {

using proto::FlightState;

void FlightStateMachine::ExternalArm() {
  transitioned_ = false;
  if (state_ == FlightState::kIdle)
    TransitionTo(FlightState::kArmed);
}

void FlightStateMachine::GroundReset() {
  transitioned_ = false;
  if (state_ == FlightState::kError)
    TransitionTo(FlightState::kIdle);
}

FlightState FlightStateMachine::Update(const FsmInput& in, float dt) {
  transitioned_ = false;
  time_in_state_ += dt;

  if (in.sensor_fatal && state_ != FlightState::kError) {
    TransitionTo(FlightState::kError);
    return state_;
  }

  switch (state_) {
    case FlightState::kIdle:
      // Exit only via ExternalArm().
      break;
    case FlightState::kArmed:
      if (in.disarm_request) {
        TransitionTo(FlightState::kIdle);
      } else if (in.launch_detected) {
        TransitionTo(FlightState::kBoost);
      }
      break;
    case FlightState::kBoost:
      // Disarm is ignored from here on — the vehicle is in flight.
      if (in.burnout_detected || time_in_state_ >= cfg_.max_burn_s) {
        TransitionTo(FlightState::kCoast);
      }
      break;
    case FlightState::kCoast:
      if (in.apogee_detected || time_in_state_ >= cfg_.max_coast_s) {
        TransitionTo(FlightState::kApogee);
      }
      break;
    case FlightState::kApogee:
      // Transient marker state — one tick, then DESCENT unconditionally.
      TransitionTo(FlightState::kDescent);
      break;
    case FlightState::kDescent:
      if (in.landed_detected)
        TransitionTo(FlightState::kLanded);
      break;
    case FlightState::kLanded:
    case FlightState::kError:
      // Terminal (ERROR exits only via GroundReset()).
      break;
  }
  return state_;
}

void FlightStateMachine::TransitionTo(FlightState next) {
  prev_state_ = state_;
  state_ = next;
  time_in_state_ = 0.0f;
  transitioned_ = true;
  if (callback_ != nullptr)
    callback_(prev_state_, state_, callback_ctx_);
}

}  // namespace flight
