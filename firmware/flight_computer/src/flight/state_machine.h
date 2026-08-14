// Flight state machine: IDLE → ARMED → BOOST → COAST → APOGEE → DESCENT →
// LANDED, plus ERROR. Pure logic — it only reports state; the app layer acts
// on transitions (e.g. commanding the deploy servo on DESCENT entry). Uses
// proto::FlightState so telemetry needs no mapping.
//
// Safety-relevant behavior (see .claude/docs/safety.md):
//   - IDLE→ARMED only via ExternalArm(), which the command layer calls after
//     validating the ARM command. Update() alone can never arm.
//   - Disarm works from ARMED only; from BOOST onward it is ignored.
//   - ERROR is terminal except GroundReset().
//
// Pure C++17 — no Arduino.h (compiled by the native test env).

#pragma once

#include "protocol.h"

namespace flight {

// One tick's worth of inputs, produced by the detectors and command layer.
struct FsmInput {
  bool launch_detected = false;
  bool burnout_detected = false;
  bool apogee_detected = false;
  bool landed_detected = false;
  bool sensor_fatal = false;    // fatal sensor failure → ERROR from any state
  bool disarm_request = false;  // honored in ARMED only
};

class FlightStateMachine {
public:
  struct Config {
    // Backstop timeouts, not primary detection: an F-class burn is ~3.4 s and
    // apogee follows well inside 30 s of coast for this vehicle.
    static constexpr float kDefaultMaxBurnS = 6.0f;
    static constexpr float kDefaultMaxCoastS = 30.0f;

    float max_burn_s = kDefaultMaxBurnS;
    float max_coast_s = kDefaultMaxCoastS;
  };

  // Called on every transition (including those made by ExternalArm() and
  // GroundReset()) so the app layer can act on state entries.
  using TransitionCallback = void (*)(proto::FlightState from, proto::FlightState to, void* ctx);

  FlightStateMachine() = default;
  explicit FlightStateMachine(const Config& cfg) : cfg_(cfg) {}

  // Command-layer entry points. ExternalArm() is the only way out of IDLE;
  // GroundReset() is the only way out of ERROR. Both are ignored in any other
  // state.
  void ExternalArm();
  void GroundReset();

  // Advance one tick. Returns the (possibly new) state.
  proto::FlightState Update(const FsmInput& in, float dt);

  proto::FlightState state() const {
    return state_;
  }
  proto::FlightState previous_state() const {
    return prev_state_;
  }
  float time_in_state() const {
    return time_in_state_;
  }

  // True if the most recent Update() / ExternalArm() / GroundReset() call
  // took a transition.
  bool transitioned() const {
    return transitioned_;
  }

  void SetTransitionCallback(TransitionCallback cb, void* ctx) {
    callback_ = cb;
    callback_ctx_ = ctx;
  }

private:
  void TransitionTo(proto::FlightState next);

  Config cfg_{};
  proto::FlightState state_ = proto::FlightState::kIdle;
  proto::FlightState prev_state_ = proto::FlightState::kIdle;
  float time_in_state_ = 0.0f;
  bool transitioned_ = false;
  TransitionCallback callback_ = nullptr;
  void* callback_ctx_ = nullptr;
};

}  // namespace flight
