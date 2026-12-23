// Flight state machine and event detector tests (pio test -e native).

#include <unity.h>

#include <cmath>
#include <cstdint>
#include <vector>

#include "../../src/flight/detect.h"
#include "../../src/flight/state_machine.h"
#include "protocol.h"

using flight::ApogeeDetector;
using flight::BurnoutDetector;
using flight::FlightStateMachine;
using flight::FsmInput;
using flight::LandedDetector;
using flight::LaunchDetector;
using proto::FlightState;

void setUp() {}
void tearDown() {}

static constexpr float kGravity = 9.80665f;

// Tiny deterministic PRNG for repeatable sensor noise (xorshift32).
static uint32_t g_rng = 0x12345678u;
static float NoiseM(float amplitude) {
  g_rng ^= g_rng << 13;
  g_rng ^= g_rng >> 17;
  g_rng ^= g_rng << 5;
  const float u = static_cast<float>(g_rng) / 4294967295.0f;  // [0,1]
  return (2.0f * u - 1.0f) * amplitude;
}

// --- LaunchDetector -------------------------------------------------------

static void test_launch_detector_sustained() {
  LaunchDetector d;
  const float dt = 0.001f;  // 1 kHz IMU-ish
  // Sitting on the pad: 1 g, never detects.
  for (int i = 0; i < 1000; ++i)
    TEST_ASSERT_FALSE(d.Update(9.81f, dt));
  // Thrust: 60 m/s^2. Needs 100 ms sustained.
  for (int i = 0; i < 99; ++i)
    TEST_ASSERT_FALSE(d.Update(60.0f, dt));
  TEST_ASSERT_TRUE(d.Update(60.0f, dt));
  TEST_ASSERT_TRUE(d.detected());
  // Latched even if accel drops.
  TEST_ASSERT_TRUE(d.Update(9.81f, dt));
}

static void test_launch_detector_rejects_transient() {
  LaunchDetector d;
  const float dt = 0.001f;
  // 50 ms bump (handling knock) — under the 100 ms hold, resets after.
  for (int i = 0; i < 50; ++i)
    d.Update(60.0f, dt);
  for (int i = 0; i < 10; ++i)
    d.Update(9.81f, dt);
  TEST_ASSERT_FALSE(d.detected());
  // A second 50 ms bump must not accumulate with the first.
  for (int i = 0; i < 50; ++i)
    d.Update(60.0f, dt);
  TEST_ASSERT_FALSE(d.detected());
}

// Estes F15 thrust, N (v1 simulator curve), first half second in detail.
static float F15Thrust(float t) {
  static constexpr float kCurve[][2] = {{0.063f, 0.0f},
                                        {0.10f, 2.9f},
                                        {0.15f, 7.6f},
                                        {0.20f, 11.9f},
                                        {0.25f, 14.8f},
                                        {0.30f, 17.5f},
                                        {0.35f, 21.9f},
                                        {0.385f, 26.6f},
                                        {0.42f, 25.0f},
                                        {0.50f, 21.4f},
                                        {0.60f, 18.3f},
                                        {0.80f, 15.6f},
                                        {1.20f, 15.3f},
                                        {2.00f, 14.2f},
                                        {3.30f, 12.8f}};
  if (t <= kCurve[0][0])
    return 0.0f;
  for (size_t i = 1; i < sizeof(kCurve) / sizeof(kCurve[0]); ++i) {
    if (t <= kCurve[i][0]) {
      const float u = (t - kCurve[i - 1][0]) / (kCurve[i][0] - kCurve[i - 1][0]);
      return kCurve[i - 1][1] + u * (kCurve[i][1] - kCurve[i - 1][1]);
    }
  }
  return 0.0f;
}

static void test_launch_detector_sees_every_f15_liftoff() {
  // ARMED has no other way into BOOST: a missed launch means no thrust vectoring and no
  // parachute. So every rocket an F15 can lift must be detected, also with a motor that is
  // 10 % weak, and with time to spare rather than by a few samples.
  const float dt = 0.001f;
  for (float mass_kg = 0.50f; mass_kg < 1.17f; mass_kg += 0.05f) {
    LaunchDetector d;
    float detected_at = -1.0f;
    for (float t = 0.0f; t < 2.0f && detected_at < 0.0f; t += dt) {
      // On the pad the accelerometer reads 1 g until thrust exceeds weight.
      const float specific_force = std::fmax(0.9f * F15Thrust(t) / mass_kg, kGravity);
      if (d.Update(specific_force + NoiseM(0.3f), dt))
        detected_at = t;
    }
    TEST_ASSERT_TRUE_MESSAGE(detected_at > 0.0f, "launch never detected");
    TEST_ASSERT_TRUE_MESSAGE(detected_at < 0.45f, "launch detected only after the thrust peak");
  }
}

static void test_launch_detector_ignores_the_pad() {
  LaunchDetector d;
  const float dt = 0.001f;
  // Ten minutes armed: sensor noise and wind rocking the rocket on its rod.
  for (int i = 0; i < 600000; ++i) {
    const float t = static_cast<float>(i) * dt;
    TEST_ASSERT_FALSE(d.Update(kGravity + 2.0f * std::sin(9.0f * t) + NoiseM(0.5f), dt));
  }
  // Picked up briskly: 1.4 g for half a second.
  for (int i = 0; i < 500; ++i)
    TEST_ASSERT_FALSE(d.Update(1.4f * kGravity, dt));
  // Hard knocks, 10 g for 40 ms, ten times in a second.
  for (int k = 0; k < 10; ++k) {
    for (int i = 0; i < 40; ++i)
      TEST_ASSERT_FALSE(d.Update(10.0f * kGravity, dt));
    for (int i = 0; i < 60; ++i)
      TEST_ASSERT_FALSE(d.Update(kGravity, dt));
  }
}

// --- BurnoutDetector ------------------------------------------------------

static void test_burnout_detector() {
  BurnoutDetector d;
  const float dt = 0.001f;
  // Under thrust: strongly positive axial accel.
  for (int i = 0; i < 3000; ++i)
    TEST_ASSERT_FALSE(d.Update(50.0f + NoiseM(2.0f), dt));
  // Thrust tail-off dips briefly below zero, then recovers — no detect.
  for (int i = 0; i < 100; ++i)
    d.Update(-1.0f, dt);
  for (int i = 0; i < 50; ++i)
    d.Update(5.0f, dt);
  TEST_ASSERT_FALSE(d.detected());
  // Real burnout: drag-only, negative, sustained 150 ms.
  int n = 0;
  while (!d.Update(-8.0f + NoiseM(1.0f), dt))
    ++n;
  TEST_ASSERT_TRUE(d.detected());
  TEST_ASSERT_INT_WITHIN(20, 150, n);  // ~150 ms at 1 kHz
}

// --- ApogeeDetector -------------------------------------------------------

static void test_apogee_detector_vz_path() {
  ApogeeDetector d;
  // Ascent at +20 m/s with noisy baro altitude — never detects.
  float alt = 0.0f;
  const float dt = 0.02f;  // 50 Hz baro
  for (int i = 0; i < 200; ++i) {
    alt += 20.0f * dt;
    TEST_ASSERT_FALSE(d.Update(alt + NoiseM(0.5f), 20.0f + NoiseM(0.3f)));
  }
  const float apex = alt;
  // Over the top: vz below -1 m/s for 5 consecutive samples triggers.
  int n = 0;
  while (!d.Update(alt + NoiseM(0.5f), -2.0f + NoiseM(0.3f))) {
    alt -= 2.0f * dt;
    ++n;
    TEST_ASSERT_LESS_THAN(50, n);  // must fire long before the -3 m fallback
  }
  TEST_ASSERT_TRUE(d.detected());
  TEST_ASSERT_FLOAT_WITHIN(1.0f, apex, d.max_alt_m());
}

static void test_apogee_detector_altitude_fallback() {
  // vz estimate stuck near zero (failed) — the -3 m altitude drop must fire.
  ApogeeDetector d;
  const float dt = 0.02f;
  float alt = 0.0f;
  for (int i = 0; i < 100; ++i) {
    alt += 15.0f * dt;
    TEST_ASSERT_FALSE(d.Update(alt, 0.0f));
  }
  const float apex = alt;
  bool fired = false;
  while (alt > apex - 6.0f) {
    alt -= 3.0f * dt;
    if (d.Update(alt, 0.0f)) {
      fired = true;
      break;
    }
  }
  TEST_ASSERT_TRUE(fired);
  TEST_ASSERT_TRUE(alt < apex - 2.5f);  // fired around the 3 m drop point
}

static void test_apogee_detector_noise_no_false_trigger() {
  // Hovering-ish noisy pad data must not accumulate consecutive-sample count.
  ApogeeDetector d;
  for (int i = 0; i < 2000; ++i)
    TEST_ASSERT_FALSE(d.Update(100.0f + NoiseM(0.5f), NoiseM(0.9f)));
}

// --- LandedDetector -------------------------------------------------------

static void test_landed_detector() {
  LandedDetector d;
  const float dt = 0.02f;
  // Descending under chute: altitude keeps changing — no detect.
  float alt = 100.0f;
  for (int i = 0; i < 500; ++i) {
    alt -= 5.0f * dt;
    TEST_ASSERT_FALSE(d.Update(alt + NoiseM(0.3f), 0.5f, dt));
  }
  // On the ground but still rocking (gyro loud): no detect.
  for (int i = 0; i < 300; ++i)
    TEST_ASSERT_FALSE(d.Update(NoiseM(0.3f), 0.5f, dt));
  // Quiet and still: detects after the 5 s window.
  int n = 0;
  while (!d.Update(NoiseM(0.3f), 0.01f, dt))
    ++n;
  TEST_ASSERT_TRUE(d.detected());
  TEST_ASSERT_INT_WITHIN(10, 250, n);  // ~5 s at 50 Hz
}

static void test_landed_detector_gyro_blip_restarts_window() {
  LandedDetector d;
  const float dt = 0.02f;
  // 4 s quiet, then a gyro blip, then quiet again — total time to detect must
  // exceed 5 s from the blip, not from the start.
  for (int i = 0; i < 200; ++i)
    TEST_ASSERT_FALSE(d.Update(0.0f, 0.01f, dt));
  d.Update(0.0f, 1.0f, dt);  // blip
  int n = 0;
  while (!d.Update(0.0f, 0.01f, dt))
    ++n;
  TEST_ASSERT_INT_WITHIN(10, 250, n);  // full 5 s again
}

// --- State machine: arming and disarm rules -------------------------------

static void test_fsm_cannot_leave_idle_without_arm() {
  FlightStateMachine fsm;
  FsmInput in;
  in.launch_detected = true;  // detectors alone must never arm/launch
  in.burnout_detected = true;
  in.apogee_detected = true;
  for (int i = 0; i < 100; ++i)
    fsm.Update(in, 0.01f);
  TEST_ASSERT_EQUAL(FlightState::kIdle, fsm.state());
}

static void test_fsm_arm_and_disarm() {
  FlightStateMachine fsm;
  fsm.ExternalArm();
  TEST_ASSERT_EQUAL(FlightState::kArmed, fsm.state());
  TEST_ASSERT_TRUE(fsm.transitioned());

  FsmInput in;
  fsm.Update(in, 0.01f);
  TEST_ASSERT_EQUAL(FlightState::kArmed, fsm.state());

  in.disarm_request = true;
  fsm.Update(in, 0.01f);
  TEST_ASSERT_EQUAL(FlightState::kIdle, fsm.state());

  // ExternalArm from a non-IDLE state is ignored.
  fsm.ExternalArm();
  fsm.ExternalArm();
  TEST_ASSERT_EQUAL(FlightState::kArmed, fsm.state());
}

static void test_fsm_disarm_ignored_in_flight() {
  FlightStateMachine fsm;
  fsm.ExternalArm();
  FsmInput in;
  in.launch_detected = true;
  fsm.Update(in, 0.01f);
  TEST_ASSERT_EQUAL(FlightState::kBoost, fsm.state());

  in.disarm_request = true;
  for (int i = 0; i < 10; ++i)
    fsm.Update(in, 0.01f);
  TEST_ASSERT_EQUAL(FlightState::kBoost, fsm.state());

  // Still ignored after burnout, in COAST.
  in.burnout_detected = true;
  fsm.Update(in, 0.01f);
  TEST_ASSERT_EQUAL(FlightState::kCoast, fsm.state());
  fsm.Update(in, 0.01f);
  TEST_ASSERT_EQUAL(FlightState::kCoast, fsm.state());
}

// --- State machine: timeouts and transitions ------------------------------

static void test_fsm_burnout_timeout() {
  FlightStateMachine fsm;
  fsm.ExternalArm();
  FsmInput in;
  in.launch_detected = true;
  fsm.Update(in, 0.01f);
  TEST_ASSERT_EQUAL(FlightState::kBoost, fsm.state());

  // Burnout never detected — the 6 s backstop must move us to COAST.
  in.launch_detected = false;
  float t = 0.0f;
  while (fsm.state() == FlightState::kBoost && t < 10.0f) {
    fsm.Update(in, 0.01f);
    t += 0.01f;
  }
  TEST_ASSERT_EQUAL(FlightState::kCoast, fsm.state());
  TEST_ASSERT_FLOAT_WITHIN(0.05f, 6.0f, t);
}

static void test_fsm_coast_timeout() {
  FlightStateMachine fsm;
  fsm.ExternalArm();
  FsmInput in;
  in.launch_detected = true;
  fsm.Update(in, 0.01f);
  in.burnout_detected = true;
  fsm.Update(in, 0.01f);
  TEST_ASSERT_EQUAL(FlightState::kCoast, fsm.state());

  // Apogee never detected — the 30 s backstop fires.
  float t = 0.0f;
  while (fsm.state() == FlightState::kCoast && t < 40.0f) {
    fsm.Update(in, 0.01f);
    t += 0.01f;
  }
  TEST_ASSERT_EQUAL(FlightState::kApogee, fsm.state());
  TEST_ASSERT_FLOAT_WITHIN(0.05f, 30.0f, t);
}

static void test_fsm_apogee_is_transient() {
  FlightStateMachine fsm;
  fsm.ExternalArm();
  FsmInput in;
  in.launch_detected = true;
  fsm.Update(in, 0.01f);
  in.burnout_detected = true;
  fsm.Update(in, 0.01f);
  in.apogee_detected = true;
  fsm.Update(in, 0.01f);
  TEST_ASSERT_EQUAL(FlightState::kApogee, fsm.state());
  // Exactly one tick later: DESCENT, no input required.
  fsm.Update(FsmInput{}, 0.01f);
  TEST_ASSERT_EQUAL(FlightState::kDescent, fsm.state());
  TEST_ASSERT_EQUAL(FlightState::kApogee, fsm.previous_state());
}

static void test_fsm_error_from_any_state_and_ground_reset() {
  FlightStateMachine fsm;
  fsm.ExternalArm();
  FsmInput in;
  in.launch_detected = true;
  fsm.Update(in, 0.01f);
  TEST_ASSERT_EQUAL(FlightState::kBoost, fsm.state());

  in.sensor_fatal = true;
  fsm.Update(in, 0.01f);
  TEST_ASSERT_EQUAL(FlightState::kError, fsm.state());

  // ERROR is terminal: detectors and disarm do nothing.
  in.sensor_fatal = false;
  in.apogee_detected = true;
  in.disarm_request = true;
  for (int i = 0; i < 10; ++i)
    fsm.Update(in, 0.01f);
  TEST_ASSERT_EQUAL(FlightState::kError, fsm.state());

  // Only a ground reset recovers.
  fsm.GroundReset();
  TEST_ASSERT_EQUAL(FlightState::kIdle, fsm.state());

  // GroundReset outside ERROR is ignored.
  fsm.ExternalArm();
  fsm.GroundReset();
  TEST_ASSERT_EQUAL(FlightState::kArmed, fsm.state());
}

static void test_fsm_transition_flag_and_callback() {
  struct Log {
    std::vector<FlightState> entries;
  } log;
  FlightStateMachine fsm;
  fsm.SetTransitionCallback(
      [](FlightState, FlightState to, void* ctx) { static_cast<Log*>(ctx)->entries.push_back(to); },
      &log);

  FsmInput in;
  fsm.Update(in, 0.01f);
  TEST_ASSERT_FALSE(fsm.transitioned());

  fsm.ExternalArm();
  TEST_ASSERT_TRUE(fsm.transitioned());
  in.launch_detected = true;
  fsm.Update(in, 0.01f);
  TEST_ASSERT_TRUE(fsm.transitioned());
  fsm.Update(in, 0.01f);
  TEST_ASSERT_FALSE(fsm.transitioned());

  TEST_ASSERT_EQUAL_UINT32(2, log.entries.size());
  TEST_ASSERT_EQUAL(FlightState::kArmed, log.entries[0]);
  TEST_ASSERT_EQUAL(FlightState::kBoost, log.entries[1]);
}

// --- Full nominal flight with detectors in the loop -----------------------

static void test_nominal_flight_sequence() {
  LaunchDetector launch;
  BurnoutDetector burnout;
  ApogeeDetector apogee;
  LandedDetector landed;
  FlightStateMachine fsm;

  struct Log {
    std::vector<FlightState> entries;
  } log;
  fsm.SetTransitionCallback(
      [](FlightState, FlightState to, void* ctx) { static_cast<Log*>(ctx)->entries.push_back(to); },
      &log);

  const float dt = 0.01f;  // 100 Hz loop
  const float g = 9.81f;
  float t = 0.0f, alt = 0.0f, vz = 0.0f;
  float t_liftoff = -1.0f;

  for (int i = 0; i < 40000 && fsm.state() != FlightState::kLanded; ++i) {
    // Synthetic truth: pad 2 s, boost 3.4 s at 50 m/s^2 net, drag coast,
    // chute descent at -6 m/s after apogee.
    const float t_launch = 2.0f;
    float spec_force;  // body-z specific force (what the IMU reads), m/s^2
    if (t < t_launch) {
      spec_force = g;
      vz = 0.0f;
    } else if (t < t_launch + 3.4f) {
      spec_force = g + 50.0f;
      vz += 50.0f * dt;
    } else if (vz > 0.0f) {
      const float drag = 3.0f;  // m/s^2, opposing motion
      spec_force = -drag;
      vz += (-g - drag) * dt;
    } else if (alt > 0.0f) {
      spec_force = g;  // steady under chute
      vz = -6.0f;
    } else {
      spec_force = g;
      vz = 0.0f;
    }
    alt += vz * dt;
    if (alt < 0.0f)
      alt = 0.0f;

    const float accel_mag = std::fabs(spec_force) + NoiseM(0.2f);
    const float alt_meas = alt + NoiseM(0.5f);
    const float gyro_mag = (fsm.state() == FlightState::kBoost) ? 0.5f : 0.02f;

    // Gate detector feeds by state, as the app layer will.
    FsmInput in;
    switch (fsm.state()) {
      case FlightState::kArmed:
        in.launch_detected = launch.Update(accel_mag, dt);
        break;
      case FlightState::kBoost:
        in.burnout_detected = burnout.Update(spec_force + NoiseM(0.2f), dt);
        break;
      case FlightState::kCoast:
        in.apogee_detected = apogee.Update(alt_meas, vz + NoiseM(0.2f));
        break;
      case FlightState::kDescent:
        in.landed_detected = landed.Update(alt_meas, gyro_mag, dt);
        break;
      default:
        break;
    }

    if (t >= 1.0f && fsm.state() == FlightState::kIdle)
      fsm.ExternalArm();
    fsm.Update(in, dt);
    if (fsm.transitioned() && fsm.state() == FlightState::kBoost)
      t_liftoff = t;
    t += dt;
  }

  TEST_ASSERT_EQUAL(FlightState::kLanded, fsm.state());
  // Every state visited, in order.
  const FlightState expect[] = {FlightState::kArmed,
                                FlightState::kBoost,
                                FlightState::kCoast,
                                FlightState::kApogee,
                                FlightState::kDescent,
                                FlightState::kLanded};
  TEST_ASSERT_EQUAL_UINT32(6, log.entries.size());
  for (size_t i = 0; i < 6; ++i)
    TEST_ASSERT_EQUAL(expect[i], log.entries[i]);
  // Launch detected shortly after ignition at t = 2 s.
  TEST_ASSERT_FLOAT_WITHIN(0.3f, 2.1f, t_liftoff);
  // Apogee tracked altitude is plausible for the profile.
  TEST_ASSERT_TRUE(apogee.max_alt_m() > 100.0f);
}

int main() {
  UNITY_BEGIN();
  RUN_TEST(test_launch_detector_sustained);
  RUN_TEST(test_launch_detector_rejects_transient);
  RUN_TEST(test_launch_detector_sees_every_f15_liftoff);
  RUN_TEST(test_launch_detector_ignores_the_pad);
  RUN_TEST(test_burnout_detector);
  RUN_TEST(test_apogee_detector_vz_path);
  RUN_TEST(test_apogee_detector_altitude_fallback);
  RUN_TEST(test_apogee_detector_noise_no_false_trigger);
  RUN_TEST(test_landed_detector);
  RUN_TEST(test_landed_detector_gyro_blip_restarts_window);
  RUN_TEST(test_fsm_cannot_leave_idle_without_arm);
  RUN_TEST(test_fsm_arm_and_disarm);
  RUN_TEST(test_fsm_disarm_ignored_in_flight);
  RUN_TEST(test_fsm_burnout_timeout);
  RUN_TEST(test_fsm_coast_timeout);
  RUN_TEST(test_fsm_apogee_is_transient);
  RUN_TEST(test_fsm_error_from_any_state_and_ground_reset);
  RUN_TEST(test_fsm_transition_flag_and_callback);
  RUN_TEST(test_nominal_flight_sequence);
  return UNITY_END();
}
