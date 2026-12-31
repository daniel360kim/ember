// Tests of the nozzle mounts (src/actuators/mount.h): where J6 and J7 go for a
// deflection, on an XY and on a polar mount.

#include <unity.h>

#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <random>

#include "../../src/actuators/mount.h"

using namespace actuators;

void setUp() {}
void tearDown() {}

namespace {

constexpr float kDt = 0.001f;
constexpr int kJ6 = 0, kJ7 = 1;
constexpr double kDeg = 3.14159265358979323846 / 180.0;

constexpr ServoCal kXy{90.0f, 6.0f, 1.0f, 3000, 15000};
constexpr ServoCal kTurn{90.0f, 1.0f, 1.0f, 0, 18000};
constexpr ServoCal kTilt{90.0f, 6.0f, 1.0f, 3000, 15000};
constexpr Mount kPolar{kMountPolar, 7.0f, 400.0f};

NozzleMount Make(const Mount& mount, const ServoCal& j6, const ServoCal& j7) {
  NozzleMount m;
  m.Set(mount, j6, j7);
  return m;
}
// A polar mount whose J6 turns the plane one to one, between two angles of it.
NozzleMount MakePolar(float r_lo, float r_hi, const Mount& mount = kPolar) {
  const auto cdeg = [](float r) { return static_cast<uint16_t>((r + 90.0f) * 100.0f); };
  return Make(mount, {90.0f, 1.0f, 1.0f, cdeg(r_lo), cdeg(r_hi)}, kTilt);
}

// Of a mount with kTurn and kTilt: what the servos say, not what x_deg() does.
float PlaneOf(const NozzleMount& m) {
  return m.servo_deg(kJ6) - 90.0f;
}
float TiltOf(const NozzleMount& m) {
  return (m.servo_deg(kJ7) - 90.0f) / 6.0f;
}

// The end of the nozzle in body axes, deg: p = [x, -y].
struct Point {
  double x, y;
  double size() const {
    return std::hypot(x, y);
  }
};
Point Towards(double direction_deg, double size) {
  return {size * std::cos(kDeg * direction_deg), size * std::sin(kDeg * direction_deg)};
}
Point NozzleOf(const NozzleMount& m) {
  return Towards(PlaneOf(m), TiltOf(m));
}
void Step(NozzleMount& m, const Point& p, float dt = kDt) {
  m.SetDeflection(static_cast<float>(p.x), static_cast<float>(-p.y), dt);
}
void Settle(NozzleMount& m, const Point& p, int ms = 2000) {
  for (int i = 0; i < ms; ++i)
    Step(m, p);
}
double Dot(const Point& a, const Point& b) {
  return a.x * b.x + a.y * b.y;
}

void CheckServos(const NozzleMount& m, float j6, float j7, float within = 0.01f) {
  TEST_ASSERT_FLOAT_WITHIN(within, j6, m.servo_deg(kJ6));
  TEST_ASSERT_FLOAT_WITHIN(within, j7, m.servo_deg(kJ7));
}
void CheckPoint(const Point& expected, const Point& actual, double within = 0.01) {
  TEST_ASSERT_FLOAT_WITHIN(within, expected.x, actual.x);
  TEST_ASSERT_FLOAT_WITHIN(within, expected.y, actual.y);
}

}  // namespace

// --- XY ---------------------------------------------------------------------------

// GimbalServos as it was before there were mounts and limits, bit for bit.
static void test_xy_is_what_it_was() {
  const AxisCal cal[] = {{92.68f, 5.357f, 1.0f}, {88.1f, 5.25f, -1.0f}};
  NozzleMount m = Make(kDefaultMount,
                       {cal[0].center_deg, cal[0].deg_per_deg, cal[0].sign, 3000, 15000},
                       {cal[1].center_deg, cal[1].deg_per_deg, cal[1].sign, 3000, 15000});
  SlewLimiter slew[2];
  std::mt19937 random(1);
  std::uniform_real_distribution<float> demand(-9.0f, 9.0f), tick(0.0005f, 0.005f);
  float target[2] = {};
  for (int i = 0; i < 20000; ++i) {
    if (i % 7 == 0) {
      target[0] = demand(random);
      target[1] = demand(random);
    }
    const float dt = tick(random);
    m.SetDeflection(target[0], target[1], dt);
    for (int axis = 0; axis < 2; ++axis) {
      const float d = slew[axis].Update(Clamp(target[axis], -5.0f, 5.0f), dt);
      const float before = Clamp(
          cal[axis].center_deg + cal[axis].sign * Clamp(d, -5.0f, 5.0f) * cal[axis].deg_per_deg,
          0.0f,
          180.0f);
      TEST_ASSERT_TRUE(before == m.servo_deg(axis));
      TEST_ASSERT_TRUE(d == (axis == 0 ? m.x_deg() : m.y_deg()));
    }
  }
}

static void test_xy_limit_is_a_setting() {
  for (const float limit : {1.0f, 5.0f, 9.5f}) {
    NozzleMount m = Make({kMountXy, limit, 400.0f}, kXy, kXy);
    for (int i = 0; i < 200; ++i)
      m.SetDeflection(20.0f, -20.0f, kDt);  // a square: both axes all the way
    TEST_ASSERT_FLOAT_WITHIN(1e-4f, limit, m.x_deg());
    TEST_ASSERT_FLOAT_WITHIN(1e-4f, -limit, m.y_deg());
    CheckServos(m, 90.0f + 6.0f * limit, 90.0f - 6.0f * limit);
  }
}

// --- Limits of the servos ----------------------------------------------------------

static void test_no_servo_goes_past_its_limits() {
  std::mt19937 random(2);
  std::uniform_real_distribution<float> demand(-20.0f, 20.0f), angle(-50.0f, 230.0f);
  for (const uint8_t kind : {kMountXy, kMountPolar}) {
    const ServoCal j6{90.0f, 3.0f, -1.0f, 8000, 9550}, j7{100.0f, 6.0f, 1.0f, 8250, 11111};
    NozzleMount m = Make({kind, 8.0f, 2000.0f}, j6, j7);
    float x = 0.0f, y = 0.0f, lowest[2] = {180, 180}, highest[2] = {};
    for (int i = 0; i < 100000; ++i) {
      if (i % 50 == 0) {
        x = demand(random);
        y = demand(random);
        if (i % 1000 == 0)
          m.Hold(i / 1000 % 2, angle(random));
        if (i % 1000 == 500)
          m.EndHold(i / 1000 % 2);
        if (i % 5000 == 0)
          m.Center();
      }
      m.SetDeflection(x, y, kDt);
      for (const int servo : {kJ6, kJ7}) {
        lowest[servo] = std::min(lowest[servo], m.servo_deg(servo));
        highest[servo] = std::max(highest[servo], m.servo_deg(servo));
      }
    }
    // They have been there, and no further.
    TEST_ASSERT_EQUAL_FLOAT(80.0f, lowest[kJ6]);
    TEST_ASSERT_EQUAL_FLOAT(95.5f, highest[kJ6]);
    TEST_ASSERT_EQUAL_FLOAT(82.5f, lowest[kJ7]);
    TEST_ASSERT_EQUAL_FLOAT(111.11f, highest[kJ7]);
  }
}

static void test_new_limits_move_a_servo_that_stands_outside() {
  NozzleMount m = Make(kDefaultMount, kXy, kXy);
  Settle(m, {4.0, 4.0});  // x = 4, y = -4
  CheckServos(m, 114.0f, 66.0f);
  m.SetCalibration(kJ6, {90.0f, 6.0f, 1.0f, 7000, 10000});
  CheckServos(m, 100.0f, 66.0f);
  m.SetCalibration(kJ6, kXy);
  CheckServos(m, 114.0f, 66.0f);  // the deflection has not been forgotten
  // A servo that is held stays, but not outside of its limits.
  m.Hold(kJ7, 40.0f);
  m.SetCalibration(kJ7, {95.0f, 5.0f, -1.0f, 3000, 15000});
  CheckServos(m, 114.0f, 40.0f);
  TEST_ASSERT_FLOAT_WITHIN(1e-3f, 11.0f, m.y_deg());
  m.SetCalibration(kJ7, {95.0f, 5.0f, -1.0f, 6000, 15000});
  CheckServos(m, 114.0f, 60.0f);
  TEST_ASSERT_FLOAT_WITHIN(1e-3f, 7.0f, m.y_deg());
  TEST_ASSERT_TRUE(m.held(kJ7));
  m.SetCalibration(kJ7, kXy);
  CheckServos(m, 114.0f, 60.0f);  // stays, where it now is

  // On a polar mount the plane goes along with the limits of J6, and with it
  // what the nozzle does.
  m = MakePolar(-90.0f, 90.0f);
  Settle(m, Towards(70.0, 6.0));
  CheckServos(m, 160.0f, 126.0f);
  m.SetCalibration(kJ6, {90.0f, 1.0f, 1.0f, 3000, 13000});
  CheckServos(m, 130.0f, 126.0f);
  TEST_ASSERT_FLOAT_WITHIN(0.01f, 6.0f * std::cos(40.0 * kDeg), m.x_deg());
  TEST_ASSERT_FLOAT_WITHIN(0.01f, -6.0f * std::sin(40.0 * kDeg), m.y_deg());
}

// --- Polar: geometry ------------------------------------------------------------------

static void test_polar_starts_straight_at_zero() {
  NozzleMount m = Make(kPolar, {97.0f, 0.95f, -1.0f, 400, 17600}, {86.5f, 5.2f, 1.0f, 3000, 14000});
  CheckServos(m, 97.0f, 86.5f, 1e-4f);
  TEST_ASSERT_EQUAL_FLOAT(0.0f, m.x_deg());
  TEST_ASSERT_EQUAL_FLOAT(0.0f, m.y_deg());
}

static void test_polar_signs() {
  // r counts from body +x towards +y about the nose, and y_deg takes the end of
  // the nozzle towards -y.
  const struct {
    float x_deg, y_deg, r, t;
  } cases[] = {{4.0f, 0.0f, 0.0f, 4.0f},
               {-4.0f, 0.0f, 0.0f, -4.0f},
               {3.0f, -3.0f, 45.0f, 4.2426f},
               {-3.0f, 3.0f, 45.0f, -4.2426f},
               {3.0f, 3.0f, -45.0f, 4.2426f},
               {-3.0f, -3.0f, -45.0f, -4.2426f}};
  for (const auto& c : cases) {
    // Calibrations with the opposite sign turn the servos the other way.
    NozzleMount m = Make(kPolar, {97.0f, 0.9f, -1.0f, 0, 18000}, {86.5f, 5.2f, -1.0f, 3000, 15000});
    for (int i = 0; i < 1000; ++i)
      m.SetDeflection(c.x_deg, c.y_deg, kDt);
    CheckServos(m, 97.0f - 0.9f * c.r, 86.5f - 5.2f * c.t);
    TEST_ASSERT_FLOAT_WITHIN(1e-3f, c.x_deg, m.x_deg());
    TEST_ASSERT_FLOAT_WITHIN(1e-3f, c.y_deg, m.y_deg());
  }
}

static void test_polar_reaches_every_direction() {
  for (int direction = -180; direction <= 180; direction += 3) {
    // From the centre exactly, as the plane then is at r = 0.
    const Point p = Towards(direction, 6.0);
    NozzleMount m = MakePolar(-90.0f, 90.0f);
    Settle(m, p);
    CheckPoint(p, NozzleOf(m));
    TEST_ASSERT_FLOAT_WITHIN(1e-3f, p.x, m.x_deg());
    TEST_ASSERT_FLOAT_WITHIN(1e-3f, -p.y, m.y_deg());
    // From anywhere else no more than the 20° off that a stop is good for.
    for (int from = -180; from < 180; from += 20) {
      Settle(m, Towards(from, 5.0), 1000);
      Settle(m, p, 1000);
      const Point nozzle = NozzleOf(m);
      const double cosine = Dot(p, nozzle) / (p.size() * nozzle.size());
      TEST_ASSERT_TRUE(cosine > std::cos(20.01 * kDeg));
      TEST_ASSERT_FLOAT_WITHIN(0.01f, 6.0 * cosine, nozzle.size());
    }
  }
}

static void test_polar_limit_is_a_circle() {
  for (const float limit : {1.0f, 8.0f, 15.0f}) {
    NozzleMount m = MakePolar(-90.0f, 90.0f, {kMountPolar, limit, 400.0f});
    m.SetCalibration(kJ7, {90.0f, 5.0f, 1.0f, 0, 18000});
    for (int i = 0; i < 1000; ++i)
      m.SetDeflection(20.0f, 20.0f, kDt);
    TEST_ASSERT_FLOAT_WITHIN(1e-3f, limit * std::sqrt(0.5f), m.x_deg());
    TEST_ASSERT_FLOAT_WITHIN(1e-3f, limit * std::sqrt(0.5f), m.y_deg());
    CheckServos(m, 45.0f, 90.0f + 5.0f * limit);
  }
}

static void test_polar_small_deflections_do_not_turn_the_plane() {
  NozzleMount m = MakePolar(-90.0f, 90.0f);
  Settle(m, Towards(30.0, 5.0));
  for (int direction = 0; direction < 360; direction += 10) {
    Settle(m, Towards(direction, 0.249), 100);
    CheckServos(m, 120.0f, 90.0f + 6.0f * 0.249f * std::cos((direction - 30.0) * kDeg));
  }
  Settle(m, {0.0, 0.0}, 100);
  CheckServos(m, 120.0f, 90.0f);
  Settle(m, Towards(60.0, 0.251), 500);
  CheckServos(m, 150.0f, 90.0f + 6.0f * 0.251f);
}

// --- Polar: the way there ----------------------------------------------------------------

static void test_polar_turns_and_tilts_no_faster_than_allowed() {
  for (const float turn_dps : {30.0f, 400.0f, 2000.0f}) {
    NozzleMount m = MakePolar(-90.0f, 90.0f, {kMountPolar, 8.0f, turn_dps});
    const Point p = Towards(80.0, 8.0);
    float r = 0.0f, t = 0.0f;
    int ticks = 0;
    for (; PlaneOf(m) < 79.99f && ticks < 5000; ++ticks) {
      Step(m, p);
      TEST_ASSERT_FLOAT_WITHIN(0.01f, std::min(turn_dps * kDt * (ticks + 1), 80.0f), PlaneOf(m));
      TEST_ASSERT_TRUE(PlaneOf(m) >= r && std::fabs(TiltOf(m) - t) < 130.0f * kDt + 1e-4f);
      r = PlaneOf(m);
      t = TiltOf(m);
    }
    TEST_ASSERT_INT_WITHIN(1, std::ceil(80.0f / (turn_dps * kDt)), ticks);
  }
}

static void test_polar_is_continuous_while_the_demand_circles() {
  for (const double rate_dps : {-300.0, -90.0, -20.0, 20.0, 90.0, 300.0}) {
    NozzleMount m = MakePolar(-90.0f, 90.0f);
    Settle(m, Towards(0.0, 6.0));
    Point last = NozzleOf(m);
    float r = PlaneOf(m);
    int rounds = 0, off = 0, ticks = 0;
    bool going_round = false;
    for (double turned = 0.0; turned < 1080.0; turned += std::fabs(rate_dps) * kDt, ++ticks) {
      const Point p = Towards(std::copysign(turned, rate_dps), 6.0);
      Step(m, p);
      const Point now = NozzleOf(m);
      // What the plane (6° at 0.4° per tick) and the tilt (0.2°) can do in a tick.
      TEST_ASSERT_TRUE(std::hypot(now.x - last.x, now.y - last.y) < 0.042 + 0.2 + 1e-3);
      TEST_ASSERT_TRUE(std::fabs(PlaneOf(m) - r) < 0.4f + 1e-3f);
      TEST_ASSERT_TRUE(Dot(p, now) > -1e-3);
      const double error = std::hypot(p.x - now.x, p.y - now.y);
      off += error > 6.0 * std::sin(20.0 * kDeg) + 0.1;
      // On a stop the plane goes round to the other side, against the demand.
      const bool backwards = (PlaneOf(m) - r) * rate_dps < -1e-6;
      rounds += backwards && !going_round;
      going_round = backwards;
      last = now;
      r = PlaneOf(m);
    }
    // Once for every half circle and no more; three circles have six, and the last of
    // them may still be to come. Outside of these turns the nozzle is where it should be.
    TEST_ASSERT_INT_WITHIN(1, 6, rounds);
    const double turning_s = 160.0 / (400.0 + std::fabs(rate_dps));
    TEST_ASSERT_TRUE(off * kDt < 6 * (turning_s + 0.05));
  }
}

static void test_polar_never_pushes_to_the_wrong_side() {
  std::mt19937 random(3);
  std::uniform_real_distribution<double> uniform(-1.0, 1.0);
  int crossings = 0;
  for (const auto& range : {PlaneRange{-90, 90}, PlaneRange{-80, 80}, PlaneRange{-10, 70}}) {
    for (int line = 0; line < 400; ++line) {
      NozzleMount m = MakePolar(range.lo, range.hi);
      // Right through the centre, or past it at some distance, at up to 100°/s.
      const double direction = 180.0 * uniform(random);
      const double aside = line % 4 == 0 ? 0.0 : 1.5 * uniform(random);
      const double speed = 55.0 + 45.0 * uniform(random);
      const auto at = [&](double along) {
        const Point a = Towards(direction, along), b = Towards(direction + 90.0, aside);
        return Point{a.x + b.x, a.y + b.y};
      };
      Settle(m, at(-7.0), 1000);
      TEST_ASSERT_TRUE(Dot(at(-7.0), NozzleOf(m)) > 0.0);
      for (double along = -7.0; along < 7.0; along += speed * kDt) {
        Step(m, at(along));
        TEST_ASSERT_TRUE(Dot(at(along), NozzleOf(m)) >= -1e-4);
      }
      ++crossings;
    }
  }
  TEST_ASSERT_EQUAL_INT(1200, crossings);
}

// --- Polar: stops ----------------------------------------------------------------------------

static void test_polar_stays_at_a_stop_while_the_demand_sways() {
  NozzleMount m = MakePolar(-90.0f, 90.0f);
  Settle(m, Towards(85.0, 6.0));
  for (int i = 0; i < 20000; ++i) {
    // Around the stop at +90, 19.5° to both sides.
    const double direction = 90.0 + 19.5 * std::sin(0.004 * i);
    Step(m, Towards(direction, 6.0));
    TEST_ASSERT_TRUE(PlaneOf(m) > 70.0f && TiltOf(m) > 5.5f);
  }
  // A little further and it goes round, and then it is the other stop that holds.
  Settle(m, Towards(109.9, 6.0));
  CheckServos(m, 180.0f, 90.0f + 36.0f * std::cos(19.9 * kDeg));
  Settle(m, Towards(110.1, 6.0));
  CheckServos(m, 90.0f - 69.9f, 90.0f - 36.0f);
  Settle(m, Towards(95.0, 6.0));
  CheckServos(m, 90.0f - 85.0f, 90.0f - 36.0f);
  Settle(m, Towards(75.0, 6.0));
  CheckServos(m, 0.0f, 90.0f - 36.0f * std::cos(15.0 * kDeg));
  Settle(m, Towards(65.0, 6.0));
  CheckServos(m, 90.0f + 65.0f, 90.0f + 36.0f);
}

static void test_polar_with_part_of_the_range() {
  // The example of the protocol: limits 10..170, centre 90, ratio 1.
  const PlaneRange range = RangeOfPlane({90.0f, 1.0f, 1.0f}, 10.0f, 170.0f);
  TEST_ASSERT_EQUAL_FLOAT(-80.0f, range.lo);
  TEST_ASSERT_EQUAL_FLOAT(80.0f, range.hi);
  NozzleMount m = MakePolar(-80.0f, 80.0f);
  Settle(m, Towards(89.0, 6.0));
  CheckServos(m, 170.0f, 90.0f + 36.0f * std::cos(9.0 * kDeg));
  Settle(m, Towards(-140.0, 6.0));  // as good as 40
  CheckServos(m, 130.0f, 90.0f - 36.0f);

  // Less than half a turn: where neither side is reached, the stop that is nearer.
  m = MakePolar(-30.0f, 30.0f);
  Settle(m, Towards(60.0, 6.0));
  CheckServos(m, 120.0f, 90.0f + 36.0f * std::cos(30.0 * kDeg));
  Settle(m, Towards(100.0, 6.0));  // 70 past the one, and -80 is 50 past the other
  CheckServos(m, 60.0f, 90.0f - 36.0f * std::cos(50.0 * kDeg));
  Settle(m, Towards(-170.0, 6.0));
  CheckServos(m, 100.0f, 90.0f - 36.0f);

  // The centre near one end, which is just as good as in the middle.
  for (int direction = -180; direction < 180; direction += 7) {
    m = Make(kPolar, {10.0f, 1.0f, 1.0f, 0, 18000}, kTilt);
    CheckServos(m, 10.0f, 90.0f);
    Settle(m, Towards(direction, 6.0));
    const float r = m.servo_deg(kJ6) - 10.0f;
    const double off = std::fabs(std::remainder(direction - r, 180.0));
    TEST_ASSERT_TRUE(off < 0.01 || (off < 20.0 && (r < -9.99f || r > 169.99f)));
  }
}

static void test_polar_range_from_the_calibration() {
  const auto check = [](const AxisCal& cal, float low, float high, float lo, float hi) {
    const PlaneRange range = RangeOfPlane(cal, low, high);
    TEST_ASSERT_FLOAT_WITHIN(1e-3f, lo, range.lo);
    TEST_ASSERT_FLOAT_WITHIN(1e-3f, hi, range.hi);
  };
  check({90.0f, 1.0f, 1.0f}, 0.0f, 180.0f, -90.0f, 90.0f);
  check({97.0f, 1.0f, -1.0f}, 4.0f, 176.0f, -79.0f, 93.0f);
  check({90.0f, 2.0f, 1.0f}, 0.0f, 180.0f, -45.0f, 45.0f);
  check({90.0f, 0.2f, 1.0f}, 0.0f, 180.0f, -180.0f, 180.0f);  // no more than a turn
  check({0.0f, 0.5f, -1.0f}, 0.0f, 80.0f, -160.0f, 0.0f);
}

// --- Polar: against the five steps -----------------------------------------------------------

// ground_station/docs/protocol.md word by word, one tick from where the mount is.
struct Steps {
  double r, t;
  bool close;  // to a point where the tick would go another way

  Steps(double px, double py, double r0, double t0, PlaneRange range, const Mount& mount) {
    close = false;
    // 1.
    const double size = std::hypot(px, py);
    if (size > mount.limit_deg) {
      px *= mount.limit_deg / size;
      py *= mount.limit_deg / size;
    }
    close |= std::fabs(size - 0.25) < 1e-3;
    double target = r0;
    if (size > 0.25) {
      // 2.
      double c = std::atan2(py, px) / kDeg;
      while (c > r0 + 90.0)
        c -= 180.0;
      while (c < r0 - 90.0)
        c += 180.0;
      close |= 90.0 - std::fabs(c - r0) < 1e-2;
      const auto outside = [&](double a) {
        return a > range.hi ? a - range.hi : a < range.lo ? range.lo - a : 0.0;
      };
      const auto stop = [&](double a) { return a > range.hi ? range.hi : range.lo; };
      close |= std::fabs(outside(c) - 20.0) < 1e-2;
      if (outside(c) == 0.0) {  // 3.
        target = c;
      } else if (outside(c) <= 20.0) {
        target = stop(c);
      } else {  // 4.
        target = stop(c);
        double least = outside(c);
        for (const double other : {c - 180.0, c + 180.0}) {
          close |= std::fabs(outside(other) - outside(c)) < 1e-2;
          if (outside(other) == 0.0) {
            target = other;
            break;
          }
          if (outside(other) < least - 0.5) {
            target = stop(other);
            least = outside(other);
          }
        }
      }
    }
    // 5.
    const double turn = mount.turn_dps * kDt, tilt = 130.0 * kDt;
    r = r0 + std::max(-turn, std::min(turn, target - r0));
    const double wanted = px * std::cos(kDeg * r) + py * std::sin(kDeg * r);
    t = t0 + std::max(-tilt, std::min(tilt, wanted - t0));
  }
};

static void test_polar_does_the_five_steps() {
  std::mt19937 random(4);
  std::uniform_real_distribution<double> uniform(0.0, 1.0);
  const auto between = [&](double lo, double hi) { return lo + (hi - lo) * uniform(random); };
  int compared = 0;
  for (int run = 0; run < 400; ++run) {
    const Mount mount{kMountPolar,
                      static_cast<float>(between(1.0, 9.0)),
                      static_cast<float>(between(30.0, 2000.0))};
    const auto lo = static_cast<uint16_t>(between(0.0, 90.0)) * 100;
    const auto hi = static_cast<uint16_t>(between(90.0, 180.0)) * 100;
    if (hi - lo < 1000)
      continue;
    const PlaneRange range{lo / 100.0f - 90.0f, hi / 100.0f - 90.0f};
    NozzleMount m = MakePolar(range.lo, range.hi, mount);
    double px = 0.0, py = 0.0, vx = 0.0, vy = 0.0;
    for (int i = 0; i < 1000; ++i) {
      if (i % 100 == 0) {
        px = between(-9.0, 9.0) * (run % 5 == 0 ? 0.05 : 1.0);
        py = between(-9.0, 9.0) * (run % 5 == 0 ? 0.05 : 1.0);
        vx = between(-50.0, 50.0);
        vy = between(-50.0, 50.0);
      }
      px += vx * kDt;
      py += vy * kDt;
      const Steps expected(px, py, PlaneOf(m), TiltOf(m), range, mount);
      Step(m, {px, py});
      if (expected.close)
        continue;
      ++compared;
      TEST_ASSERT_FLOAT_WITHIN(1e-3f, expected.r, PlaneOf(m));
      TEST_ASSERT_FLOAT_WITHIN(1e-3f, expected.t, TiltOf(m));
      TEST_ASSERT_FLOAT_WITHIN(1e-3f, expected.t * std::cos(kDeg * expected.r), m.x_deg());
      TEST_ASSERT_FLOAT_WITHIN(1e-3f, -expected.t * std::sin(kDeg * expected.r), m.y_deg());
    }
  }
  TEST_ASSERT_GREATER_THAN_INT(300000, compared);
}

// --- Holding, centring, changing
// ------------------------------------------------------------------

static void test_xy_holds_are_per_axis() {
  NozzleMount m = Make(kDefaultMount, kXy, kXy);
  m.Hold(kJ6, 123.45f);
  TEST_ASSERT_EQUAL_FLOAT(123.45f, m.servo_deg(kJ6));
  TEST_ASSERT_FLOAT_WITHIN(1e-3f, 5.575f, m.x_deg());  // may be more than the limit
  Settle(m, {1.0, -2.0}, 100);
  CheckServos(m, 123.45f, 102.0f);
  m.EndHold(1);  // which nobody holds
  TEST_ASSERT_TRUE(m.held(kJ6) && !m.held(kJ7));
  m.EndHold(0);
  TEST_ASSERT_FALSE(m.held(kJ6));
  CheckServos(m, 123.45f, 102.0f);
  m.SetDeflection(1.0f, 2.0f, kDt);
  CheckServos(m, 123.45f - 1.2f, 102.0f);  // slewed from where it was
  Settle(m, {1.0, -2.0}, 100);
  CheckServos(m, 96.0f, 102.0f);
}

static void test_polar_holds() {
  // While J6 is held, J7 gives what it can in that plane.
  NozzleMount m = MakePolar(-90.0f, 90.0f);
  m.Hold(kJ6, 120.0f);
  Settle(m, Towards(0.0, 6.0));
  CheckServos(m, 120.0f, 90.0f + 36.0f * std::cos(30.0 * kDeg));
  Settle(m, Towards(-60.0, 6.0));
  CheckServos(m, 120.0f, 90.0f);
  // While J7 is held, J6 still turns to where the demand is.
  m.Center();
  m.Hold(kJ7, 144.0f);  // 9°
  Settle(m, Towards(50.0, 6.0));
  CheckServos(m, 140.0f, 144.0f);
  TEST_ASSERT_FLOAT_WITHIN(1e-3f, 9.0f * std::cos(50.0 * kDeg), m.x_deg());
  TEST_ASSERT_FLOAT_WITHIN(1e-3f, -9.0f * std::sin(50.0 * kDeg), m.y_deg());
  // Either axis of the nozzle needs both servos.
  for (const int axis : {0, 1}) {
    m.Hold(kJ6, 45.0f);
    m.Hold(kJ7, 60.0f);
    m.EndHold(axis);
    TEST_ASSERT_FALSE(m.held(kJ6) || m.held(kJ7));
    CheckServos(m, 45.0f, 60.0f);
  }
  Settle(m, Towards(50.0, 6.0));
  CheckServos(m, 140.0f, 126.0f);
}

// J6 may turn further than r is ever sent. It finds its way back.
static void test_polar_comes_back_from_a_hold_beyond_the_range() {
  NozzleMount m = Make(kPolar, {90.0f, 0.2f, 1.0f, 0, 18000}, kTilt);
  m.Hold(kJ6, 180.0f);  // r = 450
  m.Hold(kJ7, 96.0f);
  TEST_ASSERT_FLOAT_WITHIN(1e-3f, 0.0f, m.x_deg());
  TEST_ASSERT_FLOAT_WITHIN(1e-3f, -1.0f, m.y_deg());
  m.EndHold(0);
  const Point p = Towards(-20.0, 6.0);
  Settle(m, p);
  TEST_ASSERT_FLOAT_WITHIN(0.01f, p.x, m.x_deg());
  TEST_ASSERT_FLOAT_WITHIN(0.01f, -p.y, m.y_deg());
  TEST_ASSERT_TRUE(std::fabs(m.servo_deg(kJ6) - 90.0f) <= 36.01f);  // ±180 / 5
}

static void test_centre_and_another_mount() {
  NozzleMount m = MakePolar(-90.0f, 90.0f);
  Settle(m, Towards(50.0, 6.0));
  m.Hold(kJ7, 40.0f);
  m.Center();
  CheckServos(m, 90.0f, 90.0f, 1e-4f);
  TEST_ASSERT_FALSE(m.held(kJ7));
  m.Hold(kJ6, 40.0f);
  m.Set(kDefaultMount, {92.0f, 6.0f, 1.0f, 3000, 15000}, {87.0f, 5.0f, -1.0f, 3000, 15000});
  CheckServos(m, 92.0f, 87.0f, 1e-4f);
  TEST_ASSERT_FALSE(m.held(kJ6));
  // The turning speed is only for the plane of a polar mount.
  m.Set({kMountXy, 5.0f, 30.0f}, kXy, kXy);
  m.SetDeflection(5.0f, 5.0f, kDt);
  CheckServos(m, 91.2f, 91.2f, 1e-3f);
  m.Set({kMountPolar, 5.0f, 30.0f}, kTurn, kTilt);
  m.SetDeflection(0.0f, -5.0f, 0.01f);
  TEST_ASSERT_FLOAT_WITHIN(1e-3f, 0.3f, std::fabs(PlaneOf(m)));
}

static void test_polar_ignores_a_demand_that_is_none() {
  NozzleMount m = MakePolar(-90.0f, 90.0f);
  Settle(m, Towards(50.0, 6.0));
  for (const float bad : {NAN, INFINITY, -INFINITY}) {
    m.SetDeflection(bad, 1.0f, kDt);
    m.SetDeflection(1.0f, bad, kDt);
    CheckServos(m, 140.0f, 126.0f);
  }
  Settle(m, Towards(30.0, 5.0));
  CheckServos(m, 120.0f, 120.0f);
}

int main() {
  UNITY_BEGIN();
  RUN_TEST(test_xy_is_what_it_was);
  RUN_TEST(test_xy_limit_is_a_setting);
  RUN_TEST(test_no_servo_goes_past_its_limits);
  RUN_TEST(test_new_limits_move_a_servo_that_stands_outside);
  RUN_TEST(test_polar_starts_straight_at_zero);
  RUN_TEST(test_polar_signs);
  RUN_TEST(test_polar_reaches_every_direction);
  RUN_TEST(test_polar_limit_is_a_circle);
  RUN_TEST(test_polar_small_deflections_do_not_turn_the_plane);
  RUN_TEST(test_polar_turns_and_tilts_no_faster_than_allowed);
  RUN_TEST(test_polar_is_continuous_while_the_demand_circles);
  RUN_TEST(test_polar_never_pushes_to_the_wrong_side);
  RUN_TEST(test_polar_stays_at_a_stop_while_the_demand_sways);
  RUN_TEST(test_polar_with_part_of_the_range);
  RUN_TEST(test_polar_range_from_the_calibration);
  RUN_TEST(test_polar_does_the_five_steps);
  RUN_TEST(test_xy_holds_are_per_axis);
  RUN_TEST(test_polar_holds);
  RUN_TEST(test_polar_comes_back_from_a_hold_beyond_the_range);
  RUN_TEST(test_centre_and_another_mount);
  RUN_TEST(test_polar_ignores_a_demand_that_is_none);
  return UNITY_END();
}
