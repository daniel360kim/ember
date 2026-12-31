// What the board knows about its servos: the calibration of each, with the
// limits that it never goes past, and the kind of mount that J6 and J7 move.
// Here are the numbers, which of them are allowed, and the records that keep
// them in the EEPROM (calibration_store.h reads and writes those).
// Pure — no Arduino.h; unit-tested on native.
//
// Everything has a record of its own, so that a damaged one, or a power cut
// while one is written, costs only what is in it. J6 and J7 have one for each
// kind of mount: changing the mount and changing it back loses nothing.

#pragma once

#include <cstddef>
#include <cstdint>

#include "gimbal_math.h"

namespace actuators {

// Servo numbers of the wire protocol (CMD_SERVO_TEST, CMD_CAL_SET, ...).
enum : uint8_t {
  kServoDeploy = 0,
  kServoJ6 = 1,
  kServoJ7 = 2,
  kServoCount = 3,
};

// --- Mount --------------------------------------------------------------------

// What the nozzle hangs in. mount.h has the geometry.
enum : uint8_t {
  kMountXy = 0,     // J6 deflects the nozzle in x, J7 in y
  kMountPolar = 1,  // J6 turns the plane in which J7 tilts the nozzle, to both sides
  kMountKinds = 2,
};

struct Mount {
  uint8_t kind;
  float limit_deg;  // how far the nozzle goes: on each axis (XY), in any direction (polar)
  float turn_dps;   // how fast J6 turns the plane; polar only
};

// The mount of a board whose EEPROM holds none, and what a polar one starts with
// in the ground station.
inline constexpr Mount kDefaultMount{kMountXy, kMaxGimbalDeg, 400.0f};
inline constexpr Mount kDefaultPolarMount{kMountPolar, kMaxGimbalDeg, 400.0f};

inline constexpr float kMinLimitDeg = 1.0f;
inline constexpr float kMaxLimitDeg = 15.0f;
inline constexpr float kMinTurnDps = 30.0f;
inline constexpr float kMaxTurnDps = 2000.0f;

bool ValidMount(const Mount& mount);

// --- Calibration ----------------------------------------------------------------

// Calibration of one servo as the protocol and the EEPROM carry it:
//   deploy:  a = angle that holds the chute, b = angle that releases it, c = 0
//   J6, J7:  a, b, c = center_deg, deg_per_deg, sign of AxisCal
// Limits in hundredths of a degree: nothing ever drives the servo past them.
struct ServoCal {
  float a;
  float b;
  float c;
  uint16_t low_cdeg;
  uint16_t high_cdeg;

  float low_deg() const {
    return low_cdeg / 100.0f;
  }
  float high_deg() const {
    return high_cdeg / 100.0f;
  }
};

inline AxisCal ToAxisCal(const ServoCal& cal) {
  return AxisCal{cal.a, cal.b, cal.c};
}

inline constexpr uint16_t kServoMaxCdeg = 18000;
inline constexpr uint16_t kMinSpanCdeg = 1000;  // between the two limits
inline constexpr float kMinDegPerDeg = 0.2f;
inline constexpr float kMaxDegPerDeg = 12.0f;
// Closer together than this the two angles cannot both do their job, and a
// released chute would be hard to tell from a stowed one.
inline constexpr float kMinDeployTravelDeg = 10.0f;

// Whether `cal` may be applied to `servo`: finite, the numbers above, and with
// the angles that matter inside the limits, which are both angles of the deploy
// servo and the centre of J6 and J7. A full deflection may lie outside: it is
// cut off there.
bool ValidCal(uint8_t servo, const ServoCal& cal);

// --- EEPROM records ---------------------------------------------------------------

// Where the calibration of a servo is kept, given the kind of mount.
inline constexpr uint8_t kCalSlots = 5;
inline constexpr uint8_t CalSlot(uint8_t mount_kind, uint8_t servo) {
  return servo == kServoDeploy ? 0 : static_cast<uint8_t>(2 * mount_kind + servo);
}

// Little-endian, and the CRC is the one of the wire protocol, over all before it:
//   calibration: magic u16 | layout u8 | slot u8 | a, b, c f32 | low, high u16 | crc16 u16
//   mount:       magic u16 | layout u8 | kind u8 | limit, turn f32 | crc16 u16
inline constexpr uint16_t kCalMagic = 0x4C43;    // "CL"
inline constexpr uint16_t kMountMagic = 0x544D;  // "MT"
inline constexpr uint8_t kCalLayout = 2;         // bump when the record changes
inline constexpr uint8_t kMountLayout = 1;       // likewise
inline constexpr size_t kCalRecordSize = 22;
inline constexpr size_t kMountRecordSize = 14;

void EncodeCal(uint8_t slot, const ServoCal& cal, uint8_t record[kCalRecordSize]);
void EncodeMount(const Mount& mount, uint8_t record[kMountRecordSize]);

// Reads a record into `cal` or `mount`. Returns false and leaves that, which
// should hold the defaults, untouched unless magic, layout, slot and CRC are
// right and the values are valid.
bool DecodeCal(uint8_t slot, const uint8_t record[kCalRecordSize], ServoCal* cal);
bool DecodeMount(const uint8_t record[kMountRecordSize], Mount* mount);

}  // namespace actuators
