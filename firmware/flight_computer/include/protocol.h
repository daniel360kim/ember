// Ember wire protocol v2 — the single source of truth for the frame format
// spoken over USB serial and the NRF24 link (identical bytes on both).
//
// Version 2 added the servo calibration with its limits (kCmdCalGet, kCmdCalSet,
// kCalData), the kind of nozzle mount (kCmdMountGet, kCmdMountSet, kMountData),
// kCmdServoRaw, kTelemServo and AckStatus::kStorageFailed. Of what version 1 had,
// only the version byte has changed.
//
// Mirrored by the ground station: ground_station/docs/protocol.md (spec) and
// ground_station/src/ember_proto/ (Python implementation). Golden test vectors
// shared by both sides live in ground_station/shared/test_vectors.json — keep
// all three in sync with this header and bump PROTOCOL_VERSION on any wire
// change.
//
// Frame layout (little-endian throughout):
//   0xEB 0x90 | len u8 | type u8 | ver u8 | payload[len] | crc16 u16 LE
// crc16 = CRC-16/CCITT-FALSE (poly 0x1021, init 0xFFFF) over len..payload.
// len counts payload bytes only, len <= 25 so a whole frame fits one NRF24
// packet (32 B). No fragmentation on the radio path; USB uses the same frames
// back to back.
//
// Pure C++17, no Arduino.h — compiled by the native test env.

#pragma once

#include <cstddef>
#include <cstdint>

namespace proto {

inline constexpr uint8_t SYNC0 = 0xEB;
inline constexpr uint8_t SYNC1 = 0x90;
inline constexpr uint8_t PROTOCOL_VERSION = 2;
inline constexpr size_t MAX_PAYLOAD = 25;
inline constexpr size_t FRAME_OVERHEAD = 7;  // sync(2) + len + type + ver + crc(2)
inline constexpr size_t MAX_FRAME = MAX_PAYLOAD + FRAME_OVERHEAD;  // 32

// Command payload magics — a command carrying the wrong magic is NACKed.
inline constexpr uint32_t ARM_MAGIC = 0x41524D21;     // "ARM!"
inline constexpr uint32_t DEPLOY_MAGIC = 0x44504C59;  // "DPLY"

enum class MsgType : uint8_t {
  // Telemetry (downlink) 0x10–0x1F
  kTelemFast = 0x10,    // full rate: attitude, gyro, gimbal, alt, state
  kTelemStatus = 0x11,  // 1 Hz: rails, temp, vz, max alt, loop health
  kTelemImu = 0x12,     // full rate: raw accelerometer
  kTelemServo = 0x13,   // v2; 10 Hz, USB only: where the servos are commanded to

  // Commands (uplink) 0x20–0x3F
  kCmdPing = 0x20,
  kCmdArm = 0x21,         // u32 ARM_MAGIC
  kCmdDisarm = 0x22,      // no payload; refused from launch to landing
  kCmdDeployTest = 0x23,  // u32 DEPLOY_MAGIC; ground + disarmed only
  kCmdStatusReq = 0x24,   // request an immediate TelemStatus
  kCmdPidSet = 0x25,
  kCmdPidGet = 0x26,
  kCmdServoTest = 0x27,  // ground + disarmed only
  kCmdGimbalJog = 0x28,  // ground + disarmed only
  kCmdAltZero = 0x29,
  kCmdTelemRate = 0x2A,
  kCmdLogList = 0x2B,  // USB only — too slow over radio
  kCmdLogRead = 0x2C,  // USB only
  kCmdTestRun = 0x2D,
  kCmdTestList = 0x2E,
  kCmdCalGet = 0x2F,    // v2; answered with kCalData
  kCmdCalSet = 0x30,    // v2; IDLE only
  kCmdServoRaw = 0x31,  // v2; IDLE only
  kCmdMountGet = 0x32,  // v2; answered with kMountData
  kCmdMountSet = 0x33,  // v2; IDLE only

  // Replies (downlink) 0x40+
  kAck = 0x40,  // every command is answered with one Ack (status may be error)
  kPidGains = 0x45,
  kLogInfo = 0x46,
  kLogChunk = 0x47,
  kLogEnd = 0x48,
  kTestResult = 0x49,
  kCalData = 0x4A,    // v2
  kMountData = 0x4B,  // v2
};

enum class FlightState : uint8_t {
  kIdle = 0,
  kArmed = 1,
  kBoost = 2,
  kCoast = 3,
  kApogee = 4,
  kDescent = 5,
  kLanded = 6,
  kError = 7,
};

// TelemFast.flags bits
inline constexpr uint8_t kFlagArmed = 1 << 0;
inline constexpr uint8_t kFlagDeployed = 1 << 1;  // parachute servo is not at its stowed angle
inline constexpr uint8_t kFlagSdOk = 1 << 2;
inline constexpr uint8_t kFlagLowBatt = 1 << 3;
inline constexpr uint8_t kFlagSensorErr = 1 << 4;
inline constexpr uint8_t kFlagTvcActive = 1 << 5;

// Ack.status codes
enum class AckStatus : uint8_t {
  kOk = 0,
  kBadMagic = 1,
  kWrongState = 2,  // command not allowed in the current flight state
  kBadParam = 3,
  kUnknownCmd = 4,
  kBusy = 5,
  kNotSupported = 6,   // e.g. log transfer requested over the radio
  kStorageFailed = 7,  // v2: calibration or mount apply, but only until switched off
};

// Fixed-point scale factors
inline constexpr float kQuatScale = 32767.0f;   // unit quat component -> i16
inline constexpr float kAccelLsbG = 0.488e-3f;  // TelemImu accel LSB -> g (±16 g)
inline constexpr float kGyroLsbDps = 0.061f;    // i16 -> deg/s (LSM6DSR ±2000 dps)
inline constexpr float kCenti = 100.0f;         // deg -> centideg i16
inline constexpr float kDeci = 10.0f;           // m -> decimeter i16

#pragma pack(push, 1)

// 0x10 — sent at the telemetry rate on both transports.
// Attitude quaternion is transmitted as x,y,z with the convention w >= 0
// (negate the quaternion before scaling if w < 0); receivers reconstruct
// w = sqrt(max(0, 1 - x^2 - y^2 - z^2)).
struct TelemFast {
  uint32_t t_ms;
  int16_t q_xyz[3];  // unit quat * 32767, w >= 0
  int16_t gyro[3];   // body rates, kGyroLsbDps per LSB
  int16_t gimbal_x;  // gimbal deflection, centidegrees
  int16_t gimbal_y;
  int16_t alt_dm;  // altitude AGL, decimeters
  uint8_t state;   // FlightState
  uint8_t flags;   // kFlag*
};  // 24 B
static_assert(sizeof(TelemFast) == 24);

// 0x11 — sent at 1 Hz (and on kCmdStatusReq).
struct TelemStatus {
  uint32_t t_ms;
  uint16_t vbatt_mV;
  uint16_t v6_mV;
  uint16_t v5_mV;
  uint16_t v3_mV;
  int16_t temp_cC;       // baro temperature, centi-degC
  int16_t vz_cms;        // baro-derived vertical speed, cm/s
  int16_t alt_max_dm;    // max altitude this flight, decimeters
  uint16_t loop_us_max;  // worst control-loop period since last status
  uint8_t log_state;     // 0 = idle, 1 = logging, 2 = error
  uint8_t flags;         // same bits as TelemFast.flags
};  // 22 B
static_assert(sizeof(TelemStatus) == 22);

// 0x12 — sent alongside TelemFast on both transports. Accel is the raw
// LSM6DSR ±16 g reading: multiply by kAccelLsbG to get g (0.488 mg/LSB).
struct TelemImu {
  uint32_t t_ms;
  int16_t accel[3];  // raw sensor LSB
};  // 10 B
static_assert(sizeof(TelemImu) == 10);

// 0x13 — sent 10 times a second over USB only.
struct TelemServo {
  uint32_t t_ms;
  uint16_t angle_cdeg[3];  // by servo number: angle as commanded, after every limit
  uint8_t held;            // bit per servo number: stands where a raw command has put it,
                           // the deploy servo also where kCmdServoTest has
};  // 11 B
static_assert(sizeof(TelemServo) == 11);

struct CmdArm {
  uint32_t magic;  // ARM_MAGIC
};
static_assert(sizeof(CmdArm) == 4);

struct CmdDeployTest {
  uint32_t magic;  // DEPLOY_MAGIC
};
static_assert(sizeof(CmdDeployTest) == 4);

struct CmdPidSet {
  uint8_t axis;  // 0 = X, 1 = Y
  float kp, ki, kd;
};
static_assert(sizeof(CmdPidSet) == 13);

struct CmdPidGet {
  uint8_t axis;
};
static_assert(sizeof(CmdPidGet) == 1);

struct CmdServoTest {
  uint8_t servo;       // 0 = deploy: servo angle. 1, 2 = deflection of the nozzle in x, y
  int16_t angle_cdeg;  // commanded angle, centidegrees
};
static_assert(sizeof(CmdServoTest) == 3);

struct CmdGimbalJog {
  int16_t x_cdeg;
  int16_t y_cdeg;
};
static_assert(sizeof(CmdGimbalJog) == 4);

struct CmdTelemRate {
  uint8_t hz;  // 1..50
};
static_assert(sizeof(CmdTelemRate) == 1);

struct CmdLogRead {
  uint16_t index;
};
static_assert(sizeof(CmdLogRead) == 2);

struct CmdTestRun {
  uint8_t test_id;
};
static_assert(sizeof(CmdTestRun) == 1);

struct CmdCalGet {
  uint8_t servo;  // 0 = deploy, 1 = J6, 2 = J7 on the present mount
};
static_assert(sizeof(CmdCalGet) == 1);

// The numbers of a calibration, here and in CalData:
//   deploy:  a = servo angle that holds the chute, b = angle that releases it, c = 0
//   J6, J7:  servo angle = a + c * b * angle of the mount, with c = +1 or -1. That is the
//            deflection x or y of an XY mount, the plane r or the tilt t of a polar one
//   low, high: servo angles that nothing ever drives the servo past
struct CmdCalSet {
  uint8_t servo;
  float a, b, c;
  uint16_t low_cdeg, high_cdeg;
};
static_assert(sizeof(CmdCalSet) == 17);

struct CmdServoRaw {
  uint8_t servo;
  uint16_t angle_cdeg;  // servo angle, past the calibration but within its limits
};
static_assert(sizeof(CmdServoRaw) == 3);

struct CmdMountSet {
  uint8_t kind;     // 0 = XY, 1 = polar
  float limit_deg;  // of the deflection: on each axis (XY), in any direction (polar)
  float turn_dps;   // how fast J6 turns a polar mount
};
static_assert(sizeof(CmdMountSet) == 9);

struct Ack {
  uint8_t cmd;     // MsgType of the command being answered
  uint8_t status;  // AckStatus
};
static_assert(sizeof(Ack) == 2);

struct PidGains {
  uint8_t axis;
  float kp, ki, kd;
};
static_assert(sizeof(PidGains) == 13);

struct LogInfo {
  uint16_t index;
  uint32_t size_bytes;
  char name[16];  // NUL-padded
};
static_assert(sizeof(LogInfo) == 22);

inline constexpr size_t kLogChunkData = 21;
struct LogChunk {
  uint16_t index;
  uint16_t seq;
  uint8_t data[kLogChunkData];  // final chunk may be short; frame len tells
};
static_assert(sizeof(LogChunk) == 25);

struct LogEnd {
  uint16_t index;
  uint32_t crc32;  // CRC-32 (zlib) of the whole file
};
static_assert(sizeof(LogEnd) == 6);

struct TestResult {
  uint8_t test_id;
  uint8_t verdict;  // 0 = pass, 1 = fail, 2 = skip, 3 = running
  char detail[23];  // NUL-padded
};
static_assert(sizeof(TestResult) == 25);

// CalData.flags and MountData.flags bits
inline constexpr uint8_t kStored = 1 << 0;  // kept in the EEPROM

struct CalData {
  uint8_t servo;
  uint8_t flags;  // kStored
  float a, b, c;  // see CmdCalSet
  uint16_t low_cdeg, high_cdeg;
};
static_assert(sizeof(CalData) == 18);

struct MountData {
  uint8_t kind;   // see CmdMountSet
  uint8_t flags;  // kStored
  float limit_deg, turn_dps;
};
static_assert(sizeof(MountData) == 10);

#pragma pack(pop)

}  // namespace proto
