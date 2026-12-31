#include "calibration.h"

#include <cmath>
#include <cstring>

#include "../comms/crc16.h"

namespace actuators {

namespace {

#pragma pack(push, 1)
struct CalRecord {
  uint16_t magic;
  uint8_t layout;
  uint8_t slot;  // a record in the place of another must not count
  float a, b, c;
  uint16_t low_cdeg, high_cdeg;
  uint16_t crc;
};
struct MountRecord {
  uint16_t magic;
  uint8_t layout;
  uint8_t kind;
  float limit_deg, turn_dps;
  uint16_t crc;
};
#pragma pack(pop)
static_assert(sizeof(CalRecord) == kCalRecordSize);
static_assert(sizeof(MountRecord) == kMountRecordSize);

// Writes `r` with the right CRC, which is the last thing in every record.
template <typename Record>
void Seal(Record r, uint8_t* record) {
  std::memcpy(record, &r, sizeof(r));
  r.crc = proto::Crc16(record, offsetof(Record, crc));
  std::memcpy(record, &r, sizeof(r));
}

template <typename Record>
bool Open(const uint8_t* record, uint16_t magic, uint8_t layout, Record* r) {
  std::memcpy(r, record, sizeof(*r));
  return r->magic == magic && r->layout == layout &&
         r->crc == proto::Crc16(record, offsetof(Record, crc));
}

// False for NaN, too.
bool Within(float v, float lo, float hi) {
  return v >= lo && v <= hi;
}

}  // namespace

bool ValidMount(const Mount& mount) {
  return mount.kind < kMountKinds && Within(mount.limit_deg, kMinLimitDeg, kMaxLimitDeg) &&
         Within(mount.turn_dps, kMinTurnDps, kMaxTurnDps);
}

bool ValidCal(uint8_t servo, const ServoCal& cal) {
  if (!std::isfinite(cal.a) || !std::isfinite(cal.b) || !std::isfinite(cal.c))
    return false;
  if (cal.high_cdeg > kServoMaxCdeg || cal.high_cdeg < cal.low_cdeg + kMinSpanCdeg)
    return false;
  const float low = cal.low_deg(), high = cal.high_deg();
  switch (servo) {
    case kServoDeploy:
      return Within(cal.a, low, high) && Within(cal.b, low, high) &&
             std::fabs(cal.a - cal.b) >= kMinDeployTravelDeg;
    case kServoJ6:
    case kServoJ7:
      return Within(cal.a, low, high) && Within(cal.b, kMinDegPerDeg, kMaxDegPerDeg) &&
             std::fabs(cal.c) == 1.0f;
    default:
      return false;
  }
}

void EncodeCal(uint8_t slot, const ServoCal& cal, uint8_t record[kCalRecordSize]) {
  Seal(CalRecord{kCalMagic, kCalLayout, slot, cal.a, cal.b, cal.c, cal.low_cdeg, cal.high_cdeg, 0},
       record);
}

bool DecodeCal(uint8_t slot, const uint8_t record[kCalRecordSize], ServoCal* cal) {
  CalRecord r;
  if (!Open(record, kCalMagic, kCalLayout, &r) || r.slot != slot || slot >= kCalSlots)
    return false;
  const ServoCal read{r.a, r.b, r.c, r.low_cdeg, r.high_cdeg};
  // J6 and J7 have to meet the same conditions with every mount.
  const uint8_t servo = slot == 0 ? kServoDeploy : (slot % 2 == 1 ? kServoJ6 : kServoJ7);
  if (!ValidCal(servo, read))
    return false;
  *cal = read;
  return true;
}

void EncodeMount(const Mount& mount, uint8_t record[kMountRecordSize]) {
  Seal(MountRecord{kMountMagic, kMountLayout, mount.kind, mount.limit_deg, mount.turn_dps, 0},
       record);
}

bool DecodeMount(const uint8_t record[kMountRecordSize], Mount* mount) {
  MountRecord r;
  if (!Open(record, kMountMagic, kMountLayout, &r))
    return false;
  const Mount read{r.kind, r.limit_deg, r.turn_dps};
  if (!ValidMount(read))
    return false;
  *mount = read;
  return true;
}

}  // namespace actuators
