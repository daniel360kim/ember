#include "calibration_store.h"

#include <avr/eeprom.h>

#include <cstring>

namespace actuators {

namespace {

// EEPROM addresses: the calibrations one after the other, from the start, and
// the mount behind them.
constexpr size_t CalAddress(uint8_t slot) {
  return slot * kCalRecordSize;
}
constexpr size_t kMountAddress = CalAddress(kCalSlots);

template <size_t kSize>
void Read(size_t address, uint8_t (&record)[kSize]) {
  eeprom_read_block(record, reinterpret_cast<const uint8_t*>(address), kSize);
}

template <size_t kSize>
bool Write(size_t address, const uint8_t (&record)[kSize]) {
  // Skips the bytes that are there already, which spares the flash.
  eeprom_write_block(record, reinterpret_cast<uint8_t*>(address), kSize);
  uint8_t stored[kSize];
  Read(address, stored);
  return std::memcmp(record, stored, kSize) == 0;
}

}  // namespace

bool LoadCal(uint8_t slot, ServoCal* cal) {
  uint8_t record[kCalRecordSize];
  Read(CalAddress(slot), record);
  return DecodeCal(slot, record, cal);
}

bool LoadMount(Mount* mount) {
  uint8_t record[kMountRecordSize];
  Read(kMountAddress, record);
  return DecodeMount(record, mount);
}

bool StoreCal(uint8_t slot, const ServoCal& cal) {
  uint8_t record[kCalRecordSize];
  EncodeCal(slot, cal, record);
  return Write(CalAddress(slot), record);
}

bool StoreMount(const Mount& mount) {
  uint8_t record[kMountRecordSize];
  EncodeMount(mount, record);
  return Write(kMountAddress, record);
}

}  // namespace actuators
