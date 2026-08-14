// Binary flight logger on the onboard microSD (SDIO via SdFat FIFO_SDIO).
//
// Latency discipline: WriteRecord() only copies into a ring buffer (~us).
// Poll() — called from the main loop — drains the ring to the card in
// 512-byte multiples. The file is pre-allocated contiguous so writes don't
// touch the FAT; sync() happens only on StopLogging (LANDED/disarm), never in
// flight.

#pragma once

#include <Arduino.h>
#include <SdFat.h>

namespace logging {

#pragma pack(push, 1)
// One record per control tick while logging. Fixed size, magic + sequence
// number for corruption recovery when parsing post-flight.
struct LogRecord {
  uint16_t magic;  // kRecordMagic
  uint16_t seq;    // wrapping counter
  uint32_t t_us;
  int16_t raw_accel[3];  // sensor LSB
  int16_t raw_gyro[3];   // sensor LSB
  int16_t q_xyz[3];      // unit quat * 32767, w >= 0
  float press_pa;
  int16_t temp_cC;
  int32_t alt_cm;
  int16_t gimbal_cmd_x_cdeg;  // controller command (pre-slew)
  int16_t gimbal_cmd_y_cdeg;
  int16_t vz_cms;
  uint8_t state;
  uint8_t flags;
};  // 44 B
#pragma pack(pop)
static_assert(sizeof(LogRecord) == 44);

inline constexpr uint16_t kRecordMagic = 0x4C45;  // "EL"

class SdLogger {
public:
  // Mounts the card. False if no card / mount failure (flight continues
  // without logging; kFlagSdOk stays clear).
  bool Begin();

  // Creates flightNNN.bin (next free index) pre-allocated to `preallocate`
  // bytes and starts accepting records.
  bool StartLogging(uint32_t preallocate = 64u * 1024u * 1024u);

  // Truncates to the bytes actually written and syncs. Safe to call twice.
  void StopLogging();

  // Copy a record into the ring buffer. Drops (and counts) if full.
  void WriteRecord(const LogRecord& r);

  // Drain up to one 512-multiple chunk to the card. Returns the write's
  // duration in microseconds (0 if nothing written) so the caller can track
  // worst-case stalls.
  uint32_t Poll();

  bool card_ok() const {
    return card_ok_;
  }
  bool logging() const {
    return logging_;
  }
  uint32_t dropped() const {
    return dropped_;
  }
  uint32_t bytes_written() const {
    return bytes_written_;
  }

  // Post-flight access for the log-download commands.
  SdFs& fs() {
    return sd_;
  }

private:
  static constexpr size_t kRingSize = 16384;  // power of two
  static constexpr size_t kWriteChunk = 4096;

  size_t RingUsed() const {
    return (head_ - tail_) & (kRingSize - 1);
  }

  SdFs sd_;
  FsFile file_;
  uint8_t ring_[kRingSize];
  volatile size_t head_ = 0;
  volatile size_t tail_ = 0;
  bool card_ok_ = false;
  bool logging_ = false;
  uint32_t dropped_ = 0;
  uint32_t bytes_written_ = 0;
};

}  // namespace logging
