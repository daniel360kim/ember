// Frame encoder + incremental stream parser for the Ember wire protocol.
// See include/protocol.h for the frame layout. Pure — no Arduino.h.

#pragma once

#include <cstddef>
#include <cstdint>

#include "protocol.h"

namespace proto {

// Writes a complete frame into `out` (must hold len + FRAME_OVERHEAD bytes).
// Returns the frame size, or 0 if len > MAX_PAYLOAD.
size_t EncodeFrame(MsgType type, const void* payload, uint8_t len, uint8_t* out);

template <typename T>
size_t EncodeFrame(MsgType type, const T& payload, uint8_t* out) {
  static_assert(sizeof(T) <= MAX_PAYLOAD);
  return EncodeFrame(type, &payload, sizeof(T), out);
}

// Byte-at-a-time parser. Feed() returns true when a complete, CRC-valid,
// version-matched frame is available; the accessors stay valid until the next
// Feed() call. On a bad CRC or version the parser drops the frame, bumps the
// matching counter, and rescans from the byte after the failed sync pair.
class FrameParser {
public:
  bool Feed(uint8_t byte);

  MsgType type() const {
    return static_cast<MsgType>(type_);
  }
  uint8_t len() const {
    return len_;
  }
  const uint8_t* payload() const {
    return payload_;
  }

  // Copies the payload into a struct; false if the length doesn't match.
  template <typename T>
  bool Get(T* out) const {
    if (len_ != sizeof(T))
      return false;
    const uint8_t* src = payload_;
    uint8_t* dst = reinterpret_cast<uint8_t*>(out);
    for (size_t i = 0; i < sizeof(T); ++i)
      dst[i] = src[i];
    return true;
  }

  uint32_t crc_errors() const {
    return crc_errors_;
  }
  uint32_t version_errors() const {
    return version_errors_;
  }
  uint32_t length_errors() const {
    return length_errors_;
  }

private:
  enum class St : uint8_t { kSync0, kSync1, kLen, kType, kVer, kPayload, kCrcLo, kCrcHi };

  St st_ = St::kSync0;
  uint8_t len_ = 0;
  uint8_t type_ = 0;
  uint8_t ver_ = 0;
  uint8_t payload_[MAX_PAYLOAD] = {};
  uint8_t got_ = 0;
  uint16_t crc_lo_ = 0;
  uint32_t crc_errors_ = 0;
  uint32_t version_errors_ = 0;
  uint32_t length_errors_ = 0;
};

}  // namespace proto
