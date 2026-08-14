#include "frame.h"

#include "crc16.h"

namespace proto {

size_t EncodeFrame(MsgType type, const void* payload, uint8_t len, uint8_t* out) {
  if (len > MAX_PAYLOAD)
    return 0;
  out[0] = SYNC0;
  out[1] = SYNC1;
  out[2] = len;
  out[3] = static_cast<uint8_t>(type);
  out[4] = PROTOCOL_VERSION;
  const uint8_t* p = static_cast<const uint8_t*>(payload);
  for (size_t i = 0; i < len; ++i)
    out[5 + i] = p[i];
  const uint16_t crc = Crc16(&out[2], 3u + len);
  out[5 + len] = static_cast<uint8_t>(crc & 0xFF);
  out[6 + len] = static_cast<uint8_t>(crc >> 8);
  return static_cast<size_t>(len) + FRAME_OVERHEAD;
}

bool FrameParser::Feed(uint8_t byte) {
  switch (st_) {
    case St::kSync0:
      if (byte == SYNC0)
        st_ = St::kSync1;
      return false;
    case St::kSync1:
      // A stray 0xEB followed by another 0xEB should stay armed on the second.
      st_ = (byte == SYNC1) ? St::kLen : (byte == SYNC0 ? St::kSync1 : St::kSync0);
      return false;
    case St::kLen:
      if (byte > MAX_PAYLOAD) {
        ++length_errors_;
        st_ = St::kSync0;
        return false;
      }
      len_ = byte;
      got_ = 0;
      st_ = St::kType;
      return false;
    case St::kType:
      type_ = byte;
      st_ = St::kVer;
      return false;
    case St::kVer:
      ver_ = byte;
      st_ = (len_ > 0) ? St::kPayload : St::kCrcLo;
      return false;
    case St::kPayload:
      payload_[got_++] = byte;
      if (got_ == len_)
        st_ = St::kCrcLo;
      return false;
    case St::kCrcLo:
      crc_lo_ = byte;
      st_ = St::kCrcHi;
      return false;
    case St::kCrcHi: {
      st_ = St::kSync0;
      const uint16_t rx_crc = static_cast<uint16_t>(crc_lo_ | (byte << 8));
      uint16_t crc = Crc16(&len_, 1);
      crc = Crc16(&type_, 1, crc);
      crc = Crc16(&ver_, 1, crc);
      crc = Crc16(payload_, len_, crc);
      if (crc != rx_crc) {
        ++crc_errors_;
        return false;
      }
      if (ver_ != PROTOCOL_VERSION) {
        ++version_errors_;
        return false;
      }
      return true;
    }
  }
  return false;
}

}  // namespace proto
