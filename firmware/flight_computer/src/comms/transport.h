// Transport abstraction: one wire format, two physical links (USB serial and
// NRF24). Each transport owns a FrameParser; the app polls each transport and
// hands complete frames to the command dispatcher, replying on the transport
// the command arrived on. Pure interface — no Arduino.h.

#pragma once

#include <cstddef>
#include <cstdint>

#include "frame.h"

namespace comms {

class Transport {
public:
  virtual ~Transport() = default;

  // Sends one complete encoded frame (best effort; radio may drop).
  virtual void SendFrame(const uint8_t* frame, size_t len) = 0;

  // Pumps received bytes into the parser. Returns true when parser() holds a
  // complete valid frame (valid until the next Poll call).
  virtual bool Poll() = 0;

  virtual const proto::FrameParser& parser() const = 0;

  // Log transfer is USB-only (radio bandwidth).
  virtual bool IsUsb() const = 0;

  // Convenience: encode + send a typed payload.
  template <typename T>
  void Send(proto::MsgType type, const T& payload) {
    uint8_t buf[proto::MAX_FRAME];
    const size_t n = proto::EncodeFrame(type, payload, buf);
    if (n)
      SendFrame(buf, n);
  }

  void SendEmpty(proto::MsgType type) {
    uint8_t buf[proto::MAX_FRAME];
    const size_t n = proto::EncodeFrame(type, nullptr, 0, buf);
    SendFrame(buf, n);
  }
};

}  // namespace comms
