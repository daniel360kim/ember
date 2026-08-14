// USB serial transport (Teensy native USB CDC — fast, frames sent unmodified
// back to back).

#pragma once

#include <Arduino.h>

#include "transport.h"

namespace comms {

class UsbTransport : public Transport {
public:
  void Begin(uint32_t baud = 115200) {
    Serial.begin(baud);
  }

  void SendFrame(const uint8_t* frame, size_t len) override {
    Serial.write(frame, len);
  }

  bool Poll() override {
    while (Serial.available() > 0) {
      if (parser_.Feed(static_cast<uint8_t>(Serial.read())))
        return true;
    }
    return false;
  }

  const proto::FrameParser& parser() const override {
    return parser_;
  }
  bool IsUsb() const override {
    return true;
  }

private:
  proto::FrameParser parser_;
};

}  // namespace comms
