// NRF24L01 transport. The flight computer stays in TX mode on one pipe;
// ground-station commands ride back on ACK payloads (dynamic payloads +
// ack payloads enabled), so there is no RX/TX mode churn.
//
// Retries are kept short (setRetries(3, 1) ≈ 1 ms worst case) so a dead link
// can't stall the control loop; lost telemetry frames are acceptable, and
// commands are end-to-end confirmed by Ack frames at the protocol layer.
// All calls from the main loop only (shared SPI0 with the sensors).

#pragma once

#include <Arduino.h>
#include <RF24.h>

#include "pins.h"
#include "transport.h"

namespace comms {

class Rf24Transport : public Transport {
public:
  Rf24Transport() : radio_(pins::NRF_CE, pins::NRF_CSN) {}

  bool Begin() {
    if (!radio_.begin())
      return false;
    radio_.setChannel(kChannel);
    radio_.setDataRate(RF24_1MBPS);
    radio_.setPALevel(RF24_PA_HIGH);
    radio_.setRetries(3, 1);  // 1 retry, (3+1)*250 us delay
    radio_.enableDynamicPayloads();
    radio_.enableAckPayload();
    radio_.openWritingPipe(kAddress);
    radio_.stopListening();
    ok_ = true;
    return true;
  }

  void SendFrame(const uint8_t* frame, size_t len) override {
    if (!ok_ || len > 32)
      return;
    radio_.write(frame, static_cast<uint8_t>(len));
    // A successful write may carry an uplink command in its ACK payload.
    while (radio_.available()) {
      uint8_t buf[32];
      const uint8_t n = radio_.getDynamicPayloadSize();
      radio_.read(buf, n);
      for (uint8_t i = 0; i < n && i < sizeof(buf); ++i) {
        if (parser_.Feed(buf[i]))
          pending_ = true;
      }
    }
  }

  // Frames only arrive via ACK payloads during SendFrame; Poll just reports.
  bool Poll() override {
    const bool had = pending_;
    pending_ = false;
    return had;
  }

  const proto::FrameParser& parser() const override {
    return parser_;
  }
  bool IsUsb() const override {
    return false;
  }
  bool ok() const {
    return ok_;
  }

private:
  static constexpr uint8_t kChannel = 76;
  static constexpr uint64_t kAddress = 0xE1E1E1E1E1ULL;

  RF24 radio_;
  proto::FrameParser parser_;
  bool ok_ = false;
  bool pending_ = false;
};

}  // namespace comms
