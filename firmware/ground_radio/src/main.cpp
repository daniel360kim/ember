// Ground radio for Ember: passes frames between USB serial and the NRF24 link
// of the flight computer, unchanged. It adds nothing of its own to the stream,
// so the ground station sees a flight computer that is a little slower.
//
// LED: red    no answer from the radio module: check its wiring
//      blue   listening, nothing heard from the rocket for a second
//      green  packets from the rocket arrive

#include <Arduino.h>
#include <RF24.h>
#include <SPI.h>

#include <initializer_list>

#include "pins.h"
#include "radio_link.h"
#include "uplink.h"

namespace {

constexpr uint8_t kPipe = 1;
constexpr uint32_t kHeardMs = 1000;
constexpr uint32_t kCheckMs = 1000;

// The default of 10 MHz is too fast for jumper wires on a bus with three other
// chips: the module answered, but settings arrived with wrong bits (channel 78
// instead of 76) and nothing was heard. A packet takes 0.3 ms at 1 MHz.
constexpr uint32_t kSpiHz = 1000000;

RF24 g_radio(pins::NRF_CE, pins::NRF_CSN, kSpiHz);

class Rf24AckPayloads : public ground::AckPayloads {
public:
  void Load(const uint8_t* frame, uint8_t size) override {
    g_radio.writeAckPayload(kPipe, frame, size);
  }
  bool Empty() override {
    return g_radio.isFifo(true, true);
  }
  void Clear() override {
    g_radio.flush_tx();
  }
} g_ack_payloads;

ground::FrameCutter g_from_usb;
ground::Uplink g_uplink(g_ack_payloads);
bool g_radio_ok = false;
bool g_heard = false;
uint32_t g_heard_at = 0;

// The other end of what Rf24Transport::Begin() of the flight computer sets.
bool BeginRadio() {
  if (!g_radio.begin())
    return false;
  g_radio.setChannel(radio_link::kChannel);
  g_radio.setDataRate(RF24_1MBPS);
  g_radio.setPALevel(RF24_PA_HIGH);
  g_radio.enableDynamicPayloads();
  g_radio.enableAckPayload();
  g_radio.openReadingPipe(kPipe, radio_link::kAddress);
  g_radio.startListening();
  return true;
}

// A module that was plugged in late, or lost its power for a moment, has none
// of the settings.
bool RadioIsSetUp() {
  return g_radio.isChipConnected() && g_radio.getChannel() == radio_link::kChannel;
}

void ShowState(uint32_t now) {
  if (g_heard && now - g_heard_at >= kHeardMs)
    g_heard = false;
  digitalWrite(pins::LED_R, !g_radio_ok);
  digitalWrite(pins::LED_G, g_radio_ok && g_heard);
  digitalWrite(pins::LED_B, g_radio_ok && !g_heard);
}

}  // namespace

void setup() {
  // The igniter output off, before anything else.
  digitalWrite(pins::IGNITER_EN, LOW);
  pinMode(pins::IGNITER_EN, OUTPUT);

  for (uint8_t cs : {pins::CS_ADC, pins::CS_SD, pins::CS_ETH, pins::NRF_CSN}) {
    pinMode(cs, OUTPUT);
    digitalWrite(cs, HIGH);
  }
  for (uint8_t led : {pins::LED_R, pins::LED_G, pins::LED_B})
    pinMode(led, OUTPUT);

  Serial.begin(115200);
  g_radio_ok = BeginRadio();
}

void loop() {
  static uint32_t s_checked_at = 0;
  const uint32_t now = millis();
  const bool host = Serial.dtr();  // a program has the port open

  if (now - s_checked_at >= kCheckMs) {
    s_checked_at = now;
    if (!g_radio_ok || !RadioIsSetUp()) {
      g_uplink.Clear();
      g_radio_ok = BeginRadio();
    }
  }

  // Rocket to computer
  for (int i = 0; g_radio_ok && i < 3 && g_radio.available(); ++i) {
    uint8_t packet[32];
    const uint8_t n = g_radio.getDynamicPayloadSize();
    if (n == 0 || n > sizeof(packet))
      break;
    g_radio.read(packet, n);
    g_heard = true;
    g_heard_at = now;
    if (host)
      Serial.write(packet, n);
  }

  // Computer to rocket
  if (host) {
    while (Serial.available() > 0) {
      if (g_from_usb.Feed(static_cast<uint8_t>(Serial.read())) && g_radio_ok)
        g_uplink.Push(g_from_usb.frame(), now);
    }
  } else {
    g_from_usb.Reset();
    g_uplink.Clear();  // whoever sent it is gone
  }
  if (g_radio_ok)
    g_uplink.Poll(now);

  ShowState(now);
}
