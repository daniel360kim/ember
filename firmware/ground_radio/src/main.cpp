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

#include <cstring>
#include <initializer_list>

#include "pins.h"
#include "radio_link.h"
#include "uplink.h"

namespace {

constexpr uint8_t kPipe = 1;
constexpr uint32_t kHeardMs = 1000;
constexpr uint32_t kCheckMs = 50;
// Without a packet for this long the radio is set up anew. The slowest rate that
// the rocket can be told is one a second.
constexpr uint32_t kSilentMs = 2000;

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
uint32_t g_begun_at = 0;

uint8_t Register(uint8_t reg, uint8_t* more = nullptr, uint8_t n = 0) {
  SPI.beginTransaction(SPISettings(kSpiHz, MSBFIRST, SPI_MODE0));
  digitalWrite(pins::NRF_CSN, LOW);
  const uint8_t status = SPI.transfer(reg);
  const uint8_t value = SPI.transfer(0xFF);
  for (uint8_t i = 0; i < n; ++i)
    more[i] = SPI.transfer(0xFF);
  digitalWrite(pins::NRF_CSN, HIGH);
  SPI.endTransaction();
  return reg == 0x07 ? status : value;
}

// The settings of the module. A dip of its supply can undo some of them and leave
// others: seen on the bench with the channel right and the address half way back
// to its default, so that it heard nothing. They are compared all the time.
struct Settings {
  uint8_t value[13];

  void Read() {
    uint8_t i = 0;
    for (uint8_t reg : {0x00, 0x01, 0x02, 0x03, 0x05, 0x06, 0x1C, 0x1D})
      value[i++] = Register(reg);
    value[i] = Register(0x0B, value + i + 1, 4);  // address of pipe 1
  }
  bool operator==(const Settings& other) const {
    return memcmp(value, other.value, sizeof(value)) == 0;
  }
};

Settings g_settings;  // as they are right after the radio has been set up

// The other end of what Rf24Transport::Begin() of the flight computer sets.
bool BeginRadio() {
  g_begun_at = millis();
  if (!g_radio.begin())
    return false;
  g_radio.setChannel(radio_link::kChannel);
  g_radio.setDataRate(RF24_1MBPS);
  g_radio.setPALevel(RF24_PA_HIGH);
  g_radio.enableDynamicPayloads();
  g_radio.enableAckPayload();
  g_radio.openReadingPipe(kPipe, radio_link::kAddress);
  g_radio.startListening();
  g_settings.Read();
  for (int i = 0; i < 5; ++i) {
    if (g_settings.value[8 + i] != static_cast<uint8_t>(radio_link::kAddress >> (8 * i)))
      return false;  // it did not last even that long
  }
  return g_radio.getChannel() == radio_link::kChannel;
}

bool RadioIsSetUp() {
  Settings now;
  now.Read();
  return now == g_settings;
}

#ifdef RADIO_REPORT
// For finding out why the link stops (pio run -e report): the registers of the
// module as they are then, in a frame of type 0x7E that the ground station notes
// down without understanding it. kind 0: before it is set up anew;
// kind 1: the first packet after that.
bool g_reported = false;

void Report(uint8_t kind, uint32_t silent_ms) {
  uint8_t f[32] = {proto::SYNC0, proto::SYNC1, 23, 0x7E, proto::PROTOCOL_VERSION, kind};
  uint8_t i = 6;
  for (uint8_t reg : {0x00, 0x01, 0x02, 0x03, 0x05, 0x06, 0x07, 0x09, 0x17, 0x1C, 0x1D})
    f[i++] = Register(reg);
  f[i] = Register(0x0B, f + i + 1, 4);  // address of pipe 1
  i += 5;
  f[i++] = digitalRead(pins::NRF_CE);
  f[i++] = Register(0x60);  // width of the next payload
  for (uint32_t v : {silent_ms})
    for (int k = 0; k < 4; ++k)
      f[i++] = static_cast<uint8_t>(v >> (8 * k));
  const uint16_t crc = proto::Crc16(f + 2, i - 2u);
  f[i++] = crc & 0xFF;
  f[i++] = crc >> 8;
  Serial.write(f, i);
}
#endif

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
    const bool silent = now - g_heard_at >= kSilentMs && now - g_begun_at >= kSilentMs;
    const bool absent = !g_radio_ok && now - g_begun_at < 500;  // try again twice a second
    if (!absent && (!g_radio_ok || silent || !RadioIsSetUp())) {
#ifdef RADIO_REPORT
      if (g_radio_ok && !g_reported && g_heard_at != 0 && host) {
        Report(0, now - g_heard_at);
        g_reported = true;
      }
#endif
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
#ifdef RADIO_REPORT
    if (g_reported && host)
      Report(1, now - g_heard_at);
    g_reported = false;
#endif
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
