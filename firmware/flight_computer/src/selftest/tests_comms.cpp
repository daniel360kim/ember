#include <RF24.h>
#include <Wire.h>

#include "pins.h"
#include "tests.h"

namespace selftest {

TestResult TestNrf24() {
  if (!PromptAttached("NRF24L01 module on J1")) {
    return Skip("not attached");
  }
  RF24 radio(pins::NRF_CE, pins::NRF_CSN);
  if (!radio.begin()) {
    return Fail("radio.begin() failed — check J1 wiring/3.3V");
  }
  if (!radio.isChipConnected()) {
    return Fail("begin() ok but isChipConnected() false — SPI readback broken");
  }
  // Write a config value and read it back to prove MOSI and MISO both work.
  radio.setChannel(76);
  const uint8_t ch = radio.getChannel();
  if (ch != 76) {
    return Fail("channel readback %u (wrote 76)", ch);
  }
  radio.powerDown();
  return Pass("chip connected, channel readback ok");
}

TestResult TestI2CScan() {
  // Bus idle check before claiming the pins for I2C. The board has no on-board
  // pull-ups on the aux bus, so an empty J9 floats — distinguish "floating"
  // (rises with internal pull-up) from a genuine short to GND.
  pinMode(16, INPUT);
  pinMode(17, INPUT);
  const bool scl_ext = digitalRead(16);
  const bool sda_ext = digitalRead(17);
  if (!scl_ext || !sda_ext) {
    pinMode(16, INPUT_PULLUP);
    pinMode(17, INPUT_PULLUP);
    delayMicroseconds(50);
    const bool scl_pu = digitalRead(16);
    const bool sda_pu = digitalRead(17);
    pinMode(16, INPUT);
    pinMode(17, INPUT);
    if (!scl_pu || !sda_pu) {
      return Fail("aux I2C line shorted to GND (SCL %d, SDA %d with pull-up)", scl_pu, sda_pu);
    }
    return Pass("bus floating, no external pull-ups (expected with empty J9)");
  }
  Wire1.begin();
  Wire1.setClock(100000);
  char found[64] = "";
  size_t n = 0;
  for (uint8_t addr = 8; addr < 120; ++addr) {
    Wire1.beginTransmission(addr);
    if (Wire1.endTransmission() == 0) {
      char buf[8];
      snprintf(buf, sizeof(buf), " 0x%02X", addr);
      strlcat(found, buf, sizeof(found));
      ++n;
    }
  }
  Wire1.end();
  if (n == 0) {
    return Pass("bus idle-high, no devices (none expected)");
  }
  return Pass("bus ok, %u device(s):%s", static_cast<unsigned>(n), found);
}

}  // namespace selftest
