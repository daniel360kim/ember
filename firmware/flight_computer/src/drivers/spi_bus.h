// Shared-SPI0 register access for the flight sensors (BMP388, LSM6DSR; the
// RF24 library manages its own transactions on the same bus). Every access is
// wrapped in beginTransaction/endTransaction — required because three devices
// share the bus. All calls must come from the main loop, never from an ISR.

#pragma once

#include <Arduino.h>
#include <SPI.h>

namespace drivers {

class SpiDevice {
public:
  // BMP388 reads clock out one dummy byte after the register address;
  // LSM6DSR does not.
  SpiDevice(uint8_t cs, uint32_t hz, bool read_dummy_byte)
      : cs_(cs), settings_(hz, MSBFIRST, SPI_MODE0), dummy_(read_dummy_byte) {}

  void Begin() {
    pinMode(cs_, OUTPUT);
    digitalWriteFast(cs_, HIGH);
  }

  uint8_t ReadReg(uint8_t reg) {
    uint8_t v;
    ReadRegs(reg, &v, 1);
    return v;
  }

  void ReadRegs(uint8_t reg, uint8_t* buf, size_t n) {
    SPI.beginTransaction(settings_);
    digitalWriteFast(cs_, LOW);
    SPI.transfer(reg | 0x80);
    if (dummy_)
      SPI.transfer(0x00);
    for (size_t i = 0; i < n; ++i)
      buf[i] = SPI.transfer(0x00);
    digitalWriteFast(cs_, HIGH);
    SPI.endTransaction();
  }

  void WriteReg(uint8_t reg, uint8_t value) {
    SPI.beginTransaction(settings_);
    digitalWriteFast(cs_, LOW);
    SPI.transfer(reg & 0x7F);
    SPI.transfer(value);
    digitalWriteFast(cs_, HIGH);
    SPI.endTransaction();
  }

private:
  uint8_t cs_;
  SPISettings settings_;
  bool dummy_;
};

}  // namespace drivers
