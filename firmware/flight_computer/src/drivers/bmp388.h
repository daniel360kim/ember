// Register-level BMP388 driver (SPI). Configuration: normal mode, pressure
// oversampling x8, temperature x1, ODR 50 Hz, IIR coefficient 3, DRDY on the
// INT pin (active high). Compensation math lives in bmp388_compensate.* so it
// can be unit-tested on the native env.

#pragma once

#include <Arduino.h>

#include "bmp388_compensate.h"
#include "spi_bus.h"

namespace drivers {

struct BaroSample {
  float pressure_pa;
  float temperature_c;
};

class Bmp388 {
public:
  explicit Bmp388(uint8_t cs) : dev_(cs, kSpiHz, /*read_dummy_byte=*/true) {}

  // Resets, verifies CHIP_ID, loads trim, configures. False on any mismatch.
  bool Begin();

  // STATUS register drdy_press bit — true when a new conversion is ready.
  // The dedicated INT pin is the preferred data-ready signal; this is the
  // fallback check.
  bool DataReady();

  // Burst-reads pressure+temperature and compensates. ~30 us at 8 MHz.
  bool ReadSample(BaroSample* out);

private:
  static constexpr uint32_t kSpiHz = 8000000;

  static constexpr uint8_t kRegChipId = 0x00;
  static constexpr uint8_t kRegStatus = 0x03;
  static constexpr uint8_t kRegData = 0x04;  // press[3] then temp[3], LE
  static constexpr uint8_t kRegIntCtrl = 0x19;
  static constexpr uint8_t kRegPwrCtrl = 0x1B;
  static constexpr uint8_t kRegOsr = 0x1C;
  static constexpr uint8_t kRegOdr = 0x1D;
  static constexpr uint8_t kRegConfig = 0x1F;
  static constexpr uint8_t kRegTrim = 0x31;
  static constexpr uint8_t kRegCmd = 0x7E;

  static constexpr uint8_t kChipId = 0x50;
  static constexpr uint8_t kCmdSoftReset = 0xB6;

  SpiDevice dev_;
  bmp388::Calib calib_{};
};

}  // namespace drivers
