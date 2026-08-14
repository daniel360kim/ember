// Register-level LSM6DSR IMU driver (SPI). Configuration: accel ±16 g, gyro
// ±2000 dps, both at 1.66 kHz ODR, BDU on, I2C interface disabled, gyro DRDY
// routed to INT1 (pins::INT_IMU_1) to pace the control loop.

#pragma once

#include <Arduino.h>

#include "spi_bus.h"

namespace drivers {

struct ImuSample {
  float accel_mps2[3];
  float gyro_rps[3];
  int16_t raw_accel[3];
  int16_t raw_gyro[3];
};

class Lsm6dsr {
public:
  explicit Lsm6dsr(uint8_t cs) : dev_(cs, kSpiHz, /*read_dummy_byte=*/false) {}

  // Verifies WHO_AM_I, resets, configures. False on ID mismatch.
  bool Begin();

  // Burst-reads gyro+accel (12 bytes from OUTX_L_G). ~20 us at 8 MHz.
  void ReadSample(ImuSample* out);

  // STATUS_REG GDA bit — fallback when not using the INT1 pin.
  bool DataReady();

private:
  static constexpr uint32_t kSpiHz = 8000000;

  static constexpr uint8_t kRegWhoAmI = 0x0F;
  static constexpr uint8_t kRegCtrl1Xl = 0x10;
  static constexpr uint8_t kRegCtrl2G = 0x11;
  static constexpr uint8_t kRegCtrl3C = 0x12;
  static constexpr uint8_t kRegCtrl4C = 0x13;
  static constexpr uint8_t kRegInt1Ctrl = 0x0D;
  static constexpr uint8_t kRegStatus = 0x1E;
  static constexpr uint8_t kRegOutXLG = 0x22;  // gyro XYZ then accel XYZ, LE

  static constexpr uint8_t kWhoAmI = 0x6B;

  // Sensitivities per datasheet: ±16 g -> 0.488 mg/LSB; ±2000 dps -> 70 mdps/LSB.
  static constexpr float kAccelMps2PerLsb = 0.488e-3f * 9.80665f;
  static constexpr float kGyroRpsPerLsb = 70.0e-3f * 3.14159265f / 180.0f;

  SpiDevice dev_;
};

}  // namespace drivers
