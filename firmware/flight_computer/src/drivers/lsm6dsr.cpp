#include "lsm6dsr.h"

namespace drivers {

bool Lsm6dsr::Begin() {
  dev_.Begin();

  if (dev_.ReadReg(kRegWhoAmI) != kWhoAmI)
    return false;

  dev_.WriteReg(kRegCtrl3C, 0x01);  // SW_RESET
  delay(2);
  // BDU + IF_INC (block update, register auto-increment for burst reads).
  dev_.WriteReg(kRegCtrl3C, 0x44);
  dev_.WriteReg(kRegCtrl4C, 0x04);    // I2C_disable — SPI-only, avoids bus glitches
  dev_.WriteReg(kRegCtrl1Xl, 0xA4);   // ODR 6.66 kHz, FS ±16 g
  dev_.WriteReg(kRegCtrl2G, 0xAC);    // ODR 6.66 kHz, FS ±2000 dps
  dev_.WriteReg(kRegInt1Ctrl, 0x02);  // gyro DRDY -> INT1
  return true;
}

bool Lsm6dsr::DataReady() {
  return dev_.ReadReg(kRegStatus) & 0x02;  // GDA
}

void Lsm6dsr::ReadSample(ImuSample* out) {
  uint8_t d[12];
  dev_.ReadRegs(kRegOutXLG, d, sizeof(d));
  for (int i = 0; i < 3; ++i) {
    out->raw_gyro[i] = static_cast<int16_t>(d[2 * i] | (d[2 * i + 1] << 8));
    out->raw_accel[i] = static_cast<int16_t>(d[6 + 2 * i] | (d[7 + 2 * i] << 8));
    out->gyro_rps[i] = out->raw_gyro[i] * kGyroRpsPerLsb;
    out->accel_mps2[i] = out->raw_accel[i] * kAccelMps2PerLsb;
  }
}

}  // namespace drivers
