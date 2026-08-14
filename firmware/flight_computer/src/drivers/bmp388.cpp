#include "bmp388.h"

namespace drivers {

bool Bmp388::Begin() {
  dev_.Begin();

  // A dummy read puts the part's interface in SPI mode after power-up.
  dev_.ReadReg(kRegChipId);
  if (dev_.ReadReg(kRegChipId) != kChipId)
    return false;

  dev_.WriteReg(kRegCmd, kCmdSoftReset);
  delay(5);
  if (dev_.ReadReg(kRegChipId) != kChipId)
    return false;

  uint8_t trim[bmp388::kTrimLen];
  dev_.ReadRegs(kRegTrim, trim, sizeof(trim));
  calib_ = bmp388::ParseCalib(trim);

  dev_.WriteReg(kRegOsr, 0x03);       // osr_p x8, osr_t x1
  dev_.WriteReg(kRegOdr, 0x02);       // 50 Hz
  dev_.WriteReg(kRegConfig, 2 << 1);  // IIR coefficient 3
  dev_.WriteReg(kRegIntCtrl, 0x42);   // DRDY on INT, push-pull, active high
  dev_.WriteReg(kRegPwrCtrl, 0x33);   // press_en | temp_en | normal mode
  return true;
}

bool Bmp388::DataReady() {
  return dev_.ReadReg(kRegStatus) & (1 << 5);  // drdy_press
}

bool Bmp388::ReadSample(BaroSample* out) {
  uint8_t d[6];
  dev_.ReadRegs(kRegData, d, sizeof(d));
  const uint32_t raw_p = static_cast<uint32_t>(d[0]) | (static_cast<uint32_t>(d[1]) << 8) |
                         (static_cast<uint32_t>(d[2]) << 16);
  const uint32_t raw_t = static_cast<uint32_t>(d[3]) | (static_cast<uint32_t>(d[4]) << 8) |
                         (static_cast<uint32_t>(d[5]) << 16);
  // All-zero data means the conversion engine isn't running.
  if (raw_p == 0 && raw_t == 0)
    return false;
  out->temperature_c = bmp388::CompensateTemperature(raw_t, calib_);
  out->pressure_pa = bmp388::CompensatePressure(raw_p, out->temperature_c, calib_);
  return true;
}

}  // namespace drivers
