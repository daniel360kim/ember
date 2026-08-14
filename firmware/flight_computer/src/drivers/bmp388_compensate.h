// BMP388 output compensation — the floating-point algorithm from the Bosch
// datasheet (section 9.1 / Bosch bmp3 reference driver), separated from the
// SPI driver so it compiles and tests on the native env. No Arduino.h.

#pragma once

#include <cstddef>
#include <cstdint>

namespace bmp388 {

// Trim registers 0x31..0x45, 21 bytes, exactly as read from the sensor NVM.
inline constexpr size_t kTrimLen = 21;

// Trim coefficients already scaled to floating point per the datasheet.
struct Calib {
  float par_t1, par_t2, par_t3;
  float par_p1, par_p2, par_p3, par_p4, par_p5, par_p6;
  float par_p7, par_p8, par_p9, par_p10, par_p11;
};

// Parses the raw 21-byte NVM trim blob (little-endian, signed fields per the
// datasheet register map) and applies the 2^n scale factors.
Calib ParseCalib(const uint8_t trim[kTrimLen]);

// 24-bit raw temperature -> degC. Must be called per sample before pressure
// compensation (pressure depends on the linearized temperature).
float CompensateTemperature(uint32_t raw_temp, const Calib& c);

// 24-bit raw pressure + linearized temperature (the return value of
// CompensateTemperature for the same sample) -> Pa.
float CompensatePressure(uint32_t raw_press, float t_lin, const Calib& c);

// International barometric formula; reference pressure in Pa (ground level).
float PressureToAltitude(float pressure_pa, float ref_pa);

}  // namespace bmp388
