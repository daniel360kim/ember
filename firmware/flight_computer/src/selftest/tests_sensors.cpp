#include <Adafruit_BMP3XX.h>
#include <Adafruit_ISM330DHCX.h>
#include <Adafruit_Sensor.h>
#include <SPI.h>

#include <cmath>

#include "pins.h"
#include "tests.h"

namespace selftest {

namespace {

// Drivers are lazily initialized so WHO_AM_I (raw SPI) can run and report even
// if driver init fails.
Adafruit_BMP3XX g_bmp;
// LSM6DSR WHO_AM_I is 0x6B — same as ISM330DHCX; register map compatible here.
Adafruit_ISM330DHCX g_lsm;
bool g_bmp_ok = false;
bool g_lsm_ok = false;

constexpr uint32_t kSpiHz = 1000000;

uint8_t RawSpiRead(uint8_t cs, uint8_t reg, bool bmp_dummy_byte) {
  SPI.beginTransaction(SPISettings(kSpiHz, MSBFIRST, SPI_MODE0));
  digitalWrite(cs, LOW);
  SPI.transfer(reg | 0x80);
  if (bmp_dummy_byte) {
    SPI.transfer(0x00);  // BMP388 SPI reads clock out one dummy byte first
  }
  const uint8_t value = SPI.transfer(0x00);
  digitalWrite(cs, HIGH);
  SPI.endTransaction();
  return value;
}

void RawSpiWrite(uint8_t cs, uint8_t reg, uint8_t value) {
  SPI.beginTransaction(SPISettings(kSpiHz, MSBFIRST, SPI_MODE0));
  digitalWrite(cs, LOW);
  SPI.transfer(reg & 0x7F);
  SPI.transfer(value);
  digitalWrite(cs, HIGH);
  SPI.endTransaction();
}

bool EnsureBmp() {
  if (!g_bmp_ok) {
    g_bmp_ok = g_bmp.begin_SPI(pins::CS_BARO);
    if (g_bmp_ok) {
      g_bmp.setTemperatureOversampling(BMP3_OVERSAMPLING_8X);
      g_bmp.setPressureOversampling(BMP3_OVERSAMPLING_4X);
      g_bmp.setIIRFilterCoeff(BMP3_IIR_FILTER_COEFF_3);
      g_bmp.setOutputDataRate(BMP3_ODR_50_HZ);
    }
  }
  return g_bmp_ok;
}

bool EnsureLsm() {
  if (!g_lsm_ok) {
    g_lsm_ok = g_lsm.begin_SPI(pins::CS_IMU);
    if (g_lsm_ok) {
      g_lsm.setAccelRange(LSM6DS_ACCEL_RANGE_16_G);
      g_lsm.setGyroRange(LSM6DS_GYRO_RANGE_2000_DPS);
      g_lsm.setAccelDataRate(LSM6DS_RATE_104_HZ);
      g_lsm.setGyroDataRate(LSM6DS_RATE_104_HZ);
    }
  }
  return g_lsm_ok;
}

// Waits for a rising edge (or already-high level) on `pin` within timeout.
bool WaitPinHigh(uint8_t pin, uint32_t timeout_ms) {
  const uint32_t start = millis();
  while (millis() - start < timeout_ms) {
    if (digitalRead(pin)) {
      return true;
    }
  }
  return false;
}

}  // namespace

TestResult TestBaroWhoAmI() {
  const uint8_t id = RawSpiRead(pins::CS_BARO, 0x00, /*bmp_dummy_byte=*/true);
  if (id == 0x50) {
    return Pass("CHIP_ID=0x%02X", id);
  }
  return Fail("CHIP_ID=0x%02X (want 0x50) — check BMP388 solder/SPI", id);
}

TestResult TestImuWhoAmI() {
  const uint8_t id = RawSpiRead(pins::CS_IMU, 0x0F, /*bmp_dummy_byte=*/false);
  if (id == 0x6B) {
    return Pass("WHO_AM_I=0x%02X (also proves IMU MISO route)", id);
  }
  return Fail("WHO_AM_I=0x%02X (want 0x6B) — check LSM6DSR solder/SPI", id);
}

TestResult TestBaroData() {
  if (!EnsureBmp()) {
    return Fail("driver init failed");
  }
  // First conversion after configuration is unreliable — discard it.
  if (!g_bmp.performReading() || !g_bmp.performReading()) {
    return Fail("performReading failed");
  }
  const float p = g_bmp.pressure;     // Pa
  const float t = g_bmp.temperature;  // C
  // Any plausible ground-level ambient pressure (sea level to ~4400 m).
  if (p < 60000.0f || p > 108000.0f) {
    return Fail("pressure %.0f Pa outside 60-108 kPa", p);
  }
  if (t < 5.0f || t > 45.0f) {
    return Fail("temp %.1f C outside 5-45", t);
  }
  return Pass("%.1f kPa, %.1f C (alt ~%.0f m)",
              p / 1000.0f,
              t,
              44330.0f * (1.0f - powf(p / 101325.0f, 0.1903f)));
}

TestResult TestImuData() {
  if (!EnsureLsm()) {
    return Fail("driver init failed");
  }
  // Let the ODR settle, then read.
  delay(50);
  sensors_event_t accel, gyro, temp;
  g_lsm.getEvent(&accel, &gyro, &temp);
  const float a = std::sqrt(accel.acceleration.x * accel.acceleration.x +
                            accel.acceleration.y * accel.acceleration.y +
                            accel.acceleration.z * accel.acceleration.z);
  const float g =
      std::sqrt(gyro.gyro.x * gyro.gyro.x + gyro.gyro.y * gyro.gyro.y + gyro.gyro.z * gyro.gyro.z);
  if (a < 8.3f || a > 11.3f) {
    return Fail("|accel| %.2f m/s2 (want 9.8 +/-1.5, board at rest)", a);
  }
  if (g > 0.3f) {
    return Fail("|gyro| %.3f rad/s at rest (want <0.3)", g);
  }
  return Pass("|accel|=%.2f m/s2, |gyro|=%.3f rad/s", a, g);
}

TestResult TestImuInterrupts() {
  if (!EnsureLsm()) {
    return Fail("driver init failed");
  }
  // Route accel DRDY to INT1, gyro DRDY to INT2; both should pulse at 104 Hz.
  g_lsm.configInt1(false, false, true);
  g_lsm.configInt2(false, true, false);
  const bool int1 = WaitPinHigh(pins::INT_IMU_1, 500);
  const bool int2 = WaitPinHigh(pins::INT_IMU_2, 500);
  // DRDY latches until read; clear routing and drain one sample.
  sensors_event_t accel, gyro, temp;
  g_lsm.getEvent(&accel, &gyro, &temp);
  g_lsm.configInt1(false, false, false);
  g_lsm.configInt2(false, false, false);
  if (int1 && int2) {
    return Pass("INT1 and INT2 both toggled");
  }
  return Fail("INT1 %s, INT2 %s (want both high within 500 ms)",
              int1 ? "ok" : "stuck",
              int2 ? "ok" : "stuck");
}

TestResult TestBaroInterrupt() {
  if (!EnsureBmp()) {
    return Fail("driver init failed");
  }
  // INT_CTRL (0x19): drdy_en (bit 6) | int_level active-high (bit 1) = 0x42.
  RawSpiWrite(pins::CS_BARO, 0x19, 0x42);
  // performReading triggers a forced-mode conversion; DRDY asserts at the end.
  g_bmp.performReading();
  const bool ok = WaitPinHigh(pins::INT_BARO, 500);
  // Reading DATA registers via another performReading clears the latch.
  g_bmp.performReading();
  if (ok) {
    return Pass("INT_BARO toggled on DRDY");
  }
  return Fail("no edge on INT_BARO within 500 ms");
}

}  // namespace selftest
