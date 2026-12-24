// Writes what the flight computer would: a log on the SD card, and telemetry as the ground station records it.
//
//   records READINGS SD_LOG TELEMETRY
//
// READINGS holds rows of 15 doubles in physical units: time (s), accelerometer (m/s^2, 3), gyro (rad/s, 3),
// quaternion (w, x, y, z), pressure (Pa), altitude (m), nozzle x and y (deg). The struct in log_record.h is cut out of
// sd_logger.h by the test. The lines that fill the messages are those of main.cpp.

#include <cmath>
#include <cstdint>
#include <cstdio>

#include "comms/frame.h"
#include "comms/telemetry.h"
#include "log_record.h"
#include "protocol.h"

int main(int argc, char** argv) {
  if (argc != 4)
    return 2;
  FILE* in = fopen(argv[1], "rb");
  FILE* card = fopen(argv[2], "wb");
  FILE* ground = fopen(argv[3], "wb");
  double row[15];
  uint16_t seq = 65530;  // so that the counter wraps early
  while (fread(row, sizeof(double), 15, in) == 15) {
    float quat[4] = {float(row[7]), float(row[8]), float(row[9]), float(row[10])};
    const uint8_t state = row[0] < 0.5 ? 1 : 2;

    LogRecord r{};
    r.magic = 0x4C45;
    r.seq = seq++;
    r.t_us = uint32_t(uint64_t(4294.0e6 + 1e6 * row[0]));  // the clock wraps after 0.97 s
    for (int i = 0; i < 3; ++i) {
      r.raw_accel[i] = int16_t(lround(row[1 + i] / ACCEL_MPS2_PER_LSB));
      r.raw_gyro[i] = int16_t(lround(row[4 + i] / GYRO_RPS_PER_LSB));
    }
    comms::PackQuat(quat, r.q_xyz);
    r.press_pa = float(row[11]);
    r.alt_cm = int32_t(row[12] * 100.0);
    r.gimbal_cmd_x_cdeg = comms::PackCentiDeg(float(row[13]));
    r.gimbal_cmd_y_cdeg = comms::PackCentiDeg(float(row[14]));
    r.state = state;
    fwrite(&r, sizeof(r), 1, card);

    proto::TelemFast t{};
    t.t_ms = uint32_t(5000 + 1000 * row[0]);
    comms::PackQuat(quat, t.q_xyz);
    for (int i = 0; i < 3; ++i)
      t.gyro[i] = comms::PackGyro(float(row[4 + i]));
    t.gimbal_x = comms::PackCentiDeg(float(row[13]));
    t.gimbal_y = comms::PackCentiDeg(float(row[14]));
    t.alt_dm = comms::PackDeciMeters(float(row[12]));
    t.state = state;
    proto::TelemImu m{};
    m.t_ms = t.t_ms;
    for (int i = 0; i < 3; ++i)
      m.accel[i] = r.raw_accel[i];
    uint8_t frame[proto::MAX_FRAME];
    const uint32_t heard = t.t_ms + 7;  // the ground station puts its own clock and the length in front
    for (int kind = 0; kind < 2; ++kind) {
      const uint16_t n = uint16_t(kind ? proto::EncodeFrame(proto::MsgType::kTelemImu, m, frame) : proto::EncodeFrame(proto::MsgType::kTelemFast, t, frame));
      fwrite(&heard, 4, 1, ground);
      fwrite(&n, 2, 1, ground);
      fwrite(frame, 1, n, ground);
    }
  }
  return 0;
}
