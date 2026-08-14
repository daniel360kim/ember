# Ember wire protocol v1

Human-readable mirror of `firmware/flight_computer/include/protocol.h` (the
implementation authority). Golden vectors both sides test against:
`ground_station/shared/test_vectors.json`. Any wire change bumps
`PROTOCOL_VERSION` and updates all three files together.

The same byte stream is spoken over USB serial and the NRF24 link; the ground
station opens a COM port and does not care which transport is behind it.

## Frame

```
0xEB 0x90 | len u8 | type u8 | ver u8 | payload[len] | crc16 u16 LE
```

- `len` counts payload bytes only, **max 25** → whole frame ≤ 32 bytes = one
  NRF24 packet. No fragmentation on the radio path.
- `crc16` = CRC-16/CCITT-FALSE (poly 0x1021, init 0xFFFF, no reflection, no
  xor-out) over `len..payload`. Check value: `crc16("123456789") == 0x29B1`.
- All multi-byte fields little-endian. `ver` is `PROTOCOL_VERSION = 1`;
  receivers drop frames with a different version and count the mismatch.
- Parser resync: on bad CRC/length, scan forward for the next `0xEB 0x90`.

## Message types

| type | name | dir | payload |
|------|------|-----|---------|
| 0x10 | TELEM_FAST | down | `t_ms u32, q_xyz 3×i16, gyro 3×i16, gimbal_x i16, gimbal_y i16, alt_dm i16, state u8, flags u8` (24 B) |
| 0x11 | TELEM_STATUS | down | `t_ms u32, vbatt_mV u16, v6_mV u16, v5_mV u16, v3_mV u16, temp_cC i16, vz_cms i16, alt_max_dm i16, loop_us_max u16, log_state u8, flags u8` (22 B) |
| 0x12 | TELEM_IMU | down | `t_ms u32, accel 3×i16` (10 B) — raw LSM6DSR ±16 g LSB, 0.488 mg/LSB; sent at the telemetry rate on both transports |
| 0x20 | CMD_PING | up | none |
| 0x21 | CMD_ARM | up | `magic u32` = 0x41524D21 ("ARM!") |
| 0x22 | CMD_DISARM | up | none (always allowed) |
| 0x23 | CMD_DEPLOY_TEST | up | `magic u32` = 0x44504C59 ("DPLY"); ground + disarmed only |
| 0x24 | CMD_STATUS_REQ | up | none — triggers an immediate TELEM_STATUS |
| 0x25 | CMD_PID_SET | up | `axis u8, kp f32, ki f32, kd f32` (13 B) |
| 0x26 | CMD_PID_GET | up | `axis u8` |
| 0x27 | CMD_SERVO_TEST | up | `servo u8 (0=deploy,1=gimbal X,2=gimbal Y), angle_cdeg i16`; ground + disarmed only |
| 0x28 | CMD_GIMBAL_JOG | up | `x_cdeg i16, y_cdeg i16`; ground + disarmed only |
| 0x29 | CMD_ALT_ZERO | up | none |
| 0x2A | CMD_TELEM_RATE | up | `hz u8` (1–50) |
| 0x2B | CMD_LOG_LIST | up | none; USB only |
| 0x2C | CMD_LOG_READ | up | `index u16`; USB only |
| 0x2D | CMD_TEST_RUN | up | `test_id u8` |
| 0x2E | CMD_TEST_LIST | up | none |
| 0x40 | ACK | down | `cmd u8, status u8` — every command gets exactly one |
| 0x45 | PID_GAINS | down | `axis u8, kp f32, ki f32, kd f32` |
| 0x46 | LOG_INFO | down | `index u16, size_bytes u32, name char[16]` |
| 0x47 | LOG_CHUNK | down | `index u16, seq u16, data u8[≤21]` (frame len gives chunk size) |
| 0x48 | LOG_END | down | `index u16, crc32 u32` (zlib CRC-32 of whole file) |
| 0x49 | TEST_RESULT | down | `test_id u8, verdict u8 (0 pass, 1 fail, 2 skip, 3 running), detail char[23]` |

CMD_TEST_LIST is answered with one TEST_RESULT per available test carrying
verdict 2 (skip) and the test name in `detail`, followed by the Ack — there is
no separate list-info message type. CMD_TEST_RUN then re-uses the same ids.

Test ids: 0 baro read, 1 imu read, 2 sd card, 3 radio init, 4 rails,
5 baro interrupt, 6 imu interrupt, 7 sd bench, 8 gimbal sweep, 9 buzzer,
10 led cycle. Phased tests (5-10) first send a TEST_RESULT with verdict 3
(running), then the final verdict when done; only one test runs at a time
(kBusy otherwise). Ids 8-10 are actuator tests and are NACKed kWrongState
unless the vehicle is IDLE. The deploy-servo cycle is intentionally NOT a
test id — use CMD_DEPLOY_TEST (magic + confirmation) for it.

## Enums / scales

- FlightState: 0 IDLE, 1 ARMED, 2 BOOST, 3 COAST, 4 APOGEE, 5 DESCENT,
  6 LANDED, 7 ERROR.
- flags bits: 0 ARMED, 1 DEPLOYED, 2 SD_OK, 3 LOW_BATT, 4 SENSOR_ERR,
  5 TVC_ACTIVE.
- Ack status: 0 OK, 1 BAD_MAGIC, 2 WRONG_STATE, 3 BAD_PARAM, 4 UNKNOWN_CMD,
  5 BUSY, 6 NOT_SUPPORTED.
- Quaternion: transmitted as x,y,z scaled by 32767 with the convention w ≥ 0
  (sender negates the quaternion first if needed); receiver reconstructs
  `w = sqrt(max(0, 1 − x² − y² − z²))`.
- gyro: 0.061 dps/LSB (LSM6DSR ±2000 dps). Angles in centidegrees, altitude
  in decimeters, temperatures centi-°C, voltages mV.

## Radio specifics

Uplink commands over NRF24 ride **ack payloads** on the telemetry pipe
(dynamic payloads enabled); the flight computer stays in TX mode. Log transfer
is refused over the radio with ACK status NOT_SUPPORTED.
