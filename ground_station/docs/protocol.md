# Ember wire protocol v2

Human-readable mirror of `firmware/flight_computer/include/protocol.h` (the
implementation authority). Golden vectors both sides test against:
`ground_station/shared/test_vectors.json`. Any wire change bumps
`PROTOCOL_VERSION` and updates all three files together.

**Version 2** added the servo calibration with its limits (CMD_CAL_GET,
CMD_CAL_SET, CAL_DATA), the kind of nozzle mount (CMD_MOUNT_GET, CMD_MOUNT_SET,
MOUNT_DATA), CMD_SERVO_RAW, TELEM_SERVO and the ACK status STORAGE_FAILED. Of
everything that version 1 had, only the version byte has changed. The firmware speaks one
version only and drops frames of any other without an answer, so a board with
version 1 firmware has to be addressed with version 1 frames. The ground station
reads both.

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
- All multi-byte fields little-endian. `ver` is `PROTOCOL_VERSION = 2`;
  receivers drop frames with a version they do not know and count the mismatch.
- Parser resync: on bad CRC/length, scan forward for the next `0xEB 0x90`. The
  ground station looks for it right after the failed sync pair, the firmware
  only among the bytes that follow the failed frame, so that a damaged length
  can cost it the next frame as well.

## Message types

| type | name | dir | payload |
|------|------|-----|---------|
| 0x10 | TELEM_FAST | down | `t_ms u32, q_xyz 3×i16, gyro 3×i16, gimbal_x i16, gimbal_y i16, alt_dm i16, state u8, flags u8` (24 B) |
| 0x11 | TELEM_STATUS | down | `t_ms u32, vbatt_mV u16, v6_mV u16, v5_mV u16, v3_mV u16, temp_cC i16, vz_cms i16, alt_max_dm i16, loop_us_max u16, log_state u8, flags u8` (22 B) |
| 0x12 | TELEM_IMU | down | `t_ms u32, accel 3×i16` (10 B) — raw LSM6DSR ±16 g LSB, 0.488 mg/LSB; sent along with TELEM_FAST |
| 0x13 | TELEM_SERVO | down | `t_ms u32, angle_cdeg 3×u16, held u8` (11 B, v2) — USB only; servo angles as commanded, by servo number |
| 0x20 | CMD_PING | up | none |
| 0x21 | CMD_ARM | up | `magic u32` = 0x41524D21 ("ARM!") |
| 0x22 | CMD_DISARM | up | none |
| 0x23 | CMD_DEPLOY_TEST | up | `magic u32` = 0x44504C59 ("DPLY"); releases the parachute servo and stows it again after 3 s |
| 0x24 | CMD_STATUS_REQ | up | none — triggers an immediate TELEM_STATUS |
| 0x25 | CMD_PID_SET | up | `axis u8, kp f32, ki f32, kd f32` (13 B) |
| 0x26 | CMD_PID_GET | up | `axis u8` |
| 0x27 | CMD_SERVO_TEST | up | `servo u8, angle_cdeg i16` — 0: angle of the parachute servo, cut to its limits; 1, 2: deflection of the nozzle in x, in y, with either mount, cut to the limit of the mount |
| 0x28 | CMD_GIMBAL_JOG | up | `x_cdeg i16, y_cdeg i16` — deflection of the nozzle, cut to the limit of the mount |
| 0x29 | CMD_ALT_ZERO | up | none — takes the present pressure for the ground and measures the gyro bias again (2 s at rest) |
| 0x2A | CMD_TELEM_RATE | up | `hz u8` (1–50) — of the radio only |
| 0x2B | CMD_LOG_LIST | up | none; USB only |
| 0x2C | CMD_LOG_READ | up | `index u16`; USB only |
| 0x2D | CMD_TEST_RUN | up | `test_id u8` |
| 0x2E | CMD_TEST_LIST | up | none |
| 0x2F | CMD_CAL_GET | up | `servo u8` (0 = parachute, 1 = J6, 2 = J7; v2) |
| 0x30 | CMD_CAL_SET | up | `servo u8, a f32, b f32, c f32, low_cdeg u16, high_cdeg u16` (17 B, v2) |
| 0x31 | CMD_SERVO_RAW | up | `servo u8, angle_cdeg u16` (3 B, v2) — servo angle, past the calibration but not past its limits |
| 0x32 | CMD_MOUNT_GET | up | none (v2) |
| 0x33 | CMD_MOUNT_SET | up | `kind u8 (0 = XY, 1 = polar), limit_deg f32, turn_dps f32` (9 B, v2) |
| 0x40 | ACK | down | `cmd u8, status u8` — every command gets exactly one |
| 0x45 | PID_GAINS | down | `axis u8, kp f32, ki f32, kd f32` |
| 0x46 | LOG_INFO | down | `index u16, size_bytes u32, name char[16]` |
| 0x47 | LOG_CHUNK | down | `index u16, seq u16, data u8[≤21]` (frame len gives chunk size); `seq` wraps to 0 after 65535, which is after 1.4 MB |
| 0x48 | LOG_END | down | `index u16, crc32 u32` (zlib CRC-32 of whole file) |
| 0x49 | TEST_RESULT | down | `test_id u8, verdict u8 (0 pass, 1 fail, 2 skip, 3 running), detail char[23]` |
| 0x4A | CAL_DATA | down | `servo u8, flags u8 (bit 0: stored in the EEPROM), a f32, b f32, c f32, low_cdeg u16, high_cdeg u16` (18 B, v2) |
| 0x4B | MOUNT_DATA | down | `kind u8, flags u8 (as in CAL_DATA), limit_deg f32, turn_dps f32` (10 B, v2) |

## Telemetry rates

TELEM_FAST and TELEM_IMU go out over USB 50 times a second, always. Over the
radio they start with 20 a second, which CMD_TELEM_RATE changes until the next
restart. TELEM_STATUS goes out once a second on both, TELEM_SERVO ten times a
second over USB only.

`gimbal_x`/`gimbal_y` in TELEM_FAST are the deflection of the nozzle as
commanded, behind its speed limit, whatever it hangs in. What the limits of a
servo cut off does not show there but in TELEM_SERVO, whose angles are those that
go to the servos in the end, in hundredths of a degree. In its `held`, bits 1 and
2 are set while CMD_SERVO_RAW holds J6 or J7, and bit 0 while the parachute servo
stands where CMD_SERVO_RAW or CMD_SERVO_TEST has put it: until it is stowed or
released, also by CMD_ARM.

## Answers

Every frame that arrives whole and with the right version gets exactly one ACK,
on the link it came on. Results come first, then the ACK: PID_GAINS, CAL_DATA,
MOUNT_DATA, the LOG_INFOs of CMD_LOG_LIST and the TEST_RESULTs. What takes longer follows
the ACK:

- CMD_LOG_READ: ACK, then the LOG_CHUNKs and LOG_END.
- CMD_STATUS_REQ: ACK, then TELEM_STATUS, on both links.
- CMD_TEST_RUN of a phased test: TEST_RESULT "running", ACK, and the verdict
  when it is there.

Telemetry goes on in between. A payload of the wrong length is a BAD_PARAM
(BAD_MAGIC for the two commands with a magic); what a command without payload
carries is ignored.

## What is refused when

| command | carried out in | otherwise |
|---------|----------------|-----------|
| CMD_ARM | IDLE, with IMU and barometer working | WRONG_STATE |
| CMD_DISARM | IDLE (does nothing), ARMED, ERROR (to IDLE), LANDED (only ends the log: the state stays LANDED until a restart) | WRONG_STATE: **not in flight**, from BOOST to DESCENT |
| CMD_DEPLOY_TEST, CMD_SERVO_TEST, CMD_GIMBAL_JOG, CMD_SERVO_RAW, CMD_CAL_SET, CMD_MOUNT_SET | IDLE | WRONG_STATE |
| CMD_TEST_RUN | IDLE and ERROR, tests 8–10 only in IDLE | WRONG_STATE; BUSY while another test runs |
| CMD_ALT_ZERO | IDLE and ERROR | WRONG_STATE; BUSY without a barometer |
| CMD_LOG_LIST, CMD_LOG_READ | IDLE and ERROR, with an SD card | WRONG_STATE; NOT_SUPPORTED over the radio; CMD_LOG_READ is BUSY during a transfer |
| CMD_PING, CMD_STATUS_REQ, CMD_PID_SET, CMD_PID_GET, CMD_TELEM_RATE, CMD_TEST_LIST, CMD_CAL_GET, CMD_MOUNT_GET | every state, also in flight | |

CMD_GIMBAL_JOG, CMD_MOUNT_SET, and CMD_SERVO_TEST and CMD_SERVO_RAW for servos 1
and 2 are BUSY while the gimbal sweep test runs. Of several reasons to refuse a
command the state counts first, then its values (BAD_PARAM), then the sweep.

CMD_ARM leaves nothing of the ground tests behind: it centres the nozzle, stows
the parachute servo, and ends jogs, raw holds, a gimbal sweep (verdict fail) and
the 3 s of a CMD_DEPLOY_TEST. If it is refused, all of that goes on.

## Servo calibration (version 2)

| servo | a | b | c |
|-------|---|---|---|
| 0 parachute | servo angle that holds | servo angle that releases, at least 10° from a | 0 |
| 1 J6, 2 J7 | servo angle at mount angle 0 | servo degrees per degree of the mount, 0.2–12 | direction, +1 or −1 |

For J6 and J7 `servo angle = a + c · b · mount angle`. What the mount angle is
depends on the mount: the deflection x (J6) or y (J7) of an XY mount, the plane r
(J6) or the tilt t (J7) of a polar one, see below. J6 and J7 have a calibration
for each kind, and all commands here are about the present one.

**Limits.** `low` and `high` are servo angles within 0–180° and at least 10°
apart. **Nothing ever drives the servo past them**: no deflection in flight, no
test, no release, no raw command. Both angles of the parachute servo, and `a` of
J6 and J7, have to lie within them. A full deflection need not: it is cut off at
the limit, and the board does not complain, so that is for the ground station to
point out.

| defaults | a | b | c | low | high |
|----------|---|---|---|-----|------|
| parachute | 30 | 150 | 0 | 0 | 180 |
| J6 and J7 of an XY mount | 90 | 6 | +1 | 30 | 150 |
| J6 of a polar mount | 90 | 1 | +1 | 0 | 180 |
| J7 of a polar mount | 90 | 4.5 | +1 | 67 | 113 |

- **CMD_CAL_GET** answers with the calibration that applies. Without bit 0 in
  `flags` it is not in the EEPROM: the defaults of the firmware, or one whose
  storing has failed.
- **CMD_CAL_SET** checks the numbers (BAD_PARAM), applies them at once, writes
  them to the EEPROM and reads them back. STORAGE_FAILED means that they apply,
  but only until the board is switched off. A parachute servo at its stowed
  angle, or a nozzle at some deflection, moves to where that now is; a servo that
  stands elsewhere, or that CMD_SERVO_RAW holds, stays. If the new limits exclude
  where a servo stands, it goes to the limit either way. The board stands still
  while it writes, for about 10 ms and in rare cases for half a second.
- **CMD_SERVO_RAW** puts a servo at a servo angle at once, without the limit of
  the mount and its speed limits. The limits of the servo hold: BAD_PARAM beyond.
  J6 or J7 is held there until CMD_GIMBAL_JOG, CMD_SERVO_TEST of its axis (with a
  polar mount of either), CMD_MOUNT_SET, the gimbal sweep test or CMD_ARM.
  Meanwhile `gimbal_x`/`gimbal_y` show the deflection that the calibration makes
  of the servo angles, which can be more than the limit of the mount. The
  parachute servo stays until the next command that moves it; the stowing at the
  end of a CMD_DEPLOY_TEST is called off. To stow it again, send CMD_SERVO_TEST
  with its stowed angle.

The board reads calibrations and mount before it moves a servo for the first
time. A record that is damaged, or was written by a firmware with another
layout, counts as none.

## Nozzle mounts (version 2)

| kind | J6 | J7 | `limit_deg` | default |
|------|----|----|-------------|---------|
| 0 XY | deflects the nozzle in x | in y | on each axis, a square | 5 |
| 1 polar | turns the plane in which J7 tilts the nozzle | tilts it, to both sides | in any direction, a circle | 5 (what a ground station should propose) |

`limit_deg` is 1–15. `turn_dps`, 30–2000 and 400 by default, is how fast J6 turns
the plane of a polar mount; an XY mount only keeps it. A board that has never
been told is XY with 5°.

- **CMD_MOUNT_GET** answers with the mount that applies; `flags` as in CAL_DATA.
- **CMD_MOUNT_SET** ends jogs and the raw holds of J6 and J7, takes the
  calibrations that these have on that mount, centres the nozzle and stores the
  mount. STORAGE_FAILED as for CMD_CAL_SET. The parachute servo has nothing to do
  with it. Changing back and forth loses no calibration.

Commands, controller, telemetry and log count the deflection as x and y with both
mounts. In body axes it takes the end of the nozzle to p = [x, −y].

On a polar mount r is the direction of the plane, from body +x towards body +y,
counted about +z (the nose), and t is the tilt of the end of the nozzle towards
r, of either sign:

```
p = t · [cos r, sin r]      x = t · cos r      y = −t · sin r
```

What r can be follows from the calibration of J6, applied backwards to its two
limits, and cut to −180…180°. With limits 10 and 170, centre 90 and ratio 1 that
is −80…80°. A range of −90…90° reaches every direction, because t has both signs.

A thousand times a second the firmware goes through these steps. r starts at 0,
or at the end of its range that is nearest to it; centring the nozzle takes it
back there.

1. Cut |p| to the limit. If it is 0.25° or less, r stays: its target is the
   present r.
2. Otherwise c is the direction of p, modulo 180°, that is nearest to the present
   r, so within 90° of it.
3. If c is in the range, it is the target. If it is past an end of the range by
   20° or less, that end is.
4. If it is further past, the target is c + 180° or c − 180°, whichever is in the
   range. If that is outside, too, the target is an end of the range: the one next
   to whichever of c, c + 180° and c − 180° is the least far outside, but only if
   it is so by more than 0.5°; otherwise that of c. This happens only with a range
   of less than 160°.
5. r moves towards the target by no more than `turn_dps` allows. Then
   t = p · [cos r, sin r] with this new r, and t follows at no more than 130°/s,
   x and y of an XY mount at no more than 200°/s.

While J6 is held by CMD_SERVO_RAW, r is what the calibration makes of its angle,
and t is still that of step 5.

## Tests

CMD_TEST_LIST is answered with one TEST_RESULT per available test carrying
verdict 2 (skip) and the test name in `detail`, followed by the Ack — there is
no separate list-info message type. CMD_TEST_RUN then re-uses the same ids.

Test ids: 0 baro read, 1 imu read, 2 sd card, 3 radio init, 4 rails,
5 baro interrupt, 6 imu interrupt, 7 sd bench, 8 gimbal sweep, 9 buzzer,
10 led cycle. Phased tests (5-10) first send a TEST_RESULT with verdict 3
(running), then the final verdict when done; only one test runs at a time
(kBusy otherwise). Ids 8-10 are actuator tests and are NACKed kWrongState
unless the vehicle is IDLE. The gimbal sweep takes the nozzle to the limit of the
mount and back, first in x, then in y, in 4 s; a polar mount in between gets the
time for a quarter turn. It ends jogs and raw holds and leaves the nozzle
centred. The deploy-servo cycle is intentionally NOT a test id — use
CMD_DEPLOY_TEST (magic + confirmation) for it.

## Enums / scales

- FlightState: 0 IDLE, 1 ARMED, 2 BOOST, 3 COAST, 4 APOGEE, 5 DESCENT,
  6 LANDED, 7 ERROR.
- flags bits: 0 ARMED, 1 DEPLOYED, 2 SD_OK, 3 LOW_BATT, 4 SENSOR_ERR,
  5 TVC_ACTIVE. DEPLOYED is set whenever the parachute servo was last sent
  anywhere but to its stowed angle (within 0.5°): by the release in flight, and
  on the ground by CMD_DEPLOY_TEST, CMD_SERVO_TEST or CMD_SERVO_RAW.
- Ack status: 0 OK, 1 BAD_MAGIC, 2 WRONG_STATE, 3 BAD_PARAM, 4 UNKNOWN_CMD,
  5 BUSY, 6 NOT_SUPPORTED, 7 STORAGE_FAILED (v2).
- Quaternion: transmitted as x,y,z scaled by 32767 with the convention w ≥ 0
  (sender negates the quaternion first if needed); receiver reconstructs
  `w = sqrt(max(0, 1 − x² − y² − z²))`.
- gyro: 0.061 dps/LSB (LSM6DSR ±2000 dps). Angles in centidegrees, altitude
  in decimeters, temperatures centi-°C, voltages mV.

## Radio specifics

Uplink commands over NRF24 ride **ack payloads** on the telemetry pipe
(dynamic payloads enabled); the flight computer stays in TX mode. Log transfer
is refused over the radio with ACK status NOT_SUPPORTED.

The other end is the ground radio (`firmware/ground_radio`), which passes frames
on unchanged. It gives the flight computer one command at a time, with a pause of
10 ms, because the firmware keeps only one until its next pass. A command that no
packet has taken along after 500 ms is thrown away and gets no answer. CMD_DISARM
throws away what is waiting before it.
