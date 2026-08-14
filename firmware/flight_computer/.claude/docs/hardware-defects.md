# Known hardware defects — flight computer board rev 1

Defects found on the assembled board that firmware must work around. Each entry
records what is wrong, how it was verified, what was done about it, and what the
next PCB spin needs to change.

---

## HW-001 — All seven MOSFETs have swapped gate/source/drain (rev 1, all units)

**Status:** open (silicon defect, cannot be fixed in firmware)
**Found:** 2026-08-14, during first battery bring-up
**Symptom that exposed it:** no voltage on Q1's VOUT with the battery connected

### Root cause

Every FET on the board was drawn with a generic *simulation* symbol
(`Simulation_SPICE:PMOS` / `Simulation_SPICE:NMOS`) that declares pin order
`1=D 2=G 3=S`, but each was assigned a real SOT-23 footprint. The actual parts
(AO3401A, AO3400A, 2N7002) are all `1=G 2=S 3=D` in SOT-23.

The simulation symbols carry no footprint contract — they exist to define
ngspice pin order, not package pinout — so KiCad never flagged the mismatch.

| Ref | Part | Sheet | Symbol claims | SOT-23 actually is |
|---|---|---|---|---|
| Q1 | AO3401A | `reverse_polarity.kicad_sch` | 1=D 2=G 3=S | 1=G 2=S 3=D |
| Q2, Q6 | AO3401A (pyro high side) | `pyro.kicad_sch` ×2 | 1=D 2=G 3=S | 1=G 2=S 3=D |
| Q3, Q5 | 2N7002 (arm level shift) | `pyro.kicad_sch` ×2 | 1=D 2=G 3=S | 1=G 2=S 3=D |
| Q4, Q7 | AO3400A (pyro low side) | `pyro.kicad_sch` ×2 | 1=D 2=G 3=S | 1=G 2=S 3=D |

`pyro.kicad_sch` is instantiated twice (Pyro 1 → Q2/Q3/Q4, Pyro 2 → Q5/Q6/Q7),
so the single symbol error propagated to six pyro FETs.

The remap is a 3-cycle, not a 2-pin swap, so **no rotation or mirroring of the
part fixes it**. Rework requires three flying wires per device.

### Consequences

**Q1 (reverse polarity):** BAT+ landed on the gate, so no conduction path to
VOUT existed at all. The entire board was unpowered.

**Pyro channels:** `PYRO+` lands on Q2/Q6's gate and `PYRO-` lands on Q4/Q7's
gate. The switch channels are not in the firing loop at all, so **the channels
cannot fire under any firmware state** — the safe failure direction. The only
source that reaches `PYRO+` is +3.3 V through D2/R13 (4.7 k); worst case into a
dead short is ~700 µA, roughly 70× below the no-fire current of a sensitive
e-match.

**MCU pin hazard (this is the part that bites):** R8/R23 (10 k) pull Q3/Q5's
real gate to VIN, holding them permanently on. Asserting `ARM_x` then drives
3.3 V through R10/R20 (100 Ω) into a closed channel to ground — **~30 mA on
Teensy pins 26/27**. Asserting `FIRE_x` drives R11/R22 (100 Ω) into Q4/Q7's
body diode to ground — **~26 mA on pins 25/28**. Both are far past the ~4 mA
per-pin design figure. The i.MX RT1062 pad current-limits and sags rather than
truly sourcing that, but sustained or repeated assertion risks damaging it.

**Continuity sense still works.** The sense path (+3.3 V → D2 → R13 → `PYRO+` →
igniter → `PYRO-` → R14 → `CONT_n` → R15 → GND) is entirely passive and
contains no FET channel: ~0 V with no igniter, ~0.8 V with one. What is lost is
the *armed* reading, which relied on Q2 pulling `PYRO+` to the 8.4 V rail.
Armed and disarmed now read identically, and `kContPresentMin = 1.0 V` is never
reached. Do not treat `CONT_n` as an arm-path verification.

No VIN→GND short exists: Q2's channel bridges VIN to `Net-(Q2-G)`, which R8
already ties to VIN, and Q3's channel only reaches `Net-(Q3-G)`.

### Rework performed

**Q1 only.** Pads 1 and 3 shorted together (2.31 mm apart, diagonal), FET
bypassed. VOUT = BAT+ directly and the board powers up.

> **The board now has NO reverse-polarity protection.** A backwards battery on
> J2 puts −8.4 V across everything. Key the connector or mark polarity.

R37, R38 and D7 were left populated. With Q1 bypassed the only path is
VIN → D7 → R37 (100 k) → GND with D7 reverse-biased below its 5.1 V knee, so
leakage is ~29 µA at 8 V. Harmless.

The six pyro FETs were **not** reworked — six dead-bugged SOT-23s in a pyro
path is not flightworthy. Pyro is disabled in firmware instead (see HW-002).

### Fix for the next spin

1. Replace all four `Simulation_SPICE` symbols with correctly-pinned parts
   (G=1, S=2, D=3), or edit the symbols' pin numbers to match.
2. Re-import the netlist and re-route.
3. **Standing rule:** `Simulation_SPICE:*` symbols are simulation-only and have
   no footprint contract. They must never carry a `Footprint` property. This
   single check would have caught all seven.

---

## HW-002 — Pyro channels disabled in firmware

**Status:** intentional, follows from HW-001
**Decided:** 2026-08-14

Both pyro channels are disabled via `pins::PYRO_PRESENT = false`. Parachute
deployment moves to a servo on J6 (see HW-003).

What the flag does:

- `TestPyroLogicLevel()` returns `SKIP` **before** reaching its `ARM` assertion.
  This was the concrete hazard: it is a Level 1 *automated* test with no typed
  gate, and it drove `ARM_x` high for 200 ms on both channels. It also *passed*
  while doing so, because with no igniter attached the idle and armed `CONT`
  readings are now identical — a green result and a stressed pad.
- `PyroMenu()` refuses to enter, so `ContinuityCheck()` and `FireChannel()`
  are unreachable.
- `PyroSafe()` is deliberately **left active**. Holding all four pins low is
  exactly what makes leaving the parts populated safe, and it still runs from
  `setup()` in both build environments.

The pyro code is retained rather than deleted so a corrected board spin can
re-enable it by flipping one constant. Do not re-enable it on a rev 1 board.

Leaving the pyro components populated is safe with the flag off: quiescent
draw is ~0 with no igniters attached, and no ignition path exists.

---

## HW-003 — Parachute deployment via servo on J6

**Status:** current design
**Decided:** 2026-08-14

Deployment uses a standard hobby servo on **J6**, driven by `pins::DEPLOY_SERVO`
(Arduino pin 18).

J6 is a proper servo port and needs no modification: pin 1 (signal) → R29
(220 Ω) → Teensy 18, pin 2 → +6 V buck rail, pin 3 → GND. Pin 18 is
hardware-PWM capable, so `PWMServo` works.

Rejected alternatives on J9 ("Aux Ports"), for the record:

| J9 pin | Signal | Arduino pin | Hardware PWM | Why not |
|---|---|---|---|---|
| 4 | `RX_GPS` | 1 | yes | GPS UART (Serial1) |
| 6 | `TX_GPS` | 0 | yes | GPS UART (Serial1) |
| 3 | `SCL` | 16 | **no** | not a PWM pin on Teensy 4.1 |
| 5 | `SDA` | 17 | **no** | not a PWM pin on Teensy 4.1 |

J9 also supplies only +3.3 V — no servo-grade rail — so a servo there would
need power jumpered from J3 or the 6 V rail. J6 avoids all of this.

**J7 (`SERVO_2`, Arduino 19) remains free** for the second deployment event or
TVC. If both J6 and J7 are later committed to a TVC gimbal, deployment has to
move to J9 SDA/SCL with the `Servo` library (not `PWMServo`, which requires a
real PWM pin) plus a separate power run.

The servo rail is the +6 V buck, which is battery-only — deployment cannot be
exercised on USB power. `TestDeployServo()` is in `SUITE_BATTERY` for that
reason and checks for 6 V droop under load.
