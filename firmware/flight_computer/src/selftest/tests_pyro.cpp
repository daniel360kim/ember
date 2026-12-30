// Pyro channel tests. Read .claude/docs/safety.md before editing.
//
// DISABLED ON REV 1 HARDWARE (pins::PYRO_PRESENT == false). Every FET on the
// board has swapped gate/source/drain — see .claude/docs/hardware-defects.md
// HW-001. Q3/Q5 are consequently stuck on, so any ARM_x assertion sinks
// ~30 mA into a Teensy pin, and FIRE_x sinks ~26 mA through a body diode.
// The channels cannot fire; the exposure is MCU pin damage.
//
// Both entry points below bail out before touching ARM or FIRE. PyroSafe() is
// intentionally NOT gated — holding all four lines low is what makes it safe
// to leave the pyro parts populated.
//
// Invariants enforced here:
//  - digitalWrite(FIRE_n, HIGH) appears in exactly one routine (FireChannel),
//    reachable only through the guarded [p] menu with typed confirmations.
//  - FIRE is re-asserted LOW immediately before every ARM write (not cached).
//  - Every exit path — abort, timeout, failed continuity — goes through
//    PyroSafe(), which forces FIRE then ARM low on both channels.
//  - Channels are handled one at a time; there is no "arm both" path.

#include "pins.h"
#include "tests.h"

namespace selftest {

namespace {

struct Channel {
  const char* name;
  uint8_t arm, fire, cont;
  const char* fire_token;
};

constexpr Channel kChannels[] = {
    {"pyro 1 (J4)", pins::ARM_1, pins::FIRE_1, pins::CONT_1, "FIRE 1"},
    {"pyro 2 (J5)", pins::ARM_2, pins::FIRE_2, pins::CONT_2, "FIRE 2"},
};

// CONT_n divider: with the 8.4V pyro battery and a continuous load, expect a
// few volts at the pin's rail-referred reading; ~0 V means no continuity.
constexpr float kContNoneMax = 0.3f;     // volts at ADC pin considered "no continuity"
constexpr float kContPresentMin = 1.0f;  // volts at ADC pin considered "continuity"

float ReadContVolts(uint8_t pin) {
  return analogRead(pin) * (3.3f / 4095.0f);
}

}  // namespace

void PyroSafe() {
  // FIRE low first, then ARM, both channels, unconditionally.
  digitalWrite(pins::FIRE_1, LOW);
  digitalWrite(pins::FIRE_2, LOW);
  digitalWrite(pins::ARM_1, LOW);
  digitalWrite(pins::ARM_2, LOW);
}

// Level 1 — automated, expects NO pyro battery connected. FIRE is never
// driven high anywhere in this function.
TestResult TestPyroLogicLevel() {
  PyroSafe();
  if (!pins::PYRO_PRESENT) {
    // Bail out BEFORE the ARM assertion below. On rev 1 that write costs
    // ~30 mA on a Teensy pin, and the test would still report PASS: with no
    // igniter attached the idle and armed CONT readings are now identical,
    // because ARM no longer moves PYRO+. See hardware-defects.md HW-002.
    return Skip("pyro disabled (rev 1 FET pinout defect) — deployment is the servo on J9 TX");
  }
  for (const Channel& ch : kChannels) {
    const float cont_idle = ReadContVolts(ch.cont);
    if (cont_idle > kContNoneMax) {
      PyroSafe();
      return Fail("%s CONT %.2f V while disarmed — pyro battery connected? Use [p] menu instead",
                  ch.name,
                  cont_idle);
    }
    // Re-assert FIRE low immediately before the ARM write (safety.md: never cached).
    digitalWrite(ch.fire, LOW);
    digitalWrite(ch.arm, HIGH);
    delay(200);
    const float cont_armed = ReadContVolts(ch.cont);
    digitalWrite(ch.arm, LOW);
    if (cont_armed > kContNoneMax) {
      PyroSafe();
      return Fail(
          "%s CONT %.2f V when armed with no pyro battery — phantom voltage", ch.name, cont_armed);
    }
  }
  PyroSafe();
  return Pass("both channels: CONT ~0 V idle and armed, FIRE never driven");
}

namespace {

// Level 2 helpers — only reachable from PyroMenu() after the typed gate.

void ContinuityCheck(const Channel& ch) {
  Serial.printf("Continuity check %s: arming for 300 ms (FIRE stays low)...\n", ch.name);
  digitalWrite(ch.fire, LOW);  // re-assert immediately before ARM
  digitalWrite(ch.arm, HIGH);
  delay(300);
  const float cont = ReadContVolts(ch.cont);
  PyroSafe();
  Serial.printf("  CONT = %.2f V -> %s\n",
                cont,
                cont >= kContPresentMin ? "CONTINUITY (load present)" : "no continuity");
}

// The single routine allowed to drive FIRE high.
void FireChannel(const Channel& ch) {
  Serial.printf("\n*** FIRE TEST %s — test load only, area clear. ***\n", ch.name);
  if (!PromptExact(ch.fire_token, 15000)) {
    Serial.println("aborted (token)");
    PyroSafe();
    return;
  }
  Serial.println("Firing in 5 s — press any key to ABORT");
  for (int i = 5; i > 0; --i) {
    Serial.printf("  %d...\n", i);
    if (WaitAnyKey(1000)) {
      Serial.println("ABORTED");
      PyroSafe();
      return;
    }
  }
  // Arm, re-verify continuity immediately before firing (not cached).
  digitalWrite(ch.fire, LOW);
  digitalWrite(ch.arm, HIGH);
  delay(100);
  const float cont_before = ReadContVolts(ch.cont);
  if (cont_before < kContPresentMin) {
    PyroSafe();
    Serial.printf("no continuity (%.2f V) — NOT firing\n", cont_before);
    return;
  }
  digitalWrite(ch.fire, HIGH);
  delay(1000);
  digitalWrite(ch.fire, LOW);
  const float cont_after = ReadContVolts(ch.cont);
  PyroSafe();
  Serial.printf(
      "fired: CONT before %.2f V, after %.2f V (%s)\n",
      cont_before,
      cont_after,
      cont_after < kContPresentMin ? "load opened — e-match burned" : "load still closed");
}

}  // namespace

void PyroMenu() {
  PyroSafe();
  Serial.println("\n=== PYRO MENU (guarded) ===");
  if (!pins::PYRO_PRESENT) {
    // Refuse before the typed gate — there is no operator confirmation that
    // makes this safe on rev 1 hardware. ContinuityCheck() and FireChannel()
    // are unreachable from here as a result.
    Serial.println("PYRO DISABLED on this board (rev 1 FET pinout defect).");
    Serial.println("  ARM_x would sink ~30 mA and FIRE_x ~26 mA into Teensy pins.");
    Serial.println("  The channels cannot fire; the risk is MCU pin damage.");
    Serial.println("  Deployment is the servo on J9 TX. See .claude/docs/hardware-defects.md");
    PyroSafe();
    return;
  }
  Serial.println("Preconditions per .claude/docs/safety.md:");
  if (!PromptExact("PYRO ENABLE", 30000)) {
    Serial.println("pyro menu not enabled");
    PyroSafe();
    return;
  }
  if (!PromptYesNo("NO live charges connected (test load / spare e-match only)?") ||
      !PromptYesNo("Pyro battery + load are in a safe enclosure?") ||
      !PromptYesNo("Area clear of people and flammables?")) {
    Serial.println("preconditions not met — exiting pyro menu");
    PyroSafe();
    return;
  }
  while (true) {
    PyroSafe();
    Serial.println("\n [c1]/[c2] continuity check   [f1]/[f2] fire into test load   [q] quit");
    Serial.print("pyro> ");
    FlushInput();
    char cmd[8] = {0};
    size_t len = 0;
    while (true) {
      if (!Serial.available()) {
        continue;
      }
      const char c = Serial.read();
      if (c == '\r' || c == '\n') {
        if (len > 0) {
          break;
        }
        continue;
      }
      if (len < sizeof(cmd) - 1) {
        cmd[len++] = c;
        Serial.print(c);
      }
    }
    Serial.println();
    if (strcmp(cmd, "q") == 0) {
      break;
    } else if (strcmp(cmd, "c1") == 0) {
      ContinuityCheck(kChannels[0]);
    } else if (strcmp(cmd, "c2") == 0) {
      ContinuityCheck(kChannels[1]);
    } else if (strcmp(cmd, "f1") == 0) {
      FireChannel(kChannels[0]);
    } else if (strcmp(cmd, "f2") == 0) {
      FireChannel(kChannels[1]);
    } else {
      Serial.println("unknown command");
    }
  }
  PyroSafe();
  Serial.println("pyro menu closed — channels disarmed");
}

}  // namespace selftest
