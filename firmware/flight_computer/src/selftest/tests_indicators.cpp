#include "pins.h"
#include "tests.h"

namespace selftest {

namespace {

// Asks the operator which color they see; returns 'r'/'g'/'b'/'o' (off/other).
char PromptColor() {
  FlushInput();
  Serial.print("Which color do you see? [r/g/b/o=off or other]: ");
  while (true) {
    if (!Serial.available()) {
      continue;
    }
    const char c = tolower(Serial.read());
    if (c == 'r' || c == 'g' || c == 'b' || c == 'o') {
      Serial.println(c);
      return c;
    }
  }
}

}  // namespace

TestResult TestRgbLed() {
  // Walk all three channels regardless of mismatches so a wrong die order is
  // fully mapped in one pass (generic 5050 RGB parts often don't match the
  // schematic symbol's pin order).
  struct Step {
    char expect;
    uint8_t pin;
    const char* name;
  };
  static constexpr Step kSteps[] = {
      {'r', pins::LED_R, "LED_R"},
      {'g', pins::LED_G, "LED_G"},
      {'b', pins::LED_B, "LED_B"},
  };
  char observed[3];
  for (size_t i = 0; i < 3; ++i) {
    digitalWrite(kSteps[i].pin, HIGH);
    Serial.printf("Driving %s (expect %c)...\n", kSteps[i].name, kSteps[i].expect);
    observed[i] = PromptColor();
    digitalWrite(kSteps[i].pin, LOW);
  }
  digitalWrite(pins::LED_R, HIGH);
  digitalWrite(pins::LED_G, HIGH);
  digitalWrite(pins::LED_B, HIGH);
  const bool white_ok = PromptYesNo("All on — is the LED white-ish?");
  digitalWrite(pins::LED_R, LOW);
  digitalWrite(pins::LED_G, LOW);
  digitalWrite(pins::LED_B, LOW);
  if (observed[0] == 'r' && observed[1] == 'g' && observed[2] == 'b' && white_ok) {
    return Pass("R/G/B/white confirmed");
  }
  return Fail("observed LED_R->%c LED_G->%c LED_B->%c white=%d — fix pins.h mapping",
              observed[0],
              observed[1],
              observed[2],
              white_ok);
}

TestResult TestSignalLeds() {
  Serial.println("Blinking signal LEDs (D8/D9) at 2 Hz for 4 s...");
  for (int i = 0; i < 8; ++i) {
    digitalWrite(pins::LED_SIGNAL, !digitalRead(pins::LED_SIGNAL));
    delay(250);
  }
  digitalWrite(pins::LED_SIGNAL, LOW);
  if (PromptYesNo("Did both signal LEDs blink?")) {
    return Pass("confirmed");
  }
  return Fail("not confirmed");
}

TestResult TestBuzzer() {
  Serial.println("Buzzer sweep 1-4 kHz...");
  for (uint32_t f = 1000; f <= 4000; f += 500) {
    tone(pins::BUZZER, f);
    delay(250);
  }
  noTone(pins::BUZZER);
  if (PromptYesNo("Did you hear the buzzer sweep?")) {
    return Pass("confirmed");
  }
  return Fail("not confirmed");
}

}  // namespace selftest
