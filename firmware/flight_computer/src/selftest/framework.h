#pragma once

#include <Arduino.h>

namespace selftest {

enum class Verdict : uint8_t { PASS, FAIL, SKIP, INFO };

// Suites a test belongs to (bitmask). USB = runnable on USB power alone;
// BATTERY = requires the main battery on J2; PYRO = guarded pyro menu only.
enum Suite : uint8_t {
  SUITE_USB = 1 << 0,
  SUITE_BATTERY = 1 << 1,
  SUITE_PYRO = 1 << 2,
};

// AUTO = fully automated; CONFIRM = needs a human y/n over serial;
// MANUAL = instructions printed, operator performs/records the step.
enum class Kind : uint8_t { AUTO, CONFIRM, MANUAL };

struct TestResult {
  Verdict verdict;
  char detail[96];
};

struct TestCase {
  const char* id;    // short slug, e.g. "imu-whoami"
  const char* name;  // human-readable, e.g. "LSM6DSR WHO_AM_I (SPI)"
  uint8_t suites;    // Suite bitmask
  Kind kind;
  TestResult (*run)();
};

// Registry — one explicit ordered array (rails before sensors, pyro last).
extern const TestCase kTests[];
extern const size_t kTestCount;

// Result constructors
TestResult Pass(const char* fmt, ...);
TestResult Fail(const char* fmt, ...);
TestResult Skip(const char* fmt, ...);
TestResult Info(const char* fmt, ...);

// Blocking serial helpers
bool PromptYesNo(const char* question);
// Asks "Is <peripheral> attached?" — false means the caller should SKIP.
bool PromptAttached(const char* peripheral);
// Requires the operator to type `token` exactly (line-based); false on timeout
// or mismatch. Used to gate pyro actions.
bool PromptExact(const char* token, uint32_t timeout_ms);
// Waits for any key press within timeout; true if a key arrived (used for
// abort-on-any-key countdowns).
bool WaitAnyKey(uint32_t timeout_ms);
void FlushInput();

// Averaged analogRead -> volts at the divider output, scaled to rail volts.
float ReadRailVolts(uint8_t pin, float scale);

// Runner / menu
void PrintMenu();
void ListTests();
void RunSuite(uint8_t suite_mask, bool automated_only = false);
void RunSingle(size_t index);
void PrintSummary();

}  // namespace selftest
