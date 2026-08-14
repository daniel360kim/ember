#include "framework.h"

#include <cstdarg>
#include <cstdio>

#include "pins.h"

namespace selftest {

namespace {

struct Recorded {
  bool has_run = false;
  TestResult result{Verdict::SKIP, "not run"};
};

// Sized generously; actual count is kTestCount (asserted at runtime in setup).
constexpr size_t kMaxTests = 64;
Recorded g_records[kMaxTests];

TestResult MakeResult(Verdict v, const char* fmt, va_list args) {
  TestResult r;
  r.verdict = v;
  vsnprintf(r.detail, sizeof(r.detail), fmt, args);
  return r;
}

const char* VerdictName(Verdict v) {
  switch (v) {
    case Verdict::PASS:
      return "PASS";
    case Verdict::FAIL:
      return "FAIL";
    case Verdict::SKIP:
      return "SKIP";
    case Verdict::INFO:
      return "INFO";
  }
  return "?";
}

void PrintResultLine(size_t index, const TestResult& r) {
  Serial.printf("[%2u/%2u] %s  %-16s %s\n",
                static_cast<unsigned>(index + 1),
                static_cast<unsigned>(kTestCount),
                VerdictName(r.verdict),
                kTests[index].id,
                r.detail);
}

}  // namespace

TestResult Pass(const char* fmt, ...) {
  va_list args;
  va_start(args, fmt);
  TestResult r = MakeResult(Verdict::PASS, fmt, args);
  va_end(args);
  return r;
}

TestResult Fail(const char* fmt, ...) {
  va_list args;
  va_start(args, fmt);
  TestResult r = MakeResult(Verdict::FAIL, fmt, args);
  va_end(args);
  return r;
}

TestResult Skip(const char* fmt, ...) {
  va_list args;
  va_start(args, fmt);
  TestResult r = MakeResult(Verdict::SKIP, fmt, args);
  va_end(args);
  return r;
}

TestResult Info(const char* fmt, ...) {
  va_list args;
  va_start(args, fmt);
  TestResult r = MakeResult(Verdict::INFO, fmt, args);
  va_end(args);
  return r;
}

void FlushInput() {
  while (Serial.available()) {
    Serial.read();
  }
}

bool PromptYesNo(const char* question) {
  FlushInput();
  Serial.printf("%s [y/n]: ", question);
  while (true) {
    if (Serial.available()) {
      char c = Serial.read();
      if (c == 'y' || c == 'Y') {
        Serial.println("y");
        return true;
      }
      if (c == 'n' || c == 'N') {
        Serial.println("n");
        return false;
      }
    }
  }
}

bool PromptAttached(const char* peripheral) {
  char q[64];
  snprintf(q, sizeof(q), "Is the %s attached?", peripheral);
  return PromptYesNo(q);
}

bool PromptExact(const char* token, uint32_t timeout_ms) {
  FlushInput();
  Serial.printf("Type exactly '%s' to continue (or wait %lus to abort): ",
                token,
                static_cast<unsigned long>(timeout_ms / 1000));
  char buf[32] = {0};
  size_t len = 0;
  uint32_t start = millis();
  while (millis() - start < timeout_ms) {
    if (!Serial.available()) {
      continue;
    }
    char c = Serial.read();
    if (c == '\r' || c == '\n') {
      if (len == 0) {
        continue;  // ignore stray line endings
      }
      Serial.println();
      return strcmp(buf, token) == 0;
    }
    if (len < sizeof(buf) - 1) {
      buf[len++] = c;
      buf[len] = '\0';
      Serial.print(c);
    }
  }
  Serial.println("\ntimed out");
  return false;
}

bool WaitAnyKey(uint32_t timeout_ms) {
  FlushInput();
  uint32_t start = millis();
  while (millis() - start < timeout_ms) {
    if (Serial.available()) {
      FlushInput();
      return true;
    }
  }
  return false;
}

float ReadRailVolts(uint8_t pin, float scale) {
  // 12-bit ADC, 3.3V reference; analogReadAveraging(16) set in setup().
  const float adc_volts = analogRead(pin) * (3.3f / 4095.0f);
  return adc_volts * scale;
}

void PrintMenu() {
  Serial.println();
  Serial.println("=== EMBER FC SELF-TEST (env:selftest) ===");
  Serial.println(" [u] Run USB suite      (no battery required)");
  Serial.println(" [b] Run BATTERY suite  (battery on J2 required)");
  Serial.println(" [a] Run automated-only USB tests (no prompts)");
  Serial.println(" [l] List tests          [1..N] run single test");
  Serial.println(" [p] Pyro menu (guarded — read safety.md first)");
  Serial.println(" [s] Print summary");
  Serial.print("> ");
}

void ListTests() {
  for (size_t i = 0; i < kTestCount; ++i) {
    const TestCase& t = kTests[i];
    const char* kind =
        t.kind == Kind::AUTO ? "auto" : (t.kind == Kind::CONFIRM ? "confirm" : "manual");
    Serial.printf(" %2u. %-16s %-40s [%s%s%s] (%s)\n",
                  static_cast<unsigned>(i + 1),
                  t.id,
                  t.name,
                  (t.suites & SUITE_USB) ? "U" : "",
                  (t.suites & SUITE_BATTERY) ? "B" : "",
                  (t.suites & SUITE_PYRO) ? "P" : "",
                  kind);
  }
}

void RunSingle(size_t index) {
  if (index >= kTestCount) {
    Serial.println("no such test");
    return;
  }
  const TestCase& t = kTests[index];
  Serial.printf("--- %s: %s\n", t.id, t.name);
  TestResult r = t.run();
  g_records[index].has_run = true;
  g_records[index].result = r;
  PrintResultLine(index, r);
}

void RunSuite(uint8_t suite_mask, bool automated_only) {
  size_t ran = 0;
  for (size_t i = 0; i < kTestCount; ++i) {
    const TestCase& t = kTests[i];
    if (!(t.suites & suite_mask)) {
      continue;
    }
    if (automated_only && t.kind != Kind::AUTO) {
      continue;
    }
    Serial.printf("--- %s: %s\n", t.id, t.name);
    TestResult r = t.run();
    g_records[i].has_run = true;
    g_records[i].result = r;
    PrintResultLine(i, r);
    ++ran;
  }
  if (ran == 0) {
    Serial.println("no tests matched");
  } else {
    PrintSummary();
  }
}

void PrintSummary() {
  size_t n_pass = 0, n_fail = 0, n_skip = 0, n_info = 0, n_notrun = 0;
  Serial.println();
  Serial.println("=== SUMMARY (paste into TESTING.md) ===");
  for (size_t i = 0; i < kTestCount; ++i) {
    if (!g_records[i].has_run) {
      ++n_notrun;
      continue;
    }
    const TestResult& r = g_records[i].result;
    PrintResultLine(i, r);
    switch (r.verdict) {
      case Verdict::PASS:
        ++n_pass;
        break;
      case Verdict::FAIL:
        ++n_fail;
        break;
      case Verdict::SKIP:
        ++n_skip;
        break;
      case Verdict::INFO:
        ++n_info;
        break;
    }
  }
  Serial.printf("PASS %u / FAIL %u / SKIP %u / INFO %u / not run %u\n",
                static_cast<unsigned>(n_pass),
                static_cast<unsigned>(n_fail),
                static_cast<unsigned>(n_skip),
                static_cast<unsigned>(n_info),
                static_cast<unsigned>(n_notrun));
}

}  // namespace selftest
