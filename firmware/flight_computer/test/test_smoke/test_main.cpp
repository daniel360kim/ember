// Smoke test proving the native Unity test environment works (pio test -e native).

#include <unity.h>

#include <cstdint>

void setUp() {}
void tearDown() {}

static void test_native_env_sane() {
  TEST_ASSERT_EQUAL_UINT32(4u, sizeof(uint32_t));
  TEST_ASSERT_EQUAL_INT(3, 1 + 2);
}

int main() {
  UNITY_BEGIN();
  RUN_TEST(test_native_env_sane);
  return UNITY_END();
}
