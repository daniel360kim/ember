#include <SdFat.h>

#include <algorithm>
#include <cstring>

#include "tests.h"

namespace selftest {

namespace {

// Teensy 4.1's onboard microSD slot is wired to dedicated SDIO pads on the
// module itself (not exposed in include/pins.h) — SdFat talks to it via
// SdioConfig(FIFO_SDIO), the 4-bit SDIO mode, for max throughput.
SdFs g_sd;
FsFile g_file;
bool g_sd_ready = false;

constexpr const char* kTestFile = "emberfc_bench.bin";
constexpr size_t kChunkSize = 8192;
constexpr uint32_t kTestSizeBytes = 4 * 1024 * 1024;  // 4 MB
constexpr float kMinThroughputMBs = 1.0f;             // floor, not a target

uint8_t g_write_buf[kChunkSize];

// Deterministic xorshift32 fill so the read-back pass can regenerate the
// expected bytes chunk-by-chunk instead of holding the whole file in RAM.
uint32_t XorShift32(uint32_t& state) {
  state ^= state << 13;
  state ^= state >> 17;
  state ^= state << 5;
  return state;
}

void FillChunk(uint8_t* buf, size_t len, uint32_t seed) {
  uint32_t state = seed;
  for (size_t i = 0; i < len; i += 4) {
    const uint32_t word = XorShift32(state);
    memcpy(buf + i, &word, std::min<size_t>(4, len - i));
  }
}

bool EnsureSd() {
  if (!g_sd_ready) {
    g_sd_ready = g_sd.begin(SdioConfig(FIFO_SDIO));
  }
  return g_sd_ready;
}

}  // namespace

TestResult TestSdInit() {
  if (!EnsureSd()) {
    return Fail("SdFs::begin(FIFO_SDIO) failed — check card seated in Teensy slot");
  }
  const uint32_t sectors = g_sd.card()->sectorCount();
  if (sectors == 0) {
    return Fail("card responded but reports 0 sectors");
  }
  const float gb = (sectors * 512.0f) / 1e9f;
  return Pass("card init ok, %.2f GB", gb);
}

TestResult TestSdWriteSpeed() {
  if (!EnsureSd()) {
    return Fail("card not initialized (run sd-init first)");
  }
  g_sd.remove(kTestFile);
  if (!g_file.open(kTestFile, O_RDWR | O_CREAT | O_TRUNC)) {
    return Fail("open '%s' for write failed", kTestFile);
  }
  uint32_t seed = 0xC0FFEE;
  uint32_t written = 0;
  const uint32_t start_ms = millis();
  while (written < kTestSizeBytes) {
    FillChunk(g_write_buf, kChunkSize, seed++);
    if (g_file.write(g_write_buf, kChunkSize) != static_cast<int>(kChunkSize)) {
      g_file.close();
      return Fail("short write at %lu bytes", static_cast<unsigned long>(written));
    }
    written += kChunkSize;
  }
  g_file.sync();
  const uint32_t elapsed_ms = millis() - start_ms;
  g_file.close();
  if (elapsed_ms == 0) {
    return Fail("elapsed time reported as 0 ms — clock issue?");
  }
  const float mb_s = (written / 1048576.0f) / (elapsed_ms / 1000.0f);
  if (mb_s < kMinThroughputMBs) {
    return Fail("write %.2f MB/s (want >=%.1f) — %lu KB in %lu ms",
                mb_s,
                kMinThroughputMBs,
                static_cast<unsigned long>(written / 1024),
                static_cast<unsigned long>(elapsed_ms));
  }
  return Pass("write %.2f MB/s (%lu KB in %lu ms)",
              mb_s,
              static_cast<unsigned long>(written / 1024),
              static_cast<unsigned long>(elapsed_ms));
}

TestResult TestSdReadSpeed() {
  if (!EnsureSd()) {
    return Fail("card not initialized (run sd-init first)");
  }
  if (!g_file.open(kTestFile, O_RDONLY)) {
    return Fail("open '%s' for read failed — run sd-write first", kTestFile);
  }
  const uint32_t file_size = g_file.fileSize();
  uint8_t read_buf[kChunkSize];
  uint32_t seed = 0xC0FFEE;
  uint32_t read_bytes = 0;
  uint32_t mismatched_chunks = 0;
  const uint32_t start_ms = millis();
  while (read_bytes < file_size) {
    if (g_file.read(read_buf, kChunkSize) != static_cast<int>(kChunkSize)) {
      g_file.close();
      return Fail("short read at %lu bytes", static_cast<unsigned long>(read_bytes));
    }
    FillChunk(g_write_buf, kChunkSize, seed++);
    if (memcmp(read_buf, g_write_buf, kChunkSize) != 0) {
      mismatched_chunks++;
    }
    read_bytes += kChunkSize;
  }
  const uint32_t elapsed_ms = millis() - start_ms;
  g_file.close();
  g_sd.remove(kTestFile);
  if (mismatched_chunks > 0) {
    return Fail("data mismatch in %lu/%lu chunks — write/read not reliable",
                static_cast<unsigned long>(mismatched_chunks),
                static_cast<unsigned long>(read_bytes / kChunkSize));
  }
  if (elapsed_ms == 0) {
    return Fail("elapsed time reported as 0 ms — clock issue?");
  }
  const float mb_s = (read_bytes / 1048576.0f) / (elapsed_ms / 1000.0f);
  if (mb_s < kMinThroughputMBs) {
    return Fail("read %.2f MB/s (want >=%.1f), data verified ok", mb_s, kMinThroughputMBs);
  }
  return Pass("read %.2f MB/s, %lu bytes verified ok",
              mb_s,
              static_cast<unsigned long>(read_bytes));
}

}  // namespace selftest
