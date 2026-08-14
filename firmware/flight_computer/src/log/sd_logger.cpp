#include "sd_logger.h"

namespace logging {

bool SdLogger::Begin() {
  card_ok_ = sd_.begin(SdioConfig(FIFO_SDIO));
  return card_ok_;
}

bool SdLogger::StartLogging(uint32_t preallocate) {
  if (!card_ok_ || logging_)
    return logging_;

  char name[16];
  for (int i = 0; i < 1000; ++i) {
    snprintf(name, sizeof(name), "flight%03d.bin", i);
    if (!sd_.exists(name))
      break;
  }
  if (!file_.open(name, O_RDWR | O_CREAT | O_EXCL))
    return false;
  if (!file_.preAllocate(preallocate)) {
    // Fragmented/full card: fall back to non-contiguous (higher latency risk).
  }
  head_ = tail_ = 0;
  bytes_written_ = 0;
  dropped_ = 0;
  logging_ = true;
  return true;
}

void SdLogger::StopLogging() {
  if (!logging_)
    return;
  // Drain whatever the ring still holds, then shrink and sync.
  while (RingUsed() > 0) {
    const size_t used = RingUsed();
    const size_t n = min(used, kRingSize - (tail_ & (kRingSize - 1)));
    file_.write(&ring_[tail_ & (kRingSize - 1)], n);
    tail_ += n;
    bytes_written_ += n;
  }
  file_.truncate(bytes_written_);
  file_.sync();
  file_.close();
  logging_ = false;
}

void SdLogger::WriteRecord(const LogRecord& r) {
  if (!logging_)
    return;
  if (kRingSize - RingUsed() <= sizeof(LogRecord)) {
    ++dropped_;
    return;
  }
  const uint8_t* src = reinterpret_cast<const uint8_t*>(&r);
  for (size_t i = 0; i < sizeof(LogRecord); ++i) {
    ring_[(head_ + i) & (kRingSize - 1)] = src[i];
  }
  head_ += sizeof(LogRecord);
}

uint32_t SdLogger::Poll() {
  if (!logging_)
    return 0;
  const size_t used = RingUsed();
  if (used < 512)
    return 0;

  const size_t chunk = min(used & ~size_t{511}, kWriteChunk);
  const size_t contiguous = kRingSize - (tail_ & (kRingSize - 1));
  const size_t n = min(chunk, contiguous);

  const uint32_t start = micros();
  file_.write(&ring_[tail_ & (kRingSize - 1)], n);
  const uint32_t took = micros() - start;
  tail_ += n;
  bytes_written_ += n;
  return took;
}

}  // namespace logging
