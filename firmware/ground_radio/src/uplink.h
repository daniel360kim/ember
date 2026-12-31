// Commands on their way from USB to the flight computer. Pure, no Arduino.h.
//
// The flight computer only ever sends; a command travels in the ACK payload of
// one of its packets. Three things follow from that:
//
// - A command waits here until the next packet. If none comes, it must not wait
//   for ever: an ARM or DEPLOY TEST that arrives when the rocket is switched on
//   a minute later would be a surprise. After kLifetimeMs it is thrown away.
//   The ground station asks again after 600 ms, so it never overlaps with that.
// - The flight computer keeps one received command at a time and looks at it
//   once per pass of its loop, but sends two or three packets in one pass. So
//   there is a pause after each command, or the next would overwrite it.
// - DISARM goes first, and what was waiting is thrown away.

#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

#include "crc16.h"
#include "protocol.h"

namespace ground {

struct RawFrame {
  uint8_t bytes[proto::MAX_FRAME];
  uint8_t size = 0;

  proto::MsgType type() const {
    return static_cast<proto::MsgType>(bytes[3]);
  }
};

// Cuts whole frames with a good CRC out of the bytes from USB. Unlike
// proto::FrameParser it takes every protocol version: which ones are understood
// is between the ground station and the flight computer.
class FrameCutter {
public:
  // True when frame() has just become complete. It stays valid until the next call.
  bool Feed(uint8_t byte) {
    if (done_)
      Drop(frame_.size), done_ = false;
    frame_.bytes[frame_.size++] = byte;
    while (frame_.size > 0) {
      const uint8_t n = frame_.size;
      const uint8_t* b = frame_.bytes;
      if (b[0] != proto::SYNC0 || (n > 1 && b[1] != proto::SYNC1) || (n > 2 && b[2] > proto::MAX_PAYLOAD)) {
        Drop(1);
        continue;
      }
      if (n < 3 || n < b[2] + proto::FRAME_OVERHEAD)
        return false;
      const uint16_t crc = static_cast<uint16_t>(b[n - 2] | (b[n - 1] << 8));
      if (proto::Crc16(b + 2, n - 4u) == crc)
        return done_ = true;
      Drop(1);  // the start of a real frame may be among the rest
    }
    return false;
  }

  const RawFrame& frame() const {
    return frame_;
  }
  void Reset() {
    frame_.size = 0;
    done_ = false;
  }

private:
  void Drop(uint8_t n) {
    frame_.size = static_cast<uint8_t>(frame_.size - n);
    memmove(frame_.bytes, frame_.bytes + n, frame_.size);
  }

  RawFrame frame_;
  bool done_ = false;
};

// What the queue needs of the radio.
class AckPayloads {
public:
  virtual ~AckPayloads() = default;
  virtual void Load(const uint8_t* frame, uint8_t size) = 0;
  virtual bool Empty() = 0;  // what was loaded has reached the flight computer
  virtual void Clear() = 0;
};

class Uplink {
public:
  static constexpr uint32_t kLifetimeMs = 500;
  static constexpr uint32_t kPauseMs = 10;
  static constexpr size_t kDepth = 8;

  explicit Uplink(AckPayloads& radio) : radio_(radio) {}

  void Push(const RawFrame& frame, uint32_t now) {
    if (frame.type() == proto::MsgType::kCmdDisarm)
      Clear();
    if (count_ == kDepth)
      return;  // the ground station gets no answer and asks again
    Entry& e = queue_[(head_ + count_++) % kDepth];
    e.frame = frame;
    e.since = now;
  }

  void Poll(uint32_t now) {
    if (loaded_) {
      if (radio_.Empty()) {
        Pop();
        paused_ = true;
        pause_since_ = now;
      } else if (now - queue_[head_].since >= kLifetimeMs) {
        radio_.Clear();
        Pop();
      }
    }
    if (loaded_)
      return;
    while (count_ > 0 && now - queue_[head_].since >= kLifetimeMs)
      Pop();
    if (paused_ && now - pause_since_ < kPauseMs)
      return;
    paused_ = false;
    if (count_ > 0) {
      radio_.Load(queue_[head_].frame.bytes, queue_[head_].frame.size);
      loaded_ = true;
    }
  }

  void Clear() {
    if (loaded_)
      radio_.Clear();
    loaded_ = false;
    count_ = 0;
  }

private:
  struct Entry {
    RawFrame frame;
    uint32_t since = 0;
  };

  void Pop() {
    head_ = (head_ + 1) % kDepth;
    --count_;
    loaded_ = false;
  }

  AckPayloads& radio_;
  Entry queue_[kDepth];
  size_t head_ = 0, count_ = 0;
  bool loaded_ = false;  // the first of the queue is in the radio
  bool paused_ = false;
  uint32_t pause_since_ = 0;
};

}  // namespace ground
