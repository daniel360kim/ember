// CRC-16/CCITT-FALSE: poly 0x1021, init 0xFFFF, no reflection, no xorout.
// Check value: crc16("123456789") == 0x29B1.
// Pure — no Arduino.h (compiled by the native test env).

#pragma once

#include <cstddef>
#include <cstdint>

namespace proto {

uint16_t Crc16(const uint8_t* data, size_t len, uint16_t crc = 0xFFFF);

}  // namespace proto
