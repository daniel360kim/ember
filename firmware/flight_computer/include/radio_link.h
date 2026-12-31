// What both ends of the NRF24 link have to agree on: the flight computer
// (src/comms/rf24_transport.h) and the ground radio (firmware/ground_radio).
// After a change here, flash both. 1 Mbps, dynamic payloads and ACK payloads
// are set where each end starts its radio.

#pragma once

#include <cstdint>

namespace radio_link {

inline constexpr uint8_t kChannel = 76;
inline constexpr uint64_t kAddress = 0xE1E1E1E1E1ULL;

}  // namespace radio_link
