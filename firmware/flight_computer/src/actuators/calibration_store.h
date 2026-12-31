// Keeps the servo calibrations and the kind of mount in the Teensy's EEPROM,
// which the core emulates near the end of the program flash. Nothing else uses
// the EEPROM.

#pragma once

#include <cstdint>

#include "calibration.h"

namespace actuators {

// Read the calibration in `slot` (CalSlot), and the mount. Return false and
// leave `cal` or `mount`, which should hold the defaults, untouched if no valid
// one is stored.
bool LoadCal(uint8_t slot, ServoCal* cal);
bool LoadMount(Mount* mount);

// Write the calibration in `slot`, and the mount, and return whether it reads
// back the same.
//
// Blocks loop(), with interrupts off for most of the time: around ten
// milliseconds as a rule, up to about half a second if a flash sector has to
// be erased first. On the ground only. The servos keep their pulses, which the
// timers make without the CPU.
bool StoreCal(uint8_t slot, const ServoCal& cal);
bool StoreMount(const Mount& mount);

}  // namespace actuators
