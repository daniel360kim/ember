#pragma once

#include <Arduino.h>

// Arduino pin numbers of the board adafruit_metro_m0 for the MotorStand PCB,
// "Rev2" on the silkscreen. From the nets of main_board.kicad_pcb; the PDF of
// the schematic next to it is of rev 1 and has other pins.
namespace pins {

// nRF24L01 module, on headers that the motor stand used for something else.
// MOSI, MISO and SCK are the default SPI of the board (header J10).
static constexpr uint8_t NRF_CSN = 1;   // PA10, J10 "CS"
static constexpr uint8_t NRF_CE = A5;   // PB02, J7 "T-", 10k to GND on the board

// Other chips on the same SPI bus. Deselected, or they talk over the radio.
static constexpr uint8_t CS_ADC = 0;    // PA11
static constexpr uint8_t CS_SD = 2;     // PA14
static constexpr uint8_t CS_ETH = A3;   // PA04

// Switches the igniter output J11 on when high. This firmware never does.
static constexpr uint8_t IGNITER_EN = 9;  // PA07

// Status LED, on when high
static constexpr uint8_t LED_R = 11;  // PA16
static constexpr uint8_t LED_G = 13;  // PA17
static constexpr uint8_t LED_B = 10;  // PA18

// Left alone, as inputs: servo (6), buzzer (7), and SCL/SDA. A relay for the
// igniter hung on SCL and fires when that is LOW; its pull-up keeps it off.

}  // namespace pins
