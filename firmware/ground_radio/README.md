# Ground radio

The MotorStand PCB with an nRF24L01 module, between the ground station on USB and the radio of the flight computer. It passes
frames on unchanged in both directions; the format is in `ground_station/docs/protocol.md`.

**USB power only.** The board was made for a motor test stand and has an igniter output (P+ and P−). The firmware keeps it
switched off, but nobody has checked the output with a battery on the board. Leave the battery, P+ and P− disconnected.

## Wiring

For the board that says "Rev2" on its front. The labels are on its back. Unplug USB first.

| Module | | Label on the board | Net |
| --- | --- | --- | --- |
| 1 | GND | GND, next to +5V | GND |
| 2 | VCC | T+ | +3.3V |
| 3 | CE | T- | THERM, Arduino A5 |
| 4 | CSN | CS | CS_AUX, Arduino 1 |
| 5 | SCK | SCK | SCK |
| 6 | MOSI | MOSI | MOSI |
| 7 | MISO | MISO | MISO |
| 8 | IRQ | open | |

Never connect VCC to +5V. A module with a screwed-on antenna needs the antenna before it gets power.

Put 10 to 100 µF between VCC and GND right at the module, whichever kind it is. Without it, the bench setup lost the link every one
to four minutes: some settings of the module had gone back to their defaults, as after a dip of its supply. The firmware compares the
settings 20 times a second and repairs them. `pio run -e report` builds a version that sends the registers when that happens, as
a frame of type 0x7E under Link in the ground station.

## LED

| | |
| --- | --- |
| red | The module does not answer. Check the wiring |
| blue | The module works, nothing has come from the rocket for a second |
| green | Packets from the rocket arrive |

## Use

1. Plug the board into the computer and switch the rocket on. The LED turns green.
2. In the ground station, connect to "Ground radio". It does so by itself when no flight computer is on USB.

The flight computer always sends on both USB and radio, so nothing has to be switched over.

## Upload

```sh
cd firmware/ground_radio
pio test -e native
pio run
```

Press reset twice quickly; the drive METROBOOT appears. Copy the firmware to it as a UF2 file:

```sh
python3 make_uf2.py .pio/build/ground_radio/firmware.bin /Volumes/METROBOOT/firmware.uf2
```

`pio run -t upload` uses bossac, which lost bytes on the way on a Mac (its verification failed). The bootloader survives that:
press reset twice and use the drive.
