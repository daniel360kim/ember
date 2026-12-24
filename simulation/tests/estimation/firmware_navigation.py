"""The flight computer's own navigation code, compiled for this machine."""

from __future__ import annotations

import ctypes
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np

from ember_sim.deploy.native import self_contained

FIRMWARE = Path(__file__).resolve().parents[3] / "firmware" / "flight_computer" / "src"
COMPILER = shutil.which("g++")

# main.cpp needs the Arduino core. The lines that turn pressure into altitude and climb rate are
# cut out of it and compiled between stand-ins for what they use.
_HARNESS = """
#include <cstdint>
#include "control/attitude_filter.h"
#include "drivers/bmp388_compensate.h"

struct { float pressure_pa, temperature_c, alt_m, vz_mps, ground_pressure_pa; } g_state;
struct { float pressure_pa, temperature_c; } s;
static uint32_t clock_us;
static uint32_t micros() { return clock_us; }
static float s_prev_alt;
static uint32_t s_last_baro_us;

extern "C" {
void* filter_new() { return new ctrl::MahonyFilter(); }
void filter_set(void* f, const float* q) { static_cast<ctrl::MahonyFilter*>(f)->SetQuat(q); }
void filter_run(void* f, int n, const float* gyro, const float* accel, float dt, float* q) {
  auto* filter = static_cast<ctrl::MahonyFilter*>(f);
  for (int i = 0; i < n; ++i) {
    filter->Update(gyro + 3 * i, accel + 3 * i, dt);
    filter->quat(q + 4 * i);
  }
}
void baro_reset(float ground) { g_state = {}; g_state.ground_pressure_pa = ground; s_prev_alt = 0.0f; s_last_baro_us = 0; }
void baro_run(int n, const uint32_t* t_us, const float* pressure, float* out) {
  for (int i = 0; i < n; ++i) {
    clock_us = t_us[i];
    s = {pressure[i], 20.0f};
    @BARO@
    out[2 * i] = g_state.alt_m;
    out[2 * i + 1] = g_state.vz_mps;
  }
}
}
"""


def _as(a, dtype):
    return np.ascontiguousarray(a, dtype)


def _ptr(a: np.ndarray):
    return a.ctypes.data_as(ctypes.POINTER(np.ctypeslib.as_ctypes_type(a.dtype)))


class FirmwareNavigation:
    """Quaternions go in and out scalar-last, like everywhere in the simulator."""

    def __init__(self, folder: Path):
        main = (FIRMWARE / "main.cpp").read_text(encoding="utf-8")
        block = re.search(r"g_state\.pressure_pa = s\.pressure_pa;.*?g_state\.alt_m = alt;", main, re.S)
        assert block, "main.cpp no longer contains the barometer lines that MahonyEstimator reproduces"
        source, library = folder / "navigation.cpp", folder / "navigation.so"
        source.write_text(_HARNESS.replace("@BARO@", block.group(0)), encoding="utf-8")
        parts = [source, FIRMWARE / "control" / "attitude_filter.cpp", FIRMWARE / "drivers" / "bmp388_compensate.cpp"]
        subprocess.run([COMPILER, "-std=c++17", "-O1", "-ffp-contract=off", "-shared", "-fPIC", f"-I{FIRMWARE}", *map(str, parts), "-o", str(library), *self_contained([COMPILER])], check=True)
        self.lib = ctypes.CDLL(str(library))
        self.lib.filter_new.restype = ctypes.c_void_p

    def attitude(self, quat, gyro, accel, dt: float) -> np.ndarray:
        """Attitude (N, 4) after each of N updates of a fresh filter that starts at ``quat``."""
        f = ctypes.c_void_p(self.lib.filter_new())
        q0, gyro, accel = _as(np.roll(quat, 1), np.float32), _as(gyro, np.float32), _as(accel, np.float32)
        out = np.empty((len(gyro), 4), np.float32)
        self.lib.filter_set(f, _ptr(q0))
        self.lib.filter_run(f, len(gyro), _ptr(gyro), _ptr(accel), ctypes.c_float(dt), _ptr(out))
        return np.roll(out, -1, axis=1)

    def climb(self, time, pressure, ground: float) -> np.ndarray:
        """Altitude and climb rate (N, 2) after each of N barometer samples."""
        t_us, pressure = _as(np.round(np.asarray(time) * 1e6), np.uint32), _as(pressure, np.float32)
        out = np.empty((len(pressure), 2), np.float32)
        self.lib.baro_reset(ctypes.c_float(ground))
        self.lib.baro_run(len(pressure), _ptr(t_us), _ptr(pressure), _ptr(out))
        return out
