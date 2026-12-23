"""Copies of the firmware with changes, so that tests do not depend on what it is like today."""

from __future__ import annotations

import re
import shutil
from pathlib import Path

from deploy.policies import FIRMWARE

from ember_sim.deploy.cpp import CppSource


def altered_firmware(folder: Path, **constants: float) -> Path:
    """Give constants of ``flight/detect.h`` other values, for example ``kDefaultHoldS=0.05``."""
    for part in ("src", "include"):
        shutil.copytree(FIRMWARE / part, folder / part)
    header = folder / "src" / "flight" / "detect.h"
    text = header.read_text()
    for name, value in constants.items():
        text, changed = re.subn(rf"(float {name} = )-?[\d.]+f", rf"\g<1>{float(value)}f", text, count=1)
        assert changed, f"flight/detect.h has no {name}"
    header.write_text(text)
    return folder


def firmware_with(policy: CppSource, folder: Path) -> Path:
    """Let an exported policy steer, by the changes to main.cpp that its header describes."""
    altered_firmware(folder)
    for name, text in policy.files.items():
        (folder / "src" / "control" / name).write_text(text)
    change_main(folder, {
        '#include "control/pid_controller.h"': f'#include "control/pid_controller.h"\n#include "control/{policy.stem}.h"',
        "ctrl::PidController g_controller;": f"ctrl::PidController g_controller;\nctrl::{policy.class_name} g_policy;",
        "g_controller.Reset();": "g_policy.Reset();",
        "g_controller.Update(ci, dt)": "g_policy.Update(ci, dt)",
    })
    return folder


def change_main(folder: Path, changes: dict[str, str]) -> None:
    """Replace pieces of main.cpp, each of which has to occur once."""
    main = folder / "src" / "main.cpp"
    text = main.read_text()
    for old, new in changes.items():
        assert text.count(old) == 1, f"main.cpp should have {old!r} once"
        text = text.replace(old, new)
    main.write_text(text)
