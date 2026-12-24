"""Copies of the firmware with changes, so that tests do not depend on what it is like today."""

from __future__ import annotations

import re
import shutil
from pathlib import Path

from deploy.policies import FIRMWARE

from ember_sim.deploy.cpp import CppSource
from ember_sim.deploy.firmware import activation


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
    """Let an exported policy steer, by the changes to main.cpp that an export lists."""
    altered_firmware(folder)
    for name, text in policy.files.items():
        (folder / "src" / "control" / name).write_text(text)
    main = folder / "src" / "main.cpp"
    lines = main.read_text().splitlines()
    for edit in reversed(activation(folder, policy)):       # from the end, so that the other line numbers stay right
        if edit.old is None:
            lines.insert(edit.line, edit.new)
        else:
            assert lines[edit.line - 1] == edit.old
            lines[edit.line - 1] = edit.new
    main.write_text("\n".join(lines) + "\n")
    return folder


def change_main(folder: Path, changes: dict[str, str]) -> None:
    """Replace pieces of main.cpp, each of which has to occur once."""
    main = folder / "src" / "main.cpp"
    text = main.read_text()
    for old, new in changes.items():
        assert text.count(old) == 1, f"main.cpp should have {old!r} once"
        text = text.replace(old, new)
    main.write_text(text)
