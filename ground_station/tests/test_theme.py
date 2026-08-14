"""Theme sanity: tokens parse, QSS builds, font loader degrades gracefully."""

from __future__ import annotations

import re
from pathlib import Path

from ember_gs.ui import theme

HEX_RE = re.compile(r"^#[0-9A-Fa-f]{6}$")


def test_tokens_are_valid_hex() -> None:
    for name in ("BG", "SURFACE", "CARD", "BORDER", "TEXT", "TEXT_DIM",
                 "TEXT_DISABLED", "ACCENT", "OK", "WARN", "DANGER"):
        assert HEX_RE.match(getattr(theme, name)), name
    assert len(theme.SERIES) == 6
    for color in theme.SERIES:
        assert HEX_RE.match(color)


def test_build_qss_nonempty_and_resolved() -> None:
    qss = theme.build_qss(sans="Inter", mono="JetBrains Mono")
    assert isinstance(qss, str)
    assert len(qss) > 1000
    assert theme.BG in qss and theme.ACCENT in qss
    assert "{sans}" not in qss and "{TEXT}" not in qss  # fully formatted
    # Balanced braces: every QSS rule opened is closed.
    assert qss.count("{") == qss.count("}")


def test_with_alpha() -> None:
    assert theme.with_alpha("#3DDC97", "22") == "#223DDC97"


def test_load_fonts_degrades_without_assets(tmp_path: Path) -> None:
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtGui import QGuiApplication

    app = QGuiApplication.instance() or QGuiApplication([])
    assert app is not None
    sans, mono = theme.load_fonts(font_dir=tmp_path / "missing")
    # Must return usable family names even with no bundled fonts.
    assert isinstance(sans, str) and sans
    assert isinstance(mono, str) and mono
