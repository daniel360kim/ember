"""Design system: color tokens, typography, QSS builder, pyqtgraph defaults.

Single source of truth for the mission-control look. Pure-string parts
(`build_qss`, the token constants) import no Qt so they stay testable
headless; `apply()` wires everything into a running QApplication.
"""

from __future__ import annotations

from pathlib import Path

# --- Color tokens -----------------------------------------------------------

BG = "#0B0E14"            # window base
SURFACE = "#11151E"       # raised surface (toolbars, docks)
CARD = "#161B26"          # elevated card
CARD_TOP = "#181D29"      # ~2% lighter, subtle card gradient top
BORDER = "#232A38"        # hairline
BORDER_SOFT = "#1B2130"   # hairline on SURFACE

TEXT = "#E6EAF2"
TEXT_DIM = "#8B94A7"
TEXT_DISABLED = "#4A5264"

ACCENT = "#33D6FF"
ACCENT_HOVER = "#66E0FF"
ACCENT_PRESSED = "#1FB8E0"
ACCENT_DIM = "#153A47"    # accent at low emphasis (selection bg)

OK = "#3DDC97"
WARN = "#FFB454"
DANGER = "#FF5C5C"
DANGER_HOVER = "#FF7A7A"
DANGER_PRESSED = "#E04848"
DANGER_DIM = "#3A1D24"    # danger tint background

# Series palette for plots — fixed categorical order, validated for the dark
# surface with the dataviz six-check validator (lightness band, chroma, CVD
# separation, normal-vision floor, contrast). Duller than the UI accent on
# purpose: 1.5 px traces need to sit inside the dark-mode lightness band.
SERIES = ("#009FD6", "#E0489F", "#CF7D14", "#00A878", "#8A7BF0", "#74A800")
# Named aliases so panels stay consistent (X always cyan, Y always magenta).
S_CYAN, S_MAGENTA, S_AMBER, S_TEAL, S_VIOLET, S_LIME = SERIES

# Flight-state colors (meaning only — never decoration).
STATE_COLORS = {
    "IDLE": OK,
    "ARMED": DANGER,
    "BOOST": WARN,
    "COAST": WARN,
    "APOGEE": ACCENT,
    "DESCENT": ACCENT,
    "LANDED": OK,
    "ERROR": DANGER,
}

def with_alpha(color: str, alpha_hex: str) -> str:
    """'#RRGGBB' + 'AA' -> Qt's '#AARRGGBB' QSS color."""
    return f"#{alpha_hex}{color.lstrip('#')}"


# --- Typography -------------------------------------------------------------

SANS_STACK = '"Inter", "SF Pro Text", "Helvetica Neue", sans-serif'
MONO_STACK = '"JetBrains Mono", "SF Mono", "Menlo", monospace'

# Resolved at load_fonts() time; safe defaults if fonts never load.
sans_family = "Helvetica Neue"
mono_family = "Menlo"

FONT_DIR = Path(__file__).resolve().parents[3] / "assets" / "fonts"

_FONT_FILES = (
    "Inter-Regular.ttf", "Inter-Medium.ttf", "Inter-SemiBold.ttf",
    "JetBrainsMono-Regular.ttf", "JetBrainsMono-Medium.ttf",
    "JetBrainsMono-SemiBold.ttf",
)


def load_fonts(font_dir: Path | None = None) -> tuple[str, str]:
    """Register bundled fonts; degrade to system stacks if absent.

    Returns (sans_family, mono_family). Requires a QGuiApplication.
    """
    global sans_family, mono_family
    from PySide6.QtGui import QFontDatabase

    directory = font_dir if font_dir is not None else FONT_DIR
    loaded: set[str] = set()
    if directory.is_dir():
        for name in _FONT_FILES:
            path = directory / name
            if not path.is_file():
                continue
            fid = QFontDatabase.addApplicationFont(str(path))
            if fid >= 0:
                loaded.update(QFontDatabase.applicationFontFamilies(fid))
    families = set(QFontDatabase.families())
    if "Inter" in loaded or "Inter" in families:
        sans_family = "Inter"
    else:
        sans_family = "SF Pro Text" if "SF Pro Text" in families else "Helvetica Neue"
    if "JetBrains Mono" in loaded or "JetBrains Mono" in families:
        mono_family = "JetBrains Mono"
    else:
        mono_family = "SF Mono" if "SF Mono" in families else "Menlo"
    return sans_family, mono_family


# --- QSS --------------------------------------------------------------------

def build_qss(sans: str | None = None, mono: str | None = None) -> str:
    """Full application stylesheet. Pure string — no Qt required."""
    sans = sans or sans_family
    mono = mono or mono_family
    return f"""
/* NOTE: no font-family/font-size here — a global QSS font would override
   every programmatic QFont (hero numbers, mono readouts). The app default
   font is set via QApplication.setFont() in apply(). */
QWidget {{
    background: transparent;
    color: {TEXT};
}}
QMainWindow, QDialog {{ background: {BG}; }}
QMainWindow::separator {{ background: {BG}; width: 4px; height: 4px; }}
QToolTip {{
    background: {CARD}; color: {TEXT}; border: 1px solid {BORDER};
    padding: 4px 8px; font-size: 11px;
}}

/* ---- Dock widgets ---- */
/* Dock title fonts are set programmatically in panels.py (QSS fonts would
   propagate into every panel child and stomp their QFonts). */
QDockWidget {{
    color: {TEXT_DIM};
    titlebar-close-icon: none; titlebar-normal-icon: none;
}}
QDockWidget::title {{
    background: {SURFACE};
    border: 1px solid {BORDER_SOFT};
    border-bottom: none;
    padding: 6px 12px;
    text-align: left;
}}
QDockWidget::close-button, QDockWidget::float-button {{
    background: transparent; border: none; padding: 2px;
}}
QDockWidget::close-button:hover, QDockWidget::float-button:hover {{
    background: {BORDER};
}}
QDockWidget > QWidget {{
    background: {SURFACE};
    border: 1px solid {BORDER_SOFT};
    border-top: none;
}}

/* ---- Buttons ---- */
QPushButton {{
    background: {CARD};
    border: 1px solid {BORDER};
    border-radius: 6px;
    color: {TEXT};
    min-height: 28px;
    padding: 0px 14px;
}}
QPushButton:hover {{ background: #1B2230; border-color: #2C3547; }}
QPushButton:pressed {{ background: #10141D; }}
QPushButton:disabled {{ color: {TEXT_DISABLED}; background: {SURFACE}; border-color: {BORDER_SOFT}; }}
QPushButton:focus {{ border: 1px solid {ACCENT}; outline: none; }}

QPushButton[variant="primary"] {{
    background: {ACCENT}; border: 1px solid {ACCENT}; color: #06222C; font-weight: 600;
}}
QPushButton[variant="primary"]:hover {{ background: {ACCENT_HOVER}; border-color: {ACCENT_HOVER}; }}
QPushButton[variant="primary"]:pressed {{ background: {ACCENT_PRESSED}; }}
QPushButton[variant="primary"]:disabled {{
    background: {SURFACE}; border-color: {BORDER_SOFT}; color: {TEXT_DISABLED};
}}

QPushButton[variant="danger"] {{
    background: {DANGER}; border: 1px solid {DANGER}; color: #2C0B0B; font-weight: 600;
}}
QPushButton[variant="danger"]:hover {{ background: {DANGER_HOVER}; border-color: {DANGER_HOVER}; }}
QPushButton[variant="danger"]:pressed {{ background: {DANGER_PRESSED}; }}
QPushButton[variant="danger"]:disabled {{
    background: {SURFACE}; border-color: {BORDER_SOFT}; color: {TEXT_DISABLED};
}}

QPushButton[variant="dangerOutline"] {{
    background: transparent; border: 1px solid {DANGER}; color: {DANGER}; font-weight: 600;
}}
QPushButton[variant="dangerOutline"]:hover {{ background: {DANGER_DIM}; }}
QPushButton[variant="dangerOutline"]:disabled {{
    border-color: {BORDER_SOFT}; color: {TEXT_DISABLED}; background: transparent;
}}

QPushButton[seg="true"] {{
    border-radius: 0px; min-height: 26px; padding: 0px 12px;
    color: {TEXT_DIM}; background: {SURFACE}; border: 1px solid {BORDER};
}}
QPushButton[seg="true"][segPos="first"] {{
    border-top-left-radius: 6px; border-bottom-left-radius: 6px;
}}
QPushButton[seg="true"][segPos="last"] {{
    border-top-right-radius: 6px; border-bottom-right-radius: 6px;
}}
QPushButton[seg="true"]:checked {{
    background: {ACCENT_DIM}; color: {ACCENT}; border-color: {ACCENT_PRESSED};
}}
QPushButton[seg="true"]:disabled {{ color: {TEXT_DISABLED}; }}

/* ---- Inputs ---- */
QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit {{
    background: {BG};
    border: 1px solid {BORDER};
    border-radius: 6px;
    min-height: 28px;
    padding: 0px 8px;
    selection-background-color: {ACCENT_DIM};
    selection-color: {TEXT};
}}
QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus, QLineEdit:focus {{
    border: 1px solid {ACCENT};
}}
QComboBox:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled, QLineEdit:disabled {{
    color: {TEXT_DISABLED}; border-color: {BORDER_SOFT};
}}
QComboBox::drop-down {{ border: none; width: 22px; }}
QComboBox::down-arrow {{
    image: none; border-left: 4px solid transparent; border-right: 4px solid transparent;
    border-top: 5px solid {TEXT_DIM}; margin-right: 6px;
}}
QComboBox QAbstractItemView {{
    background: {CARD}; border: 1px solid {BORDER}; border-radius: 6px;
    selection-background-color: {ACCENT_DIM}; selection-color: {TEXT};
    outline: none; padding: 4px;
}}
QSpinBox::up-button, QDoubleSpinBox::up-button,
QSpinBox::down-button, QDoubleSpinBox::down-button {{
    background: transparent; border: none; width: 16px;
}}
QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {{
    image: none; border-left: 3px solid transparent; border-right: 3px solid transparent;
    border-bottom: 4px solid {TEXT_DIM};
}}
QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {{
    image: none; border-left: 3px solid transparent; border-right: 3px solid transparent;
    border-top: 4px solid {TEXT_DIM};
}}

/* ---- Sliders ---- */
QSlider {{ min-height: 24px; }}
QSlider::groove:horizontal {{
    height: 3px; background: {BORDER}; border-radius: 1px;
}}
QSlider::sub-page:horizontal {{ background: {ACCENT_PRESSED}; border-radius: 1px; }}
QSlider::handle:horizontal {{
    width: 14px; height: 14px; margin: -6px 0;
    border-radius: 7px; background: {ACCENT}; border: none;
}}
QSlider::handle:horizontal:hover {{ background: {ACCENT_HOVER}; }}
QSlider::handle:horizontal:disabled {{ background: {TEXT_DISABLED}; }}
QSlider::groove:horizontal:disabled {{ background: {BORDER_SOFT}; }}
QSlider::sub-page:horizontal:disabled {{ background: {BORDER}; }}

/* ---- Tables ---- */
QTableView, QTableWidget {{
    background: {BG};
    alternate-background-color: #0D111A;
    border: 1px solid {BORDER_SOFT};
    border-radius: 6px;
    gridline-color: transparent;
    selection-background-color: {ACCENT_DIM};
    selection-color: {TEXT};
    font-family: "{mono}", {MONO_STACK};
    font-size: 11px;
}}
QHeaderView::section {{
    background: {SURFACE}; color: {TEXT_DIM};
    font-family: "{sans}", {SANS_STACK};
    font-size: 10px; font-weight: 600;
    border: none; border-bottom: 1px solid {BORDER};
    padding: 5px 8px; text-align: left;
}}
QTableView::item, QTableWidget::item {{ padding: 2px 6px; border: none; }}
QTableCornerButton::section {{ background: {SURFACE}; border: none; }}

/* ---- Tabs ---- */
QTabBar {{ qproperty-elideMode: 3; qproperty-drawBase: 0; }}  /* 3 = ElideNone */
QTabBar::tab {{
    background: transparent; color: {TEXT_DIM};
    font-size: 11px; font-weight: 600;
    padding: 6px 12px; border: none;
    border-bottom: 2px solid transparent;
}}
QTabBar::tab:selected {{ color: {ACCENT}; border-bottom: 2px solid {ACCENT}; }}
QTabBar::tab:hover:!selected {{ color: {TEXT}; }}

/* ---- Scrollbars ---- */
QScrollBar:vertical {{ background: transparent; width: 8px; margin: 0; }}
QScrollBar::handle:vertical {{ background: {BORDER}; border-radius: 4px; min-height: 24px; }}
QScrollBar::handle:vertical:hover {{ background: #2E3748; }}
QScrollBar:horizontal {{ background: transparent; height: 8px; margin: 0; }}
QScrollBar::handle:horizontal {{ background: {BORDER}; border-radius: 4px; min-width: 24px; }}
QScrollBar::handle:horizontal:hover {{ background: #2E3748; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}

/* ---- Progress ---- */
QProgressBar {{
    background: {BG}; border: 1px solid {BORDER_SOFT}; border-radius: 3px;
    max-height: 6px; text-align: center; color: transparent;
}}
QProgressBar::chunk {{ background: {ACCENT}; border-radius: 2px; }}

/* ---- Checkboxes ---- */
QCheckBox {{ spacing: 8px; }}
QCheckBox::indicator {{
    width: 16px; height: 16px; border-radius: 4px;
    border: 1px solid {BORDER}; background: {BG};
}}
QCheckBox::indicator:checked {{ background: {ACCENT}; border-color: {ACCENT}; }}
QCheckBox::indicator:hover {{ border-color: {ACCENT}; }}

/* ---- Status bar / toolbar / menu ---- */
QStatusBar {{
    background: {SURFACE}; color: {TEXT_DIM}; font-size: 11px;
    border-top: 1px solid {BORDER_SOFT};
}}
QStatusBar::item {{ border: none; }}
QToolBar {{
    background: {SURFACE}; border: none; border-bottom: 1px solid {BORDER};
    padding: 8px 16px; spacing: 8px;
}}
QMenu {{
    background: {CARD}; border: 1px solid {BORDER}; border-radius: 6px; padding: 4px;
}}
QMenu::item {{ padding: 5px 20px; border-radius: 4px; }}
QMenu::item:selected {{ background: {ACCENT_DIM}; }}

/* ---- App-specific object names ---- */
QFrame#card {{
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 {CARD_TOP}, stop:1 {CARD});
    border: 1px solid {BORDER};
    border-radius: 8px;
}}
QFrame#plotCard {{
    background: {CARD};
    border: 1px solid {BORDER};
    border-radius: 8px;
}}
QFrame#dangerZone {{
    background: transparent;
    border: 1px solid {DANGER_DIM};
    border-radius: 8px;
}}
QFrame#hairline {{ background: {BORDER}; border: none; max-height: 1px; min-height: 1px; }}
QFrame#vhairline {{ background: {BORDER}; border: none; max-width: 1px; min-width: 1px; }}
QLabel#wordmark {{ color: {TEXT}; }}
QLabel#wordmarkDim {{ color: {TEXT_DIM}; }}
"""


# --- Application hookup -----------------------------------------------------

def apply(app) -> None:
    """Fusion style + dark palette + fonts + QSS + pyqtgraph defaults."""
    from PySide6.QtGui import QColor, QFont, QPalette
    from PySide6.QtWidgets import QApplication

    assert isinstance(app, QApplication)
    app.setStyle("Fusion")

    pal = QPalette()
    roles = {
        QPalette.ColorRole.Window: BG,
        QPalette.ColorRole.WindowText: TEXT,
        QPalette.ColorRole.Base: BG,
        QPalette.ColorRole.AlternateBase: SURFACE,
        QPalette.ColorRole.Text: TEXT,
        QPalette.ColorRole.Button: CARD,
        QPalette.ColorRole.ButtonText: TEXT,
        QPalette.ColorRole.Highlight: ACCENT_DIM,
        QPalette.ColorRole.HighlightedText: TEXT,
        QPalette.ColorRole.ToolTipBase: CARD,
        QPalette.ColorRole.ToolTipText: TEXT,
        QPalette.ColorRole.PlaceholderText: TEXT_DISABLED,
        QPalette.ColorRole.Link: ACCENT,
    }
    for role, color in roles.items():
        pal.setColor(role, QColor(color))
    pal.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Text, QColor(TEXT_DISABLED))
    pal.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.ButtonText,
                 QColor(TEXT_DISABLED))
    app.setPalette(pal)

    load_fonts()
    base = QFont(sans_family, 13)
    base.setPixelSize(13)
    app.setFont(base)
    app.setStyleSheet(build_qss())

    import pyqtgraph as pg
    pg.setConfigOptions(background=BG, foreground=TEXT_DIM, antialias=True)


# --- Font helpers (Qt) ------------------------------------------------------

def sans_font(px: int = 13, weight: int = 400, spacing_pct: float = 0.0):
    from PySide6.QtGui import QFont
    f = QFont(sans_family)
    f.setPixelSize(px)
    f.setWeight(QFont.Weight(weight))
    if spacing_pct:
        f.setLetterSpacing(QFont.SpacingType.PercentageSpacing, 100.0 + spacing_pct)
    return f


def mono_font(px: int = 13, weight: int = 400):
    from PySide6.QtGui import QFont
    f = QFont(mono_family)
    f.setPixelSize(px)
    f.setWeight(QFont.Weight(weight))
    return f


def section_font():
    """11px uppercase-style label font, letter-spaced."""
    return sans_font(px=11, weight=600, spacing_pct=6.0)
