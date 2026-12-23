"""How motors are named: makers, designations, impulse classes."""

from __future__ import annotations

import math
import re

#: Maker, and the words that identify it when they come first in its name. Motor files mostly
#: use the abbreviations.
MANUFACTURERS: dict[str, tuple[str, ...]] = {
    "AeroTech": ("aerotech", "at"),
    "Alpha Hybrids": ("alpha",),
    "Animal Motor Works": ("animal", "amw", "aw"),
    "Apogee": ("apogee", "ap"),
    "Cesaroni": ("cesaroni", "cti"),
    "Contrail": ("contrail",),
    "Ellis Mountain": ("ellis", "em"),
    "Estes": ("estes", "es"),
    "Gorilla": ("gorilla", "gm"),
    "HyperTEK": ("hypertek", "ht"),
    "Klima": ("klima", "raketenmodellbau"),
    "Kosdon": ("kosdon", "kba"),
    "Loki": ("loki", "lr"),
    "Propulsion Polymers": ("propulsion", "pp"),
    "Public Missiles": ("public", "pml"),
    "Quest": ("quest", "qu"),
    "RATT Works": ("ratt", "rtw"),
    "Roadrunner": ("roadrunner", "rr"),
    "Rocketvision": ("rocketvision", "rv"),
    "Sky Ripper": ("sky", "skyripper", "srs"),
    "West Coast Hybrids": ("west", "wch"),
}

#: Words of company names that say nothing about which motor is meant.
FILLER = frozenset(
    "aerospace coast components hybrids inc industries ltd missiles motor motors mountain polymers research ripper rocket "
    "rocketry rockets systems technology works".split()
)

_WORD = re.compile(r"1/[248][a-z]\w*|[a-z0-9]+")
_COMMON_NAME = re.compile(r"(?<![A-Z0-9])(?:HP-?)?((?:1/[248])?[A-Z]{1,2}\d+)(?!\d)")


def words(text: str) -> list[str]:
    """Lower-case words and numbers; the fraction of '1/2A6' stays attached."""
    return _WORD.findall(text.lower())


def manufacturer_name(text: str) -> str:
    """Usual name of a maker written as in motor files, such as 'CTI' or 'Loki Research'."""
    first = words(text)[:1]
    return next((name for name, ids in MANUFACTURERS.items() if first and first[0] in ids), text.strip())


def common_name(designation: str) -> str:
    """Impulse class and average thrust: 'M1670' for '6251M1670-BS-P', 'F15' for 'F15-4'."""
    without_impulse = re.sub(r"^\d+(?=[A-Z])", "", designation.upper())
    match = _COMMON_NAME.search(without_impulse)
    return match.group(1) if match else designation


def impulse_class(total_impulse: float) -> str:
    """NAR/Tripoli letter: A is 1.26 to 2.50 N s and every further letter doubles it."""
    impulse = round(total_impulse, 2)
    for limit, name in ((0.3125, "1/8A"), (0.625, "1/4A"), (1.25, "1/2A")):
        if impulse <= limit:
            return name
    index = max(math.ceil(math.log2(impulse / 2.5)), 0)
    return chr(ord("A") + index) if index < 26 else "A" + chr(ord("A") + index - 26)
