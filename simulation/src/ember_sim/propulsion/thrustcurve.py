"""Client for the motor database at ThrustCurve.org (JSON API, version 1).

Request and response fields are those used by the clients in OpenRocket and RocketPy. This
client has been tested against responses built to that shape, not against the live site.
"""

from __future__ import annotations

import base64
import binascii
import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .files import parse_eng, parse_rse

API_URL = "https://www.thrustcurve.org/api/v1"

#: Posts a JSON body to a URL and returns the body of the answer.
Transport = Callable[[str, bytes], bytes]

_FORMATS = {"RASP": (".eng", parse_eng), "RockSim": (".rse", parse_rse)}
_SOURCES = ("cert", "mfr", "user")  # certification test, manufacturer, contributed by a user


class ThrustCurveError(RuntimeError):
    """ThrustCurve.org could not be reached or had no usable answer."""


@dataclass(frozen=True)
class MotorListing:
    """One search result. SI units."""

    motor_id: str
    manufacturer: str
    designation: str
    common_name: str
    impulse_class: str
    diameter: float         # m
    length: float           # m
    total_impulse: float    # N s
    average_thrust: float   # N
    burn_time: float        # s
    propellant_mass: float  # kg
    total_mass: float       # kg
    propellant: str
    data_files: int         # thrust curves available for download


def default_cache_dir() -> Path:
    base = os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
    return Path(base) / "ember" / "thrustcurve"


def http_post(url: str, body: bytes) -> bytes:
    headers = {"Content-Type": "application/json", "Accept": "application/json", "User-Agent": "ember-sim"}
    with urllib.request.urlopen(urllib.request.Request(url, body, headers), timeout=20.0) as response:
        return response.read()


class ThrustCurveClient:
    """Search for motors and download their thrust curves.

    Downloads are kept in ``cache_dir`` as ordinary motor files, where
    :meth:`~ember_sim.propulsion.library.MotorLibrary.default` finds them by name.
    """

    def __init__(self, cache_dir: str | Path | None = None, transport: Transport = http_post):
        self.cache_dir = Path(cache_dir) if cache_dir else default_cache_dir()
        self._transport = transport

    def search(self, common_name: str | None = None, *, manufacturer: str | None = None, impulse_class: str | None = None,
               diameter: float | None = None, limit: int = 50) -> list[MotorListing]:
        """Motors matching every given criterion.

        Args:
            common_name: impulse class and average thrust, e.g. ``"M1670"``.
            manufacturer: name or abbreviation, e.g. ``"Cesaroni"``.
            impulse_class: letter.
            diameter: m.
            limit: most results to return.
        """
        criteria = {
            "commonName": common_name, "manufacturer": manufacturer, "impulseClass": impulse_class,
            "diameter": None if diameter is None else round(diameter * 1e3),
        }
        criteria = {key: value for key, value in criteria.items() if value is not None}
        if not criteria:
            raise ValueError("give at least one search criterion")
        return [_listing(r) for r in self._post("search.json", {**criteria, "maxResults": limit})]

    def download(self, motor: MotorListing) -> Path:
        """File with the motor's thrust curve, fetched once and then read from the cache.

        Of several curves, one from a certification test is preferred to the manufacturer's and
        that to one contributed by a user. Files that cannot be parsed are passed over.
        """
        stem = "_".join(re.sub(r"[^A-Za-z0-9]+", "-", part).strip("-") for part in (motor.manufacturer, motor.designation, motor.motor_id))
        for suffix, _ in _FORMATS.values():
            if (cached := self.cache_dir / (stem + suffix)).is_file():
                return cached
        results = self._post("download.json", {"motorIds": [motor.motor_id], "data": "file"})
        usable = [r for r in results if r.get("format") in _FORMATS and r.get("data")]
        for result in sorted(usable, key=_preference):
            suffix, parse = _FORMATS[result["format"]]
            try:
                content = base64.b64decode(result["data"], validate=True)
                parse(content.decode("utf-8-sig", errors="replace"), stem)
            except (binascii.Error, ValueError):
                continue
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            path = self.cache_dir / (stem + suffix)
            path.write_bytes(content)
            return path
        raise ThrustCurveError(f"ThrustCurve.org has no usable thrust curve for {motor.manufacturer} {motor.designation}")

    def _post(self, method: str, request: dict[str, Any]) -> list[dict[str, Any]]:
        try:
            body = self._transport(f"{API_URL}/{method}", json.dumps(request).encode())
        except (urllib.error.URLError, OSError) as error:
            raise ThrustCurveError(f"cannot reach ThrustCurve.org: {error}") from error
        try:
            answer = json.loads(body)
        except ValueError:
            answer = None
        if not isinstance(answer, dict):
            raise ThrustCurveError("ThrustCurve.org did not answer with JSON; it may be down or blocked by a proxy")
        if answer.get("error"):
            raise ThrustCurveError(f"ThrustCurve.org rejected the request: {answer['error']}")
        return answer.get("results") or []


def _preference(result: dict[str, Any]) -> tuple[int, int]:
    source = result.get("source")
    return (_SOURCES.index(source) if source in _SOURCES else len(_SOURCES), list(_FORMATS).index(result["format"]))


def _listing(result: dict[str, Any]) -> MotorListing:
    def number(key: str, scale: float = 1.0) -> float:
        return float(result.get(key) or 0.0) * scale

    def text(key: str) -> str:
        return str(result.get(key) or "")

    return MotorListing(
        motor_id=text("motorId"), manufacturer=text("manufacturer"), designation=text("designation"),
        common_name=text("commonName"), impulse_class=text("impulseClass"), diameter=number("diameter", 1e-3),
        length=number("length", 1e-3), total_impulse=number("totImpulseNs"), average_thrust=number("avgThrustN"),
        burn_time=number("burnTimeS"), propellant_mass=number("propWeightG", 1e-3), total_mass=number("totalWeightG", 1e-3),
        propellant=text("propInfo"), data_files=int(number("dataFiles")),
    )
