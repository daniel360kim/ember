"""ThrustCurve.org client against canned answers (the site itself is never contacted)."""

import base64
import json
import urllib.error

import pytest

from ember_sim.propulsion import MotorLibrary, ThrustCurveClient, ThrustCurveError

GOOD = b"; certified\nH128W 29 194 6-10-14 0.094 0.206 AT\n0.05 160\n1.2 110\n1.4 0\n"
FOUND = {
    "motorId": "5f4294d2000231000000004b", "manufacturer": "AeroTech", "manufacturerAbbrev": "AeroTech", "designation": "H128W",
    "commonName": "H128", "impulseClass": "H", "diameter": 29, "length": 194, "totImpulseNs": 176.5, "avgThrustN": 141.2, "burnTimeS": 1.25,
    "propWeightG": 94, "totalWeightG": 206, "propInfo": "White Lightning", "dataFiles": 3,
}


class FakeSite:
    """Answers like the JSON API and records what it was asked."""

    def __init__(self, files=(), error=None):
        self.files, self.error, self.requests = files, error, []

    def __call__(self, url, body):
        self.requests.append((url, json.loads(body)))
        if self.error:
            return json.dumps({"error": self.error}).encode()
        if url.endswith("search.json"):
            return json.dumps({"matches": 1, "results": [FOUND, {"motorId": "x", "designation": "sparse"}]}).encode()
        results = [
            {"motorId": FOUND["motorId"], "simfileId": str(i), "format": kind, "source": source, "data": base64.b64encode(raw).decode()}
            for i, (kind, source, raw) in enumerate(self.files)
        ]
        return json.dumps({"results": results}).encode()


def test_search_sends_criteria_and_returns_si_units(tmp_path):
    site = FakeSite()
    motor, sparse = ThrustCurveClient(tmp_path, site).search("H128", manufacturer="AeroTech", diameter=0.029, limit=5)
    assert site.requests == [("https://www.thrustcurve.org/api/v1/search.json",
                              {"commonName": "H128", "manufacturer": "AeroTech", "diameter": 29, "maxResults": 5})]
    assert (motor.diameter, motor.length, motor.propellant_mass, motor.total_mass) == pytest.approx((0.029, 0.194, 0.094, 0.206))
    assert (motor.common_name, motor.total_impulse, motor.data_files) == ("H128", 176.5, 3)
    assert (sparse.designation, sparse.total_impulse, sparse.manufacturer) == ("sparse", 0.0, "")
    with pytest.raises(ValueError, match="at least one search criterion"):
        ThrustCurveClient(tmp_path, site).search()


def test_download_prefers_certified_usable_files_and_caches(tmp_path):
    user = GOOD.replace(b"H128W", b"H999X")
    site = FakeSite([("RASP", "user", user), ("Unknown", "cert", GOOD), ("RockSim", "cert", b"<broken"), ("RASP", "cert", GOOD)])
    client = ThrustCurveClient(tmp_path / "cache", site)
    listing = client.search("H128")[0]
    path = client.download(listing)
    assert path.read_bytes() == GOOD and path.parent == tmp_path / "cache"
    assert client.download(listing) == path
    assert [url.rsplit("/", 1)[1] for url, _ in site.requests] == ["search.json", "download.json"], "the second download must not use the network"
    assert site.requests[1][1] == {"motorIds": [listing.motor_id], "data": "file"}
    assert MotorLibrary([client.cache_dir]).find("AeroTech H128W").comment == "certified"


def test_server_text_cannot_choose_the_path(tmp_path):
    hostile = {**FOUND, "manufacturer": "../../etc", "designation": "/passwd"}
    site = FakeSite([("RASP", "cert", GOOD)])
    client = ThrustCurveClient(tmp_path / "cache", lambda url, body: json.dumps({"results": [hostile]}).encode() if "search" in url else site(url, body))
    assert client.download(client.search("H128")[0]).parent == tmp_path / "cache"


def test_failures_are_reported_in_plain_words(tmp_path):
    def offline(url, body):
        raise urllib.error.URLError("Name or service not known")

    def html(url, body):
        return b"<html>403</html>"

    def bare_list(url, body):
        return b"[]"

    for transport, message in ((offline, "cannot reach ThrustCurve.org"), (html, "did not answer with JSON"),
                               (bare_list, "did not answer with JSON"), (FakeSite(error="bad criteria"), "bad criteria")):
        with pytest.raises(ThrustCurveError, match=message):
            ThrustCurveClient(tmp_path, transport).search("F15")
    client = ThrustCurveClient(tmp_path, FakeSite([("RASP", "cert", b"garbage")]))
    with pytest.raises(ThrustCurveError, match="no usable thrust curve for AeroTech H128W"):
        client.download(client.search("H128")[0])
    assert list(tmp_path.iterdir()) == []
