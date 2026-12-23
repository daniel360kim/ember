import json
from urllib.parse import unquote

import numpy as np
import pytest

from ember_sim.environment import weather
from ember_sim.spec import EnvironmentSpec

CSV = b"altitude (m),pressure (hPa),temperature (C),wind speed (m/s),wind from (deg)\n100,1001,15,2,270\n1000,900,9,5,270\n3000,700,-4,10,270\n"


def test_profile(client):
    environment = {"site": {"elevation": 500}, "wind": {"model": "constant", "speed": 5, "from_deg": 270}, "turbulence": {"model": "dryden", "sigma": 1.0}}
    p = {k: np.array(v) for k, v in client.post("/api/environment/profile", json={"environment": environment}).json().items()}
    assert set(p) == {"altitude", "temperature", "pressure", "density", "sound_speed", "wind_east", "wind_north", "sigma"}
    assert len({len(v) for v in p.values()}) == 1 and p["altitude"][0] == 500 and np.all(np.diff(p["altitude"]) > 0)
    assert p["pressure"][0] == pytest.approx(95461, rel=1e-3)  # US Standard 1976 at 500 m
    np.testing.assert_allclose(p["density"], p["pressure"] / (287.053 * p["temperature"]), rtol=1e-4)
    assert p["wind_east"][-1] == pytest.approx(5.0) and p["sigma"].max() > 0
    calm = client.post("/api/environment/profile", json={"environment": {}}).json()
    assert set(calm["sigma"]) == {0.0}
    r = client.post("/api/environment/profile", json={"environment": {"wind": {"speed": -1}}})
    assert r.status_code == 422 and r.json()["errors"][0]["path"] == "wind.speed"


def test_soundings(client):
    r = client.post("/api/environment/sounding", files={"file": ("morning.csv", CSV)})
    assert r.status_code == 200, r.text
    spec = EnvironmentSpec(atmosphere=r.json(), wind={"model": "profile"})
    assert spec.atmosphere.profile[1].pressure == pytest.approx(90000) and spec.atmosphere.profile[2].wind_east == pytest.approx(10)
    assert "morning.csv" in spec.atmosphere.source
    assert json.loads(unquote(r.headers["x-ember-notes"])) == ["no humidity in the data, assumed zero"]
    r = client.post("/api/environment/sounding", files={"file": ("x.csv", b"a,b\n1,2\n3,4\n")})
    assert r.status_code == 422 and "no column for" in r.json()["detail"]
    r = client.post("/api/environment/sounding", files={"file": ("era5.nc", b"CDF")})
    assert r.status_code == 422 and "latitude" in r.json()["detail"]
    r = client.post("/api/environment/sounding", files={"file": ("era5.nc", b"CDF")}, data={"latitude": "40", "longitude": "0"})
    assert r.status_code == 422


def test_forecast(client, monkeypatch):
    requested = []

    def answer(url):
        requested.append(url)
        hours = [1718409600 + 3600 * h for h in range(72)]
        hourly = {"time": hours}
        for p, height, temperature in ((1000, 110, 16.0), (900, 990, 9.0), (700, 3010, -4.0), (500, 5570, -20.0)):
            for name, value in (("temperature", temperature), ("relative_humidity", 50), ("geopotential_height", height), ("wind_speed", 5), ("wind_direction", 270)):
                hourly[f"{name}_{p}hPa"] = [value] * len(hours)
        return json.dumps({"elevation": 50.0, "utc_offset_seconds": 0, "hourly": hourly}).encode()

    monkeypatch.setitem(weather.from_open_meteo.__kwdefaults__, "fetch", answer)
    place = {"latitude": 40.0, "longitude": -105.0, "time": "2024-06-15T12:00"}
    r = client.post("/api/environment/weather", json=place)
    assert r.status_code == 200, r.text
    assert r.json()["model"] == "profile" and "Open-Meteo" in r.json()["source"] and "latitude=40.0" in requested[0]
    assert client.post("/api/environment/weather", json={**place, "latitude": 95}).json()["errors"][0]["path"] == "latitude"

    def offline(url):
        raise OSError("no route to host")

    monkeypatch.setitem(weather.from_open_meteo.__kwdefaults__, "fetch", offline)
    r = client.post("/api/environment/weather", json=place)
    assert r.status_code == 502 and "open-meteo.com" in r.json()["detail"]
