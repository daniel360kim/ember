"""Text exports of real instruments, by their titles and first rows, and the ways in which such files are untidy."""

import numpy as np
import pytest

from ember_sim.sysid.quantities import NotALog
from ember_sim.sysid.tables import guess_columns, read_table, scale_from_title, title_unit

G0 = 9.80665

#: From data/rockets of RocketPy (MIT licence, see src/ember_sim/validation/data/LICENSE), shortened.
REAL = {
    "raven": ("""Time-Axial Accel (Gs), Axial Accel (Gs), bILBA, Time (s), Altitude (Ft-AGL), bILBA
0.0,0.87,b0000,0.04375,1.10175,b0000
0.0025,0.78,b0000,0.09375,2.2287,b0000
0.005,0.78,b0000,0.14375,2.2287,b1000
0.0075,0.83,b0000,0.19375,5.1,b1000
""", {"time": "Time (s)", "altitude": "Altitude (Ft-AGL)", "specific_force.z": "Axial Accel (Gs)", "time.specific_force.z": "Time-Axial Accel (Gs)"},
        {"altitude": 0.3048, "specific_force.z": G0}),
    "telemetrum": ("""#version,serial,flight,call,time,state,state_name,acceleration,pressure,altitude,height,speed,temperature,latitude,longitude,altitude,year
6, 5115, 1,VA3NPN,    -0.30, 3,   boost,   -0.00,  86444.00, 1319.67,   -0.19,    0.00, 33.9,  32.9395046,-106.9114515,  1390.0, 2022
6, 5115, 1,VA3NPN,    -0.29, 3,   boost,   -0.00,  86438.00, 1320.23,    0.38,    0.00, 34.0,  32.9395046,-106.9114515,  1390.0, 2022
6, 5115, 1,VA3NPN,    -0.28, 3,   boost,   -0.00,  86440.00, 1320.05,    0.19,    0.00, 34.0,  32.9395046,-106.9114515,  1390.0, 2022
""", {"time": "time", "altitude": "height", "specific_force.z": "acceleration", "latitude": "latitude", "longitude": "longitude", "position.up": "altitude (2)"}, {}),
    "cats": ("ts,filteredAltitudeAGL,filteredAcceleration\n-0.751,0.14,0.066\n-0.741,0.14,0.047\n-0.731,0.15,0.047\n",
             {"time": "ts", "altitude": "filteredAltitudeAGL", "specific_force.z": "filteredAcceleration"}, {}),
    "cats barometer": ("ts,id,T,P\n-0.756,BARO0,44.72,99619\n-0.746,BARO0,44.71,99610\n-0.736,BARO0,44.72,99606\n-0.726,BARO0,44.70,99606\n",
                       {"time": "ts", "pressure": "P"}, {}),
    "cats imu": ("ts,id,Ax,Ay,Az,Gx,Gy,Gz\n-0.756,IMU0,0.79,-9.90,-0.67,-1.26,-1.12,-0.35\n-0.746,IMU0,0.79,-9.90,-0.67,-1.33,-1.47,0\n-0.736,IMU0,0.43,-10.00,-0.56,-0.42,-2.38,0.49\n",
                 {"time": "ts", "specific_force.z": "Ay"}, {"specific_force.z": -1.0}),
    "both units": ("t(s),alt(ft),vz(ft/s),alt(m),vz(m/s)\n0,1.8,36,0.54864,10.9728\n0.05,8.24,128.8,2.511552,39.25824\n0.1,15.99,155.04,4.873752,47.256192\n",
                   {"time": "t(s)", "altitude": "alt(m)"}, {}),
    "clock in arbitrary units": ("useless,time(not s),time aprox (s),z (m),v (m/s)\n410290,14368,0.00,0.201,5.028\n410350,14370,0.06,0.201,5.028\n410440,14374,0.15,0.670,9.150\n",
                                 {"time": "time aprox (s)", "altitude": "z (m)"}, {}),
    "telemetry in ms, mg and hPa": ("Header,Time,Gyro(X),Gyro(Y),Gyro(Z),Accel(X),Accel(Y),Accel(Z),Pressure\n30,0,-6,-221,997,-46,191,963,862.60\n30,3051,-6,-221,996,-50,195,956,862.47\n30,6395,-5,-222,997,-42,195,967,862.53\n",
                                    {"time": "Time", "pressure": "Pressure", "specific_force.z": "Accel(Z)"}, {"time": 1e-3, "pressure": 100.0, "specific_force.z": 1e-3 * G0}),
    "receiver": ("time,ALT,HORZV,VERTV,LAT,LON\n0.0,4583,0,0,32.9393772,-106.9119857\n0.2,4583,0,0,32.9393772,-106.9119857\n0.4,4584,1,2,32.939377,-106.9119858\n",
                 {"time": "time", "position.up": "ALT", "latitude": "LAT", "longitude": "LON", "vertical_speed": "VERTV"}, {}),
}


def write(tmp_path, text):
    path = tmp_path / "log.csv"
    path.write_text(text, encoding="utf-8")
    return path


@pytest.mark.parametrize("name", REAL)
def test_titles_of_real_exports(tmp_path, name):
    text, columns, scales = REAL[name]
    guess = guess_columns(read_table(write(tmp_path, text)))
    assert guess.columns == columns
    assert guess.scales == pytest.approx(scales)


def test_an_altitude_without_unit_is_checked_against_the_pressure(tmp_path):
    height = np.linspace(0.0, 1000.0, 20)
    pressure = 1013.25 * (1 - height / 44330) ** 5.255
    rows = lambda unit: "".join(f"{0.1 * k:.1f},{h / unit:.1f},{p:.2f}\n" for k, (h, p) in enumerate(zip(height, pressure)))  # noqa: E731
    metres = guess_columns(read_table(write(tmp_path, "time,altitude,pressure\n" + rows(1.0))))
    feet = guess_columns(read_table(write(tmp_path, "time,altitude,pressure\n" + rows(0.3048))))
    assert metres.columns == feet.columns == {"time": "time", "altitude": "altitude"}, "the pressure says the same as the altitude"
    assert metres.scales == {} and feet.scales == {"altitude": 0.3048} and any("feet" in note.text for note in feet.notes)


@pytest.mark.parametrize("text", [
    "t;h\n0,0;1,5\n0,1;2,5\n0,2;4,0\n",
    "t\th\n0.0\t1.5\n0.1\t2.5\n0.2\t4.0\n",
    "  t    h\n 0.0  1.5\n 0.1  2.5\n 0.2  4.0\n",
    "Altimeter 3, serial 1234\n\nflight 7\nt,h\n0.0,1.5\n0.1,2.5\n0.2,4.0\n",
    "\ufeff# t,h\n0.0,1.5\n# Event APOGEE occurred at t=0.05 seconds\n0.1,2.5\n0.2,4.0\n",
    '"t","h"\n"0.0","1.5"\n"0.1","2.5"\n"0.2","4.0"\n',
])
def test_layouts(tmp_path, text):
    table = read_table(write(tmp_path, text))
    assert table.titles == ["t", "h"]
    np.testing.assert_allclose(table.values, [[0.0, 1.5], [0.1, 2.5], [0.2, 4.0]])


def test_missing_titles_and_cells(tmp_path):
    table = read_table(write(tmp_path, "0.0,1.5,x\n0.1,,x\n0.2,4.0,x\n0.3,nan,x\n0.4,5.0,x\n0.5,6.0,x\n0.6,7.0,x\n0.7,8.0,x\n"))
    assert table.titles == ["column 1", "column 2", "column 3"]
    assert np.isnan(table.values[[1, 3], 1]).all() and np.isnan(table.values[:, 2]).all() and table.values[2, 1] == 4.0
    with pytest.raises(ValueError, match="no column 'altitude'; it has 'column 1'"):
        table.column("altitude")


def test_text_is_refused(tmp_path):
    with pytest.raises(NotALog, match="holds no table"):
        read_table(write(tmp_path, "Dear diary,\ntoday we launched a rocket.\n"))


def test_units_in_titles():
    assert title_unit("Axial Accel (Gs)") == ("axial accel", "gs") and title_unit("v_m_s") == ("v", "m/s") and title_unit("Altitude (Ft-AGL)") == ("altitude agl", "ft")
    assert title_unit("Accel(X)") == ("accel x", ""), "an axis is not a unit"
    assert scale_from_title("altitude", "alt_ft") == pytest.approx(0.3048) and scale_from_title("time.altitude", "t_ms") == 1e-3
    assert scale_from_title("vertical_speed", "Speed (km/h)") == pytest.approx(1 / 3.6) and scale_from_title("altitude", "altitude") is None
    assert scale_from_title("specific_force.z", "a [m/s\N{SUPERSCRIPT TWO}]") == 1.0
