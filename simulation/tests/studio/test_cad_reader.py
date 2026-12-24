"""The process that reads CAD files for the server, with readers that misbehave; see toy_readers.py. What it does with real files is in test_vehicle_api.py."""

import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
import toy_readers
from studio_support import alive, until

from ember_sim.geometry import build
from ember_sim.spec import CadModel
from ember_sim.studio import cad_reader
from ember_sim.studio.cad_reader import CadReader

FOLDER = Path("cad")


@pytest.fixture(scope="module")
def reader():
    reader = CadReader(toy_readers.read)
    yield reader
    reader.close()


def read(reader, name):
    return reader(CadModel(file=name), FOLDER)


def test_one_process_reads_one_file_after_another(reader):
    first, second = read(reader, "fine.step"), read(reader, "fine.stl")
    assert first["pid"] == second["pid"] != os.getpid()
    assert (second["model"], second["folder"]) == (CadModel(file="fine.stl"), FOLDER)


@pytest.mark.parametrize("name, said", [
    ("damaged.step", "^damaged.step is not a readable STEP file$"), ("odd.step", "^odd.step cannot be read: RuntimeError: Standard_NullObject$"),
    ("nested.step", "RecursionError"), ("asks_for_everything.glb", "^asks_for_everything.glb cannot be read: .*MemoryError: Unable to allocate"),
])
def test_what_a_reader_complains_about_is_the_fault_of_the_file(reader, name, said):
    before = read(reader, "fine.step")["pid"]
    with pytest.raises(ValueError, match=said):
        read(reader, name)
    assert read(reader, "fine.step")["pid"] == before


def test_a_missing_kernel_is_not(reader):
    with pytest.raises(ImportError, match="needs 'OCP'"):
        read(reader, "no_kernel.step")


@pytest.mark.parametrize("name, limits, said", [
    ("slow.step", {"PATIENCE": 0.3}, "slow.step takes more than 0 minutes to read"), ("greedy.step", {"MEMORY": 0.4e9}, "greedy.step takes more than 0 GB of memory to read"),
    ("crash.step", {}, "crashed on it .(signal 11, Segmentation fault|exit code 11)."),     # Windows knows no signals, only exit codes
])
def test_a_file_can_take_down_nothing_but_the_process(reader, monkeypatch, name, limits, said):
    before = read(reader, "fine.step")["pid"]
    for limit, value in limits.items():
        monkeypatch.setattr(cad_reader, limit, value)
    if "MEMORY" in limits and not cad_reader._memory(before):
        pytest.skip("nobody says here how much memory a process takes")
    with pytest.raises(ValueError, match=said):
        read(reader, name)
    monkeypatch.undo()
    until(lambda: not alive(before))
    assert read(reader, "fine.step")["pid"] != before


def test_it_comes_when_expected_and_goes_when_nobody_needs_it():
    reader = CadReader(toy_readers.read)
    reader.expect()
    waiting = reader._process.pid
    reader.expect()
    assert read(reader, "fine.step")["pid"] == waiting
    reader.retire()
    assert alive(waiting)
    reader.retire(after=-1.0)
    assert not alive(waiting)
    reader.expect()
    reader._process.kill()              # somebody else has ended it
    until(lambda: not reader._process.is_alive())
    assert read(reader, "fine.step")
    reader.close()


def test_closing_does_not_wait_for_a_file(reader):
    process = read(reader, "fine.step")["pid"]
    with ThreadPoolExecutor(1) as pool:
        reading = pool.submit(read, reader, "slow.step")
        time.sleep(0.2)
        reader.close()
        with pytest.raises(ValueError, match="crashed on it"):
            reading.result(timeout=10)
    assert not alive(process)


def test_it_ends_with_the_server(tmp_path):
    """However that ends: a process that nobody can ask anything goes by itself."""
    program = f"""
import sys
sys.path.insert(0, {os.path.dirname(__file__)!r})
import toy_readers
from pathlib import Path
from ember_sim.spec import CadModel
from ember_sim.studio.cad_reader import CadReader
if __name__ == "__main__":
    print(CadReader(toy_readers.read)(CadModel(file="fine.step"), Path("."))["pid"], flush=True)
    sys.stdin.read()
"""
    (tmp_path / "server.py").write_text(program)
    server = subprocess.Popen([sys.executable, str(tmp_path / "server.py")], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    waiting = int(server.stdout.readline())
    assert alive(waiting)
    server.kill()
    server.communicate()
    until(lambda: not alive(waiting))


def test_somebody_else_can_read_for_the_geometry(tmp_path):
    """And what went wrong with a file is not tried again."""
    asked = []

    def refuses(model, folder):
        asked.append((model.file, folder))
        raise ValueError("no")

    (tmp_path / "a.stl").write_bytes(b"a")
    with build.cad_read_by(refuses):
        for _ in range(2):
            with pytest.raises(ValueError, match="^no$"):
                build.read_cad(CadModel(file="a.stl"), tmp_path)
        assert asked == [("a.stl", tmp_path)]
        (tmp_path / "a.stl").write_bytes(b"b")
        with pytest.raises(ValueError):
            build.read_cad(CadModel(file="a.stl"), tmp_path)
        assert len(asked) == 2
    assert build._reader is build._read_here
