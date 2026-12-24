"""The process that reads CAD files for the server, with readers that misbehave; see toy_readers.py. What it does with real files is in test_vehicle_api.py."""

import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import pytest
import toy_readers
from studio_support import alive, until

from ember_sim.core import memory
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


@pytest.mark.parametrize("name, limits, error, said", [
    ("slow.step", {"PATIENCE": 0.3}, TimeoutError, "slow.step takes more than 0 minutes to read, .* If it is not damaged,"),
    ("greedy.step", {"MEMORY": 0.4e9}, ValueError, "greedy.step takes more than 0 GB of memory to read"),
    ("crash.step", {}, ValueError, "crashed on it .(signal 11, Segmentation fault|exit code 11)."),     # Windows knows no signals, only exit codes
    pytest.param("killed.step", {}, OSError, "killed.step was not read: .* ran out of memory", marks=pytest.mark.skipif(os.name == "nt", reason="there is no such signal")),
])
def test_a_file_can_take_down_nothing_but_the_process(reader, monkeypatch, name, limits, error, said):
    before = read(reader, "fine.step")["pid"]
    for limit, value in limits.items():
        monkeypatch.setattr(cad_reader, limit, value)
    if "MEMORY" in limits and not memory.taken_by(before):
        pytest.skip("nobody says here how much memory a process takes")
    with pytest.raises(error, match=said):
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


def test_a_process_that_could_not_start_is_tried_again(monkeypatch):
    """Memory may have been short for a moment."""
    def refuse(self):
        raise OSError(12, "Cannot allocate memory")

    reader = CadReader(toy_readers.read)
    with monkeypatch.context() as short_of_memory:
        short_of_memory.setattr("multiprocessing.context.SpawnProcess.start", refuse)
        reader.expect()
        with pytest.raises(OSError, match="Cannot allocate memory"):
            read(reader, "fine.step")
        reader.retire(after=-1.0)
    assert read(reader, "fine.step")
    reader.close()


def test_closing_waits_for_no_file():
    """Neither for the one that is read nor for those whose turn would come then."""
    reader = CadReader(toy_readers.read)
    process = read(reader, "fine.step")["pid"]
    with ThreadPoolExecutor(2) as pool:
        reading = [pool.submit(read, reader, "slow.step") for _ in range(2)]
        time.sleep(0.2)
        reader.close()
        for file in reading:
            with pytest.raises(OSError, match="ended from outside|shutting down"):
                file.result(timeout=10)
    until(lambda: not alive(process))
    reader.expect()
    assert not reader._process.is_alive()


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


@pytest.fixture
def geometry(tmp_path):
    """``read_cad`` as in the server, with toys for files; and the files that were read."""
    read = []

    def reader(model, folder):
        read.append(model.file)
        return toy_readers.read(model, folder)

    def get(name, content=b""):
        (tmp_path / name).write_bytes(content)
        return build.read_cad(CadModel(file=name), tmp_path)

    with build.cad_read_by(reader):
        yield SimpleNamespace(get=get, read=read, folder=tmp_path)
    assert build._reader is build._read_here


def test_what_is_wrong_with_a_file_is_remembered(geometry):
    for content, times in ((b"a", 1), (b"a", 1), (b"b", 2)):
        with pytest.raises(ValueError, match="^damaged.step is not a readable STEP file$"):
            geometry.get("damaged.step", content)
        assert len(geometry.read) == times


def test_what_may_go_better_next_time_is_not(geometry, monkeypatch):
    def late(model, folder):
        raise TimeoutError("the computer was busy")

    monkeypatch.setattr(toy_readers, "busy", late, raising=False)
    with pytest.raises(OSError, match="the computer was busy"):
        geometry.get("busy.step")
    monkeypatch.setattr(toy_readers, "busy", toy_readers.fine)
    assert geometry.get("busy.step")


def test_a_file_that_is_not_there_is_no_work_for_a_reader(geometry):
    with pytest.raises(FileNotFoundError, match="^CAD file not found: .*gone.step$"):
        build.read_cad(CadModel(file="gone.step"), geometry.folder)
    assert geometry.read == []


def test_a_file_that_takes_long_holds_up_nobody_else(geometry, monkeypatch):
    """The Studio goes on with the vehicle on screen while somebody imports another one."""
    begun, over = Event(), Event()

    def long(model, folder):
        begun.set()
        assert over.wait(10.0)
        return toy_readers.fine(model, folder)

    monkeypatch.setattr(toy_readers, "long", long, raising=False)
    known = geometry.get("fine.step")
    with ThreadPoolExecutor(1) as pool, ThreadPoolExecutor(1) as others:
        reading = pool.submit(geometry.get, "long.step")
        assert begun.wait(10.0)
        try:
            assert others.submit(geometry.get, "fine.step").result(5.0) is known
        finally:
            over.set()
        assert reading.result(10.0)["model"].file == "long.step"
