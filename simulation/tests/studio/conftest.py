import copy
import sys
from pathlib import Path

import pytest
from starlette.testclient import TestClient
from studio_support import ADDRESS, VEHICLE

from ember_sim.studio import processes
from ember_sim.studio.app import create_app
from ember_sim.studio.workspace import Workspace


@pytest.fixture
def vehicle():
    return copy.deepcopy(VEHICLE)


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    """An empty workspace, whose jobs are those of toy_jobs.py."""
    monkeypatch.delenv("EMBER_RUNS", raising=False)
    monkeypatch.setenv("EMBER_MOTOR_PATH", "")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setattr(processes, "JOB_COMMAND", (sys.executable, str(Path(__file__).with_name("toy_jobs.py"))))
    return Workspace(tmp_path / "workspace")


@pytest.fixture
def app(workspace):
    return create_app(workspace, max_jobs=1)


@pytest.fixture
def client(app):
    with TestClient(app, base_url=ADDRESS) as client:
        yield client
