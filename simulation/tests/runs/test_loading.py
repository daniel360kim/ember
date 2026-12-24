"""What ``loading`` does to the garbage collector, according to the interpreter's own books."""

import gc
import subprocess
import sys

import pytest

from ember_sim.loading import loading


def test_what_is_loaded_once_is_never_searched():
    """In a process of its own, because this one may have loaded torch."""
    load_twice = """
import gc
from ember_sim.loading import loading

searches = lambda: [generation["collections"] for generation in gc.get_stats()]
before = searches()
with loading():
    import torch
    assert searches() == before
kept = gc.get_freeze_count()
assert gc.isenabled() and kept > 100_000
with loading():
    assert gc.isenabled()
assert gc.get_freeze_count() == kept
"""
    subprocess.run([sys.executable, "-c", load_twice], check=True)


def test_a_failure_leaves_the_collector_as_it_was(monkeypatch):
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    with pytest.raises(ImportError), loading():
        assert not gc.isenabled()
        raise ImportError
    assert gc.isenabled()
    gc.unfreeze()
