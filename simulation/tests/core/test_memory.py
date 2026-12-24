import os

from ember_sim.core import memory


def test_what_this_computer_says():
    assert 1e8 < memory.free() < memory.installed() < 1e14
    assert 1e7 < memory.taken_by(os.getpid()) < memory.installed()


def test_a_process_that_takes_more_says_so():
    before = memory.taken_by(os.getpid())
    block = bytearray(b"x") * 200_000_000
    assert 1.5e8 < memory.taken_by(os.getpid()) - before < 3e8
    del block


def test_nobody_takes_nothing():
    assert memory.taken_by(2**31 - 7) == 0.0
