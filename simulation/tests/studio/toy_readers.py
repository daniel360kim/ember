"""What can happen to a process that reads CAD files. The name of the "file" selects it."""

import os
import signal
import time

import numpy as np


def read(model, folder):
    return globals()[model.file.partition(".")[0]](model, folder)


def fine(model, folder):
    return {"model": model, "folder": folder, "pid": os.getpid()}


def damaged(model, folder):
    raise ValueError(f"{model.file} is not a readable STEP file")


def odd(model, folder):
    raise RuntimeError("Standard_NullObject")


def nested(model, folder):
    return nested(model, folder)


def no_kernel(model, folder):
    raise ModuleNotFoundError("working with CAD files needs 'OCP'")


def slow(model, folder):
    time.sleep(60.0)


def greedy(model, folder):
    """Takes ten megabytes a hundred times per second."""
    taken = []
    while True:
        taken.append(np.ones(10_000_000, np.uint8))
        time.sleep(0.01)


def asks_for_everything(model, folder):
    return np.ones(10**17, np.uint8)


def crash(model, folder):
    os.kill(os.getpid(), signal.SIGSEGV)


def killed(model, folder):
    """What Linux does to somebody when memory runs out."""
    os.kill(os.getpid(), signal.SIGKILL)
