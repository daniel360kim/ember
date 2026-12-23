"""Process-wide settings of OpenCASCADE, changed only for as long as they are needed."""

from __future__ import annotations

from contextlib import contextmanager

from OCP.Interface import Interface_Static
from OCP.Message import Message


@contextmanager
def static(name: str, value: str):
    """Set a parameter of the STEP and IGES translators."""
    before = Interface_Static.CVal_s(name)
    Interface_Static.SetCVal_s(name, value)
    try:
        yield
    finally:
        Interface_Static.SetCVal_s(name, before)


@contextmanager
def quiet():
    """Keep the translators from printing to standard output; failures are raised as exceptions instead."""
    messenger = Message.DefaultMessenger_s()
    sequence = messenger.Printers()
    printers = [sequence.Value(i + 1) for i in range(sequence.Length())]
    for p in printers:
        messenger.RemovePrinter(p)
    try:
        yield
    finally:
        for p in printers:
            messenger.AddPrinter(p)
