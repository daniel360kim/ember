"""Remarks about a result, for the people who read it and for the programs that show it."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Note:
    key: str        # what it is about, by which a program can tell it from others; it stays when the sentence changes
    text: str       # a sentence without a capital letter and a full stop
