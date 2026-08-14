"""Protocol error types."""

from __future__ import annotations


class ProtocolError(Exception):
    """Base class for wire-protocol errors."""


class CrcError(ProtocolError):
    """Frame CRC did not match."""


class VersionError(ProtocolError):
    """Frame carried an unexpected protocol version."""


class LengthError(ProtocolError):
    """Frame or payload length out of bounds."""


class UnknownMessageError(ProtocolError):
    """Frame type has no registered message class."""


class DecodeError(ProtocolError):
    """Payload could not be decoded into a message (wrong size, bad fields)."""
