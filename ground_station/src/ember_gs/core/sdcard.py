"""The flight logs on the SD card of the board, and fetching them over USB."""

from __future__ import annotations

import time
import zlib

from ember_proto import messages as m

from .commander import Refused, reason
from .part import Part

SILENCE = 4.0           # s without a piece after which a download has failed


class SdCard(Part):
    def __init__(self, station) -> None:
        super().__init__(station)
        self.forget()

    @property
    def commands(self):
        return {"sd_list": self.list, "sd_download": self.download, "sd_cancel": self.cancel}

    def forget(self) -> None:
        """A log that did not arrive completely before the connection was lost is still worth a word when it is back."""
        transfer, session = getattr(self, "transfer", None), self.station.session
        if session != getattr(self, "_session", None):
            self._session, self.error = session, None
        elif transfer is not None and not transfer.unwanted:
            self.error = f"{transfer.file['name']}: the connection was lost after {transfer.received / 1e6:.1f} MB. Read the list and download it again."
        self.files: list[dict] | None = None
        self._arriving: list[dict] | None = None
        self.transfer: _Transfer | None = None
        self._busy_until = 0.0

    def outdated(self) -> None:
        """A new log changes the list, and with it the numbers that the board knows its logs by."""
        self.files = None

    @property
    def listing(self) -> bool:
        return self._arriving is not None

    @property
    def busy_lately(self) -> bool:
        """Reading the card holds up the main loop, and the status that says so comes up to a second later."""
        return self.listing or self.transfer is not None or time.monotonic() - self._busy_until < 2.5

    # --- list -----------------------------------------------------------------------------------------------------------

    def list(self) -> str:
        with self.station.changed:
            self._arriving, self.error = [], None
        try:
            # The board tries a thousand names, and does nothing else meanwhile.
            status = self.station.commander.ask(m.CmdLogList(), tries=1, timeout=10.0)
            if status is not m.AckStatus.OK:
                raise Refused(reason(status, phase=self.station.board.phase))
            with self.station.changed:
                self.files = self._arriving
            return f"{len(self.files)} log{'' if len(self.files) == 1 else 's'} on the card" if self.files else "There is no log on the card yet"
        except Refused as e:
            self.error = str(e)
            raise
        finally:
            self._arriving = None
            self._busy_until = time.monotonic()

    # --- download ------------------------------------------------------------------------------------------------------

    def download(self, index: int) -> str:
        with self.station.changed:
            file = next((file for file in self.files or [] if file["index"] == index), None)
            if file is None:
                raise Refused("This log is not in the list. Read the list of the card again.")
            transfer = self.transfer = _Transfer(file)
            self.error = None
        status = self.station.commander.ask(m.CmdLogRead(index), tries=1, timeout=3.0, until=lambda: transfer.received > 0 or self.transfer is not transfer)
        with self.station.changed:
            if status not in (m.AckStatus.OK, None) or (status is None and not transfer.received and self.transfer is transfer):
                if self.transfer is transfer:
                    self.transfer = None
                self.error = f"{file['name']}: {reason(status, phase=self.station.board.phase)}"
                raise Refused(self.error)
        return f"Downloading {file['name']}"

    def cancel(self) -> str:
        with self.station.changed:
            if self.transfer is not None:
                self.transfer.unwanted = True
        return "The board sends the rest of the log all the same; it is thrown away."

    def heard(self, message: object) -> None:
        if isinstance(message, m.LogInfo) and self._arriving is not None:
            self._arriving.append({"index": message.index, "name": message.name, "size": message.size_bytes, "flight": self._known(message.name, message.size_bytes)})
        elif isinstance(message, m.LogChunk) and self.transfer is not None and message.index == self.transfer.file["index"]:
            self.transfer.take(message)
        elif isinstance(message, m.LogEnd) and self.transfer is not None and message.index == self.transfer.file["index"]:
            transfer, self.transfer = self.transfer, None
            self._busy_until = time.monotonic()
            if not transfer.unwanted:
                self._finish(transfer, message.crc32)

    def _finish(self, transfer: _Transfer, crc32: int) -> None:
        name = transfer.file["name"]
        if problem := transfer.problem(crc32):
            self.error = f"{name}: {problem}"
            self.station.log("app", "danger", f"Download of {name} failed", problem)
            return
        try:
            flight = self.station.library.add_log(name, bytes(transfer.data), simulated=self.station.source == "sim")
        except OSError as e:
            self.error = f"{name} arrived but could not be saved: {e.strerror or e}"
            return
        transfer.file["flight"] = flight
        self.station.log("app", "ok", f"Downloaded {name}", f"{len(transfer.data) / 1e6:.1f} MB, check sum right")

    def tick(self, now: float) -> None:
        transfer = self.transfer
        if transfer is None or now - transfer.last < SILENCE:
            return
        self.transfer = None
        if not transfer.unwanted:
            self.error = f"{transfer.file['name']}: the board stopped sending after {transfer.received / 1e6:.1f} MB. Try again."

    def _known(self, name: str, size: int) -> str | None:
        return self.station.library.find_log(name, size, simulated=self.station.source == "sim")

    def view(self) -> dict:
        transfer = self.transfer
        busy = "listing" if self._arriving is not None else "downloading" if transfer is not None else None
        return {
            "files": self.files, "busy": busy, "error": self.error,
            "transfer": None if transfer is None or transfer.unwanted else {
                "index": transfer.file["index"], "name": transfer.file["name"], "received": transfer.received, "size": transfer.file["size"],
                "rate": round(transfer.rate, -3)},
        }


class _Transfer:
    """Pieces come in order; the number of each wraps around after 65536."""

    def __init__(self, file: dict) -> None:
        self.file = file
        self.data = bytearray()
        self.received = 0
        self.lost = False
        self.unwanted = False
        self.start = self.last = time.monotonic()
        self._next = 0

    def take(self, chunk: m.LogChunk) -> None:
        self.lost |= chunk.seq != self._next
        self._next = (chunk.seq + 1) & 0xFFFF
        self.received += len(chunk.data)
        self.last = time.monotonic()
        if not self.unwanted:
            self.data += chunk.data

    @property
    def rate(self) -> float:
        """Bytes per second."""
        return self.received / max(self.last - self.start, 0.05)

    def problem(self, crc32: int) -> str | None:
        if self.lost:
            return "parts of it were lost on the way. Try again."
        if self.received != self.file["size"]:
            return f"only {self.received / 1e6:.1f} of {self.file['size'] / 1e6:.1f} MB could be read. Is the card still in place?"
        if zlib.crc32(self.data) != crc32:
            return "the check sum is wrong. Try again."
        return None
