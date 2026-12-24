"""What a flight would be, while somebody is still at its settings.

A preview is the nominal flight of a mission, the same to the last digit as that of a run with one
flight, but computed in the server and without a trace on the disk. All previews share one thread,
so they never take more than one core and leave the others to the browser and to jobs. A request
whose client has hung up, because it has a newer one, is dropped.
"""

from __future__ import annotations

import pkgutil
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import suppress
from dataclasses import replace
from importlib import import_module
from typing import TYPE_CHECKING, Callable

import numpy as np

from ..core.memo import Memo
from ..loading import loading
from ..runs import RunStore
from ..spec import DispersionSpec, MissionSpec
from . import container
from .configs import buildable
from .loops import located
from .simulators import simulator, vehicle_key

if TYPE_CHECKING:
    from ..sim.result import Flight

CHANNELS = ("position", "speed", "tilt")
SAMPLES = 1000  # more would not be seen
RECORDED = 600_000  # samples at most on the way there; each takes 1.5 kB for a while, and the server has more to lose than a job
PATIENCE = 10.0  # s of processor time after which a flight is given up; others may keep the computer busy


class TooSlow(Exception):
    """The flight takes too long to be computed in passing."""


class Previews:
    def __init__(self, store: RunStore):
        self._store = store
        self._thread = ThreadPoolExecutor(1, thread_name_prefix="previews")
        self._loading: threading.Thread | None = None
        self._closed = threading.Event()
        self._answers: Memo[bytes] = Memo(64)

    def get_ready(self) -> None:
        """Load the physics, which takes seconds, in the background. A server that is ended meanwhile does not wait for it."""
        def load() -> None:
            with loading():
                from ..sim.mission import prepare
                _load_all_packages()
            with suppress(RuntimeError):  # it has been ended
                self._thread.submit(prepare)

        self._loading = threading.Thread(target=load, daemon=True)
        self._loading.start()

    def wait(self) -> None:
        """Until the physics is loaded, if somebody has begun with it."""
        if self._loading:
            self._loading.join()

    def fly(self, mission: MissionSpec, hung_up: Callable[[], bool]) -> "Future[bytes | None]":
        """The flight as an EMB1 message, or None if nobody wants it any more.

        Args:
            mission: with its vehicle inline and absolute file names.
            hung_up: looked at now and then, from another thread.
        """
        return self._thread.submit(self._answer, mission, hung_up)

    def close(self) -> None:
        self._closed.set()
        self._thread.shutdown(cancel_futures=True)

    # -- in the thread ------------------------------------------------------------------

    def _answer(self, mission: MissionSpec, hung_up: Callable[[], bool]) -> bytes | None:
        dropped = lambda: hung_up() or self._closed.is_set()  # noqa: E731
        while self._loading and self._loading.is_alive() and not dropped():  # two threads must not load the same modules
            self._loading.join(0.1)
        if dropped():
            return None
        from ..sim.flight import FlightStopped

        s = mission.simulation
        nominal = mission.model_copy(update={
            "name": "", "flights": 1, "dispersions": (mission.dispersions or DispersionSpec()).corrections, "controller": located(mission.controller, self._store),
            "simulation": s.model_copy(update={"output_rate": min(s.output_rate, RECORDED / s.t_max)}),
        })
        with buildable():
            key = f"{vehicle_key(mission.vehicle)} {nominal.model_dump_json(exclude={'vehicle'})}"
            compute = lambda: container.flight_message(_outline(self._fly(nominal, dropped)))  # noqa: E731
            try:
                return self._answers.get(key, compute) if _is_all_said(nominal) else compute()
            except FlightStopped:
                return None

    @staticmethod
    def _fly(mission: MissionSpec, dropped: Callable[[], bool]) -> "Flight":
        from ..sim.flight import FlightStopped
        from ..sim.mission import drawn_for

        with simulator(mission) as sim:
            end = time.thread_time() + PATIENCE
            try:
                return sim.fly(drawn_for(mission, sim), seed=mission.seed, should_stop=lambda: dropped() or time.thread_time() > end)[0]
            except FlightStopped:
                if dropped():
                    raise
                raise TooSlow(f"this flight takes more than {PATIENCE:.0f} s to compute, too long for a preview") from None


def _load_all_packages() -> None:
    """Of this program. While one thread loads a package and another one a module in it, each waits for the other, and Python
    ends that with an error. Requests are answered in many threads, which load what they need when they first need it."""
    top = __package__.partition(".")[0]
    for module in pkgutil.walk_packages(import_module(top).__path__, f"{top}."):
        if module.ispkg:
            import_module(module.name)


def _is_all_said(mission: MissionSpec) -> bool:
    """Whether the flight depends on nothing but the mission and its vehicle. Networks and firmware are files that others may be writing."""
    return mission.controller.type not in ("policy", "firmware")


def _outline(flight: "Flight") -> "Flight":
    """As much of a flight as it takes to draw its path."""
    count = len(flight.time)
    events = np.searchsorted(flight.time, [e.time for e in flight.events])
    kept = np.unique(np.concatenate([np.arange(0, count, 1 + count // SAMPLES), events, [count - 1]]).clip(0, max(count - 1, 0)).astype(int))
    return replace(flight, time=flight.time[kept], data={name: flight.data[name][kept] for name in CHANNELS if name in flight.data})
