"""What a flight would be, while somebody is still at its settings.

A preview is the nominal flight of a mission, the same to the last digit as that of a run with one
flight, but computed in the server and without a trace on the disk. All previews share one thread,
so they never take more than one core and leave the others to the browser and to jobs. A request
whose client has hung up, because it has a newer one, is dropped.
"""

from __future__ import annotations

import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
from typing import TYPE_CHECKING, Callable

import numpy as np

from ..runs import RunStore
from ..spec import DispersionSpec, MissionSpec
from . import container
from .configs import ConfigError, buildable
from .memo import Memo
from .simulators import simulator, vehicle_key

if TYPE_CHECKING:
    from ..sim.result import Flight

CHANNELS = ("position", "speed", "tilt")
SAMPLES = 1000  # more would not be seen
PATIENCE = 10.0  # s of processor time after which a flight is given up; others may keep the computer busy


class TooSlow(Exception):
    """The flight takes too long to be computed in passing."""


class Previews:
    def __init__(self, store: RunStore):
        self._store = store
        self._thread = ThreadPoolExecutor(1, thread_name_prefix="previews")
        self._closed = threading.Event()
        self._answers: Memo[bytes] = Memo(64)

    def get_ready(self) -> None:
        """Load what flights need, which takes seconds, in the background."""
        def load() -> None:
            from ..sim.mission import prepare

            prepare()

        self._thread.submit(load)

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
        from ..sim.flight import FlightStopped

        dropped = lambda: hung_up() or self._closed.is_set()  # noqa: E731
        if dropped():
            return None
        nominal = mission.model_copy(update={"name": "", "flights": 1, "dispersions": DispersionSpec(enabled=False), "controller": self._located(mission)})
        with buildable():
            key = f"{vehicle_key(mission.vehicle)} {nominal.model_dump_json(exclude={'vehicle'})}"
            compute = lambda: container.flight_message(_outline(self._fly(nominal, dropped)))  # noqa: E731
            try:
                return self._answers.get(key, compute) if _is_all_said(nominal) else compute()
            except FlightStopped:
                return None

    def _located(self, mission: MissionSpec):
        """The controller. A policy named by its run gets the path of its checkpoint, because only the server knows its folder of runs."""
        if mission.controller.type != "policy":
            return mission.controller
        from ..learn.policy import checkpoint_path

        try:
            return mission.controller.model_copy(update={"checkpoint": str(checkpoint_path(mission.controller.checkpoint, self._store))})
        except FileNotFoundError as e:
            raise ConfigError.at("controller.checkpoint", str(e)) from None

    @staticmethod
    def _fly(mission: MissionSpec, dropped: Callable[[], bool]) -> "Flight":
        from ..core.params import EpisodeParams
        from ..sim.flight import FlightStopped

        sim = simulator(mission)
        like, end = sim.vehicle.plant.mass.air_mass, time.thread_time() + PATIENCE
        try:
            return sim.fly(EpisodeParams.nominal(1, device=like.device, dtype=like.dtype), seed=mission.seed, should_stop=lambda: dropped() or time.thread_time() > end)[0]
        except FlightStopped:
            if dropped():
                raise
            raise TooSlow(f"this flight takes more than {PATIENCE:.0f} s to compute, too long for a preview") from None


def _is_all_said(mission: MissionSpec) -> bool:
    """Whether the flight depends on nothing but the mission and its vehicle. Networks and firmware are files that others may be writing."""
    return mission.controller.type not in ("policy", "firmware")


def _outline(flight: "Flight") -> "Flight":
    """As much of a flight as it takes to draw its path."""
    count = len(flight.time)
    events = np.searchsorted(flight.time, [e.time for e in flight.events])
    kept = np.unique(np.concatenate([np.arange(0, count, 1 + count // SAMPLES), events, [count - 1]]).clip(0, max(count - 1, 0)).astype(int))
    return replace(flight, time=flight.time[kept], data={name: flight.data[name][kept] for name in CHANNELS if name in flight.data})
