"""Results that take a while to work out and are asked for again and again."""

from __future__ import annotations

import threading
from collections import OrderedDict
from concurrent.futures import Future
from typing import Callable, Generic, TypeVar

T = TypeVar("T")


class Memo(Generic[T]):
    """The last ``size`` results by key. Requests for the same one at the same time share the work. A failure is
    not kept, because what caused it may be gone the next time."""

    def __init__(self, size: int):
        self._size = size
        self._results: OrderedDict[str, Future[T]] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: str, make: Callable[[], T]) -> T:
        with self._lock:
            result = self._results.get(key)
            if first := result is None:
                result = self._results[key] = Future()
                while len(self._results) > self._size:
                    self._results.popitem(last=False)
            else:
                self._results.move_to_end(key)
        if first:
            try:
                result.set_result(make())
            except BaseException as e:
                with self._lock:
                    if self._results.get(key) is result:
                        del self._results[key]
                result.set_exception(e)
        return result.result()
