"""Many simulations, a few at a time, with the most urgent ones first."""
import itertools
import queue
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future


class Jobs:
    """Runs functions in `workers` threads."""

    def __init__(self, workers: int, log: Callable[[str], None]):
        self.log, self.count = log, itertools.count()
        self.waiting: queue.PriorityQueue = queue.PriorityQueue()
        for _ in range(workers):
            threading.Thread(target=self._work, daemon=True).start()

    def submit(self, rank: tuple, name: str, function: Callable, *args) -> Future:
        """Jobs with the lowest rank start first. `name` is for the log."""
        future: Future = Future()
        self.waiting.put((rank, next(self.count), name, function, args, future))
        return future

    def _work(self) -> None:
        while True:
            _, _, name, function, args, future = self.waiting.get()
            start = time.monotonic()
            try:
                result = function(*args)
            except Exception as error:
                self.log(f"{name}: FAILED, {error}")
                future.set_exception(error)
            else:
                self.log(f"{name}: {time.monotonic() - start:.0f} s")
                future.set_result(result)
