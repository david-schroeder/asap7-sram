"""Hours of simulations that can be interrupted: every result goes into a file of its own as soon as it is there."""
import hashlib
import itertools
import json
import os
import queue
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future
from pathlib import Path


def digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


class Jobs:
    """Runs functions in `workers` threads and keeps what they return, which has to be good for JSON, in `folder`. A
    job with the name of one that is kept there does not run again."""

    def __init__(self, folder: Path, workers: int, log: Callable[[str], None]):
        self.folder, self.log = folder, log
        self.waiting: queue.PriorityQueue = queue.PriorityQueue()
        self.count = itertools.count()
        folder.mkdir(parents=True, exist_ok=True)
        for _ in range(workers):
            threading.Thread(target=self._work, daemon=True).start()

    def submit(self, rank: tuple, name: str, function: Callable, *args) -> Future:
        """Jobs with the lowest rank start first."""
        future: Future = Future()
        kept = self.folder / f"{digest(name)}.json"
        if kept.exists():
            future.set_result(json.loads(kept.read_text())["result"])
        else:
            self.waiting.put((rank, next(self.count), name, function, args, kept, future))
        return future

    def _work(self) -> None:
        while True:
            _, _, name, function, args, kept, future = self.waiting.get()
            start = time.monotonic()
            try:
                text = json.dumps({"job": name, "result": function(*args)})
                partial = kept.with_suffix(f".{os.getpid()}")
                partial.write_text(text + "\n")
                partial.replace(kept)
            except Exception as error:
                self.log(f"{name}: FAILED, {error}")
                future.set_exception(error)
            else:
                self.log(f"{name}: {time.monotonic() - start:.0f} s")
                future.set_result(json.loads(text)["result"])  # just as it comes back from the file
