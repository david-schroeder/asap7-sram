"""The order of many simulations, and what happens when one fails."""
import threading

import pytest

from asap7_sram.characterized.jobs import Jobs


def test_the_lowest_rank_goes_first():
    jobs, go, order = Jobs(1, lambda text: None), threading.Event(), []
    started = jobs.submit((0,), "blocks the only worker", go.wait)
    ranks = (1, True), (0, True), (1, False), (0, False)
    waiting = [jobs.submit(rank, str(rank), order.append, rank) for rank in ranks]
    go.set()
    for f in (started, *waiting):
        f.result(5)
    assert order == [(0, False), (0, True), (1, False), (1, True)]


def test_a_failed_job_does_not_stop_the_others():
    lines = []
    jobs = Jobs(1, lines.append)
    failed, fine = jobs.submit((0,), "x", lambda: 1 / 0), jobs.submit((1,), "y", lambda: 1)
    with pytest.raises(ZeroDivisionError):
        failed.result(5)
    assert fine.result(5) == 1 and "x: FAILED" in lines[0]
