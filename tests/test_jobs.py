"""Long characterizations can be interrupted: finished jobs are kept, failed and unfinished ones run again."""
import threading

import pytest

from asap7_sram.characterized.jobs import Jobs


def test_finished_jobs_do_not_run_again(tmp_path):
    calls, lines = [], []

    def job(x):
        calls.append(x)
        return {"a": [x, float("inf")]}

    for _ in range(2):
        jobs = Jobs(tmp_path, 2, lines.append)
        assert [jobs.submit((0,), f"job {x}", job, x).result(5) for x in (1, 2)] == [{"a": [x, float("inf")]} for x in (1, 2)]
    assert sorted(calls) == [1, 2] and len(lines) == 2


def test_failed_jobs_run_again(tmp_path):
    lines = []
    with pytest.raises(ZeroDivisionError):
        Jobs(tmp_path, 1, lines.append).submit((0,), "x", lambda: 1 / 0).result(5)
    assert "FAILED" in lines[0] and not list(tmp_path.iterdir())
    assert Jobs(tmp_path, 1, lines.append).submit((0,), "x", lambda: 1).result(5) == 1


def test_the_lowest_rank_goes_first(tmp_path):
    jobs, go, order = Jobs(tmp_path, 1, lambda text: None), threading.Event(), []
    started = jobs.submit((0,), "blocks the only worker", go.wait)
    waiting = [jobs.submit(rank, str(rank), order.append, rank) for rank in ((1, True), (0, True), (1, False), (0, False))]
    go.set()
    for f in (started, *waiting):
        f.result(5)
    assert order == [(0, False), (0, True), (1, False), (1, True)]
