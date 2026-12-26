"""The four steps of a characterization, with quick stand-ins for everything that extracts or simulates. Whether they
run in one process or in several, and with or without an interruption, the result is the same file, and nothing of
another layout or of other code gets into it."""
import json
import multiprocessing
import os
import signal
import threading
import time
from types import SimpleNamespace as Namespace

import pytest

from asap7_sram import characterized, config, steps
from asap7_sram.characterized import Stale
from asap7_sram.sim import assembled, characterize

# The threads of finished runs only wait for jobs that never come, so a fork is safe
pytestmark = pytest.mark.filterwarnings("ignore:.*multi-threaded, use of fork:DeprecationWarning")
CORNERS = [c.process for c in characterize.CORNERS]
WORST = characterize.Worst(0, (1, 5), 5, ({"wd_in": {"setup": (0, 3), "hold": (1, 2)}},))
BUILT = Namespace(cell=Namespace(name="asram_test"))


@pytest.fixture
def world(tmp_path, monkeypatch):
    """`layout` and `code` are what the fingerprints say, `calls` what has run in this process, and `at(process)` is
    called in the simulation of a corner."""
    w = Namespace(layout="1", code="1", calls=[], at=lambda process: None, file=tmp_path / "asram_test.json",
                  folder=tmp_path / "characterize" / "asram_test")

    def blocks(built, layout, level="nominal"):
        w.calls.append(level)
        return [level, w.layout]

    def survey(nominal, start):
        assert nominal[0] == "nominal"
        return start("bits", lambda: w.calls.append("survey") or WORST).result()

    def measure(nominal, high, worst, c, start):
        assert (nominal[0], high[0], worst) == ("nominal", "high", WORST)

        def simulate():
            w.at(c.process)
            w.calls.append(c.process)
            return {"delay": c.voltage / 3, "table": [[1.23456, 2.0], [3.0, float(nominal[1])]]}

        return start("everything", simulate).result()

    monkeypatch.setattr(config, "BUILD", tmp_path)
    monkeypatch.setattr(characterized, "file", lambda built: w.file)
    monkeypatch.setattr(characterized, "surroundings", lambda: {"code": w.code})
    monkeypatch.setattr(characterized, "fingerprint", lambda *_: {"layout": w.layout, "code": w.code})
    monkeypatch.setattr(assembled, "blocks", blocks)
    monkeypatch.setattr(characterize, "survey", survey)
    monkeypatch.setattr(characterize, "measure", measure)
    return w


def run():
    return characterized.run(BUILT, None, lambda text: None).read_bytes()


def apart(function, *args) -> int:
    """The exit code of a process that only does this."""
    process = multiprocessing.get_context("fork").Process(target=function, args=args)
    process.start()
    process.join(60)
    return process.exitcode


def test_run_does_every_step_once(world):
    text = run()
    found = json.loads(text)
    assert text.endswith(b"}\n")
    assert sorted(world.calls) == sorted(["nominal", "high", "survey", *CORNERS])
    assert found["fingerprint"] == {"layout": "1", "code": "1"} and list(found["corners"]) == ["TT", "SS", "FF"]
    assert found["corners"]["SS"] == {"conditions": {"process": "SS", "voltage": 0.63, "temperature": 100.0},
                                      "delay": 0.21, "table": [[1.235, 2.0], [3.0, 1.0]]}
    world.calls.clear()
    assert json.loads(run()) == found and not world.calls


def test_steps_in_processes_of_their_own_give_the_same_file(world, tmp_path):
    whole = run()
    models, worst, out = tmp_path / "a" / "models.pickle", tmp_path / "a" / "worst.json", tmp_path / "a" / "out.json"
    parts = [tmp_path / "a" / f"{process}.json" for process in CORNERS]
    todo = [(steps.extract, BUILT, None, models), (steps.survey, models, worst, 2),
            *((steps.corner, models, worst, *pair, 2) for pair in zip(CORNERS, parts)), (steps.combine, parts, out)]
    world.calls.clear()
    assert [apart(*step) for step in todo] == [0] * len(todo) and not world.calls
    assert out.read_bytes() == whole
    steps.combine(parts[::-1], out)
    assert out.read_bytes() == whole


def test_run_that_is_killed_between_two_corners_goes_on_there(world):
    whole = run()
    for path in (world.file, *world.folder.iterdir()):
        path.unlink()

    def kill(process: str) -> None:
        while process != "TT" and "TT" not in (world.file.read_text() if world.file.exists() else ""):
            time.sleep(0.01)
        if process != "TT":
            os.kill(os.getpid(), signal.SIGKILL)

    world.at = kill
    assert apart(run) == -signal.SIGKILL
    assert list(json.loads(world.file.read_text())["corners"]) == ["TT"]
    assert {p.name for p in world.folder.iterdir()} == {"models.pickle", "worst.json", "TT.json"}

    world.at = lambda process: None
    world.calls.clear()
    assert run() == whole and sorted(world.calls) == ["FF", "SS"]


@pytest.mark.parametrize("part", ["layout", "code"])
def test_nothing_of_another_layout_or_other_code_is_used(world, part):
    run()
    models, worst, tt = (world.folder / name for name in ("models.pickle", "worst.json", "TT.json"))
    old = tt.read_bytes()
    setattr(world, part, "2")
    out = world.folder / "x.json"
    if part == "code":
        for step in ((steps.survey, models, out, 1), (steps.corner, models, worst, "TT", out, 1),
                     (steps.combine, [tt], out)):
            with pytest.raises(Stale, match="was made with another code"):
                step[0](*step[1:])
    else:  # the models are new, but not the rest
        steps.extract(BUILT, None, models)
        with pytest.raises(Stale, match="belongs to other models"):
            steps.corner(models, worst, "TT", out, 1)
    assert not out.exists()

    world.calls.clear()
    found = json.loads(run())
    assert {"survey", *CORNERS} <= set(world.calls) and found["fingerprint"][part] == "2"
    if part == "layout":
        assert found["corners"]["TT"]["table"][1][1] == 2.0
        tt.write_bytes(old)
        with pytest.raises(Stale, match="do not belong together"):
            steps.combine([tt, world.folder / "SS.json"], out)


def test_a_step_never_starts_more_simulations_than_it_may(world, monkeypatch, tmp_path):
    running, most, lock = [0], [0], threading.Lock()

    def simulate():
        with lock:
            running[0] += 1
            most[0] = max(most[0], running[0])
        time.sleep(0.02)
        with lock:
            running[0] -= 1

    def survey(nominal, start):
        for future in [start(str(i), simulate) for i in range(12)]:
            future.result()
        return WORST

    monkeypatch.setattr(characterize, "survey", survey)
    steps.extract(BUILT, None, tmp_path / "m.pickle")
    for jobs in (1, 3):
        most[0] = 0
        steps.survey(tmp_path / "m.pickle", tmp_path / "w.json", jobs, lambda text: None)
        assert most[0] == jobs
