"""Setup and hold times of ce_in in a macro of two banks. There it has no latch of its own, so an access that has
started only goes on because ACT holds itself. Whole accesses work with exactly the times that the views would have,
and not with less."""
from concurrent.futures import ThreadPoolExecutor

import pytest
from conftest import needs_pdk, needs_sim

from asap7_sram import characterized, geom
from asap7_sram.cells import BITCELLS
from asap7_sram.macro_layout import assembly, openroad
from asap7_sram.pex import tables
from asap7_sram.sim import assembled, characterize, constraints, extracted
from asap7_sram.sim.characterize import CORNERS, SPARE
from asap7_sram.sim.cycles import Op

pytestmark = [needs_pdk, needs_sim, pytest.mark.skipif(not openroad.available(), reason="openroad not on PATH"),
              pytest.mark.skipif(not tables.available(), reason="capacitance tables not found, set ORFS")]
CYCLE, SLEW = 1100, 80.0
EXTREMES = [c for c in CORNERS if c.process != "TT"]
NAMES = ("ce_in", constraints.PICKED)
OFF = characterized.CONSTRAINT + 15  # ps less than in the views


@pytest.fixture(scope="module")
def model():
    ly = geom.new_layout()
    built = assembly.build(ly, BITCELLS["111"], 128, 2, number=2, count=1)
    return assembled.blocks(built, ly)[0].far


@pytest.fixture(scope="module")
def times(model):
    """{(corner, input): (setup, hold)} as they are found"""
    def search(job) -> tuple[float, float]:
        c, name = job
        at = c.process, c.voltage, c.temperature, SLEW, SLEW, CYCLE
        setup = constraints.search(model, name, None, *at)[name]
        return setup, constraints.search(model, name, {name: setup + SPARE}, *at)[name]

    jobs = [(c, name) for c in EXTREMES for name in NAMES]
    with ThreadPoolExecutor(characterized.JOBS) as pool:
        return {(c.process, name): t for (c, name), t in zip(jobs, pool.map(search, jobs))}


@pytest.fixture(scope="module")
def runs(model, times):
    """{(corner, change): result} with the times in the views, with `OFF` less "setup" or "hold", or "plenty" of both"""
    far, near, full = 0, model.words - 1, model.full
    ops = [Op(far, full, we=True), Op(far), Op(far, ce=False), Op(near), Op(far, ce=False), Op(far),
           Op(near, 0, we=True), Op(far, ce=False), Op(near)]

    def simulate(c, change: str):
        given = {kind: {n: 100.0 if n != "ce_in" or change == "plenty" else
                        t + characterized.CONSTRAINT - OFF * (kind == change) for n in model.pins()}
                 for kind, t in zip(("setup", "hold"), times[c.process, "ce_in"])}
        return extracted.simulate(model, ops, cycle=CYCLE, memory={far: 0, near: 1}, clk_slew=SLEW, slew=SLEW, **given,
                                  **characterize._settings(c))

    with ThreadPoolExecutor(characterized.JOBS) as pool:
        jobs = {(c.process, change): pool.submit(simulate, c, change)
                for c in EXTREMES for change in ("", "setup", "hold", "plenty")}
        return {k: f.result() for k, f in jobs.items()}


def works(runs, corner: str, change: str) -> bool:
    """Everything is right, and no output comes later than the search for the times allows."""
    r, best = runs[corner, change], runs[corner, "plenty"]
    return best.ok and r.ok and all(
        a.delay <= b.delay + constraints.LATE for a, b in zip(r.cycles, best.cycles) if b.delay)


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("corner", [c.process for c in EXTREMES])
def test_fakeram_asks_for_more(times, corner, name):
    """50 ps of hold. The times do not depend on edges that may come at any time, such as the end of SET."""
    assert times[corner, name][1] + characterized.CONSTRAINT < 50


@pytest.mark.parametrize("corner", [c.process for c in EXTREMES])
def test_accesses_work_with_the_times_in_the_views(runs, corner):
    assert works(runs, corner, ""), runs[corner, ""]


@pytest.mark.parametrize("less", ["setup", "hold"])
@pytest.mark.parametrize("corner", [c.process for c in EXTREMES])
def test_accesses_fail_or_are_late_with_less(runs, corner, less):
    assert runs[corner, "plenty"].ok and not works(runs, corner, less), runs[corner, less]
