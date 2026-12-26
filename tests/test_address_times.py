"""Setup and hold times of addr_in. The wordlines wait for clk, but the read mux of the decoded column is open between
accesses, too, and follows the address. So the bits that pick the column have their own times. Whole accesses are as
good with exactly the times that are found as with early inputs, and worse if only the row or only the column has
less."""
from concurrent.futures import ThreadPoolExecutor

import pytest
from conftest import needs_pdk, needs_sim

from asap7_sram import characterized, geom, macro_layout
from asap7_sram.cells import BITCELLS
from asap7_sram.circuits import MUX
from asap7_sram.macro_layout import openroad
from asap7_sram.pex import tables
from asap7_sram.sim import characterize, constraints, extracted
from asap7_sram.sim.characterize import CORNERS, SPARE
from asap7_sram.sim.cycles import Op
from asap7_sram.sim.extracted import COLUMN

pytestmark = [needs_pdk, needs_sim, pytest.mark.skipif(not openroad.available(), reason="openroad not on PATH"),
              pytest.mark.skipif(not tables.available(), reason="capacitance tables not found, set ORFS")]
CYCLE, SLEW, PLENTY = 900, 80.0, 150.0  # ps
LESS = 15  # ps
ADDRESS = {"row": "addr_in", "column": COLUMN}
KINDS = "setup", "hold"
each = pytest.mark.parametrize("corner", [c.process for c in CORNERS])
kinds = pytest.mark.parametrize("kind", KINDS)


@pytest.fixture(scope="module")
def model():
    ly = geom.new_layout()
    return extracted.model(macro_layout.build(ly, BITCELLS["111"], 16, 16), ly)


@pytest.fixture(scope="module")
def times(model):
    """{(corner, "setup" or "hold", input): ps} as they are found"""
    def search(case) -> dict[tuple[str, str, str], float]:
        c, name = case
        at = c.process, c.voltage, c.temperature, SLEW, SLEW, CYCLE
        setup = constraints.search(model, name, None, *at)[name]
        hold = constraints.search(model, name, {name: setup + SPARE}, *at)[name]
        return {(c.process, "setup", name): setup, (c.process, "hold", name): hold}

    with ThreadPoolExecutor(characterized.JOBS) as pool:
        return {k: ps for found in pool.map(search, ((c, n) for c in CORNERS for n in ADDRESS.values()))
                for k, ps in found.items()}


@pytest.fixture(scope="module")
def runs(model, times):
    """{(corner, kind, less): what characterize._as_good compares}, with the setup or the hold times that were found,
    and `LESS` than that for the row or the column. (corner, None, None) has plenty of time."""
    m = extracted.few(model, (model.bits[0], model.bits[-1]))
    near, one, other = m.words - 1, 1 << m.bits[-1], 1 << m.bits[0]
    # Neighbouring columns hold the opposite. The row stays or changes, and the column always changes
    memory = {row * MUX + c: other if c % 2 else one for row in (0, m.rows - 1) for c in range(MUX)}
    ops = [Op(a) for a in (0, MUX - 1, 0, near - MUX + 1, near, near - MUX + 1, MUX - 1, near)]

    def simulate(c, kind: str | None, less: str | None) -> dict:
        given = {k: dict.fromkeys(m.inputs(), PLENTY) for k in KINDS}
        if kind:
            given[kind] |= {n: times[c.process, kind, n] - LESS * (n == ADDRESS.get(less)) for n in ADDRESS.values()}
        if kind == "hold":  # which holds together with a little more than the setup time
            given["setup"] |= {n: times[c.process, "setup", n] + SPARE for n in ADDRESS.values()}
        return characterize._seen(extracted.simulate(m, ops, cycle=CYCLE, memory=dict(memory), clk_slew=SLEW, slew=SLEW,
                                                     **given, **characterize._settings(c)))

    cases = [(None, None), *((kind, less) for kind in KINDS for less in (None, *ADDRESS))]
    with ThreadPoolExecutor(characterized.JOBS) as pool:
        jobs = {(c.process, *case): pool.submit(simulate, c, *case) for c in CORNERS for case in cases}
        return {k: f.result() for k, f in jobs.items()}


@kinds
@each
def test_accesses_are_as_good_with_the_times_that_are_found(runs, corner, kind):
    good, found = runs[corner, None, None], runs[corner, kind, None]
    assert good["right"] and characterize._as_good(found, good), (good, found)


@pytest.mark.parametrize("less", ADDRESS)
@kinds
@each
def test_accesses_are_worse_if_only_the_row_or_the_column_has_less_time(runs, corner, kind, less):
    good, worse = runs[corner, None, None], runs[corner, kind, less]
    assert good["right"] and not characterize._as_good(worse, good), (good, worse)
