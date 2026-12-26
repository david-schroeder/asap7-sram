"""Setup and hold times of addr_in. The wordlines wait for clk, but the read mux of the decoded column is open between
accesses, too, and follows the address. So the bits that pick the column have their own times. Whole accesses are as
good with exactly the times that are found as with early inputs, and worse if only the row or only the column has
less. If clk opens the read mux, the column gets the setup time of the row."""
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace

import pytest
from conftest import needs_pdk, needs_sim

from asap7_sram import characterized, control, geom, macro_layout
from asap7_sram.cells import BITCELLS
from asap7_sram.circuits import MUX
from asap7_sram.macro_layout import logic, openroad
from asap7_sram.pex import tables
from asap7_sram.sim import characterize, constraints, extracted
from asap7_sram.sim.assembled import Block
from asap7_sram.sim.characterize import AT, CONSTRAINT_SLEWS, CORNERS, SPARE, TYPICAL, Worst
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


def accesses(model, c, given: dict[str, dict[str, float]]) -> dict:
    """What characterize._as_good compares, with these setup and hold times, and plenty of time for all others."""
    m = extracted.few(model, (model.bits[0], model.bits[-1]))
    near, one, other = m.words - 1, 1 << m.bits[-1], 1 << m.bits[0]
    # Neighbouring columns hold the opposite. The row stays or changes, and the column always changes
    memory = {row * MUX + c: other if c % 2 else one for row in (0, m.rows - 1) for c in range(MUX)}
    ops = [Op(a) for a in (0, MUX - 1, 0, near - MUX + 1, near, near - MUX + 1, MUX - 1, near)]
    given = {kind: dict.fromkeys(m.inputs(), PLENTY) | given.get(kind, {}) for kind in KINDS}
    return characterize._seen(extracted.simulate(m, ops, cycle=CYCLE, memory=memory, clk_slew=SLEW, slew=SLEW, **given,
                                                 **characterize._settings(c)))


@pytest.fixture(scope="module")
def runs(model, times):
    """{(corner, kind, less): the result of `accesses`}, with the setup or the hold times that were found, and `LESS`
    than that for the row or the column. (corner, None, None) has plenty of time."""
    def simulate(c, kind: str | None, less: str | None) -> dict:
        given = {}
        if kind:
            given[kind] = {n: times[c.process, kind, n] - LESS * (n == ADDRESS.get(less))
                           for n in ADDRESS.values()}
        if kind == "hold":  # which holds together with a little more than the setup time
            given["setup"] = {n: times[c.process, "setup", n] + SPARE for n in ADDRESS.values()}
        return accesses(model, c, given)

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


# --- a read mux that clk opens ---------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def late():
    """The same macro, but with WLEN as a further input of the gates that open the read mux. The wordline has no SET
    that opens it before ACT, and SENSE comes later."""
    def netlist(*args, **settings):
        n = control.control(*args, **settings)
        opening = [g for g in n.gates if g.nets.get("Y", "").startswith("yp")]
        assert [g.cell for g in opening] == ["AND2x2"] * MUX
        return replace(n, gates=[replace(g, cell="AND3x2", nets=g.nets | {"C": "wlen"}) if g in opening else g
                                 for g in n.gates])

    ly, timing = geom.new_layout(), control.Timing(sense=("AND2x2",) * 2)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(control, "_START", {128: (None,) * 4})
        patch.setattr(logic, "control", netlist)
        return extracted.model(macro_layout.build(ly, BITCELLS["111"], 16, 16, timing), ly)


def test_whether_the_read_mux_is_open_before_the_edge(model, late):
    def is_open(m) -> bool:
        part = extracted.few(m, m.bits[:1])
        return characterize._delay(part, TYPICAL, characterize.SLEW, characterize.LOAD, characterize.LONG, 2)["open"]

    assert is_open(model) and not is_open(late)


def test_column_gets_the_setup_of_the_row_if_clk_opens_the_read_mux(late):
    """On its own it could come much later than the row, but would have to stay for longer."""
    blocks, worst = [Block(late, late)], Worst(0, late.bits[:1], late.bits[0], ({},))
    at = TYPICAL.process, TYPICAL.voltage, TYPICAL.temperature, *AT, CYCLE
    i = CONSTRAINT_SLEWS.index(AT[0]), CONSTRAINT_SLEWS.index(AT[1])

    def alone() -> tuple[float, float]:
        setup = constraints.search(late, COLUMN, None, *at)[COLUMN]
        return setup, constraints.search(late, COLUMN, {COLUMN: setup + SPARE}, *at)[COLUMN]

    with ThreadPoolExecutor(characterized.JOBS) as jobs, ThreadPoolExecutor() as pool:
        def start(about: str, function, m, name: str, *settings) -> Future:
            if about.endswith(f"{AT[0]} and {AT[1]} ps, array (0, 0)"):
                return jobs.submit(function, m, name, *settings)
            other: Future = Future()  # slews that nobody looks at here
            other.set_result({name: 0.0})
            return other

        def find(name: str, row: Future | None = None) -> Future:
            return pool.submit(characterize._constraint, blocks, blocks, worst, TYPICAL, name, 300.0, 300.0, start, row)

        own, row = jobs.submit(alone), find("addr_in")
        column, row, (setup, hold) = find(COLUMN, row).result(), row.result(), own.result()
        assert column["setup"] == row["setup"] and column["slow setup"] == row["slow setup"]
        assert len({ps for line in row["setup"] for ps in line}) > 1
        found = {name: {kind: x[kind][i[0]][i[1]] for kind in KINDS}
                 for name, x in (("addr_in", row), (COLUMN, column))}
        assert setup < found[COLUMN]["setup"] - LESS and found[COLUMN]["hold"] < hold - constraints.STEP

        def given(less: float) -> dict:
            return {"setup": {n: x["setup"] + SPARE for n, x in found.items()},
                    "hold": {n: x["hold"] - less * (n == COLUMN) for n, x in found.items()}}

        good, exact, short = (jobs.submit(accesses, late, TYPICAL, x) for x in ({}, given(0), given(LESS)))
        assert good.result()["right"] and characterize._as_good(exact.result(), good.result())
        assert not characterize._as_good(short.result(), good.result())
