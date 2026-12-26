"""Whole accesses of the largest arrays, with the wires that they have. Each run takes about a minute. clk is high for
120 ps only, because an access ends sooner than with a longer pulse and leaves the least time for a write."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest
from conftest import needs_pdk, needs_sim

from asap7_sram import control
from asap7_sram.control import Timing
from asap7_sram.pex.wires import LENGTHS_64, LENGTHS_128
from asap7_sram.sim import access, cycles, models
from asap7_sram.sim.cycles import Op

pytestmark = [needs_sim, needs_pdk]

COLS = 72
WIRES = {64: LENGTHS_64, 128: LENGTHS_128}
CASES = {"SS": {}, "FF": {}, "FF, RVT": {"lvt": False}, "SS, pessimistic wires": {"level": "high"},
         "SS, RVT, pessimistic wires": {"level": "high", "lvt": False}, "SS, low supply": {"vdd": 0.63},
         "FF, high supply": {"vdd": 0.77}, "FF, high supply, steady address": {"vdd": 0.77, "hold": 600.0},
         "FF, RVT, high supply, steady address": {"vdd": 0.77, "hold": 600.0, "lvt": False}}


def job(rows: int, corner: str, **more) -> cycles.Result:
    """Write a word of the row that opens last, read it back, then read the row that opens first."""
    far, near, one, other = 3, 4 * rows - 1, 1, 1 << COLS // 4 - 1
    ops, memory = [Op(far, one, we=True), Op(far), Op(near)], {far: other, near: one}
    cycle = {"SS": 900, "FF": 700}[corner] + 200 * ("vdd" in more)
    return access.simulate(ops, corner, cycle, rows, COLS, memory=memory, high=120 / cycle,
                           **{"wires": WIRES[rows], **more})


def with_one_closer() -> control.Netlist:
    """The control logic of 64 rows with a single gate that closes all address latches."""
    n = control.control(64, control.timing(64, COLS), cols=COLS)
    n.gates = [replace(g, nets={p: "closed0" if net == "closed1" else net for p, net in g.nets.items()})
               for g in n.gates if g.nets.get("Y") != "closed1"]
    return n


@pytest.fixture(scope="module")
def runs():
    models.osdi()
    jobs = {(rows, case): (rows, case[:2], more) for rows in WIRES for case, more in CASES.items()}
    jobs["one closer"] = 64, "SS", {"logic": with_one_closer(), "wires": {**LENGTHS_64, "closed0": 12.2}}
    jobs["timing of 64 rows"] = 128, "SS", {"logic": control.control(128, control.timing(64, COLS), cols=COLS)}
    two_gates = replace(control.timing(128, COLS), write=("AND2x2",) * 2)
    jobs["short write"] = 128, "SS", {"logic": control.control(128, two_gates, cols=COLS)}
    # Every gate before SENSE gets WLEN, and so SENSE falls right after it
    fast_end = replace(control.timing(128, COLS), sense=("AND3x2",) * 5)
    jobs["SENSE falls early"] = 128, "FF", {"logic": control.control(128, fast_end, cols=COLS),
                                            **CASES["FF, high supply, steady address"]}
    jobs["timing of the smallest macro"] = 64, "SS", {"logic": control.control(64, Timing(), cols=COLS)}
    with ThreadPoolExecutor(5) as pool:
        return dict(zip(jobs, pool.map(lambda j: job(j[0], j[1], **j[2]), jobs.values())))


def split(r: cycles.Result) -> float:
    return min(c.split for c in r.cycles if c.split is not None)


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("rows", WIRES)
def test_accesses(runs, rows, case):
    """At SS the bitlines are slowest, and at FF the margins between the control lines are smallest: with a high supply
    the read mux is off just 1 ps before the sense amplifier starts. If the address stays, the read mux that opens
    after the access is the one that was open before, which takes the least time."""
    r = runs[rows, case]
    assert r.ok and split(r) > (70 if "wires" in case or "supply" in case else 95), r
    assert min(r.margins.values()) > 0, r


def test_sense_has_to_fall_late_with_128_rows(runs):
    """Otherwise the read mux connects the sense amplifier to the bitlines while the wordline is still on."""
    rule = "wordline off before read mux on again"
    assert runs["SENSE falls early"].margins[rule] < 0 < runs[128, "FF, high supply, steady address"].margins[rule]


@pytest.mark.parametrize("rows", WIRES)
def test_a_write_has_time_to_spare(runs, rows):
    """Without device mismatch, so there has to be more than nothing."""
    assert min(runs[rows, case].margins[cycles.WRITTEN] for case in CASES) > 25


def test_more_rows_need_longer_to_write(runs):
    r = runs["short write"]
    assert not r.kept and r.margins[cycles.WRITTEN] < 0
    assert min(m for rule, m in r.margins.items() if rule != cycles.WRITTEN) > 0  # nothing else would show it


@pytest.mark.parametrize("rows", WIRES)
def test_lvt_cells_make_a_read_faster(runs, rows):
    assert runs[rows, "FF"].cycles[1].delay < runs[rows, "FF, RVT"].cycles[1].delay - 10


@pytest.mark.parametrize("case,most", [("timing of 64 rows", 70), ("timing of the smallest macro", 40)])
def test_more_rows_need_a_longer_chain(runs, case, most):
    assert split(runs[case]) < most, runs[case]


def test_one_gate_closes_the_latches_of_64_rows_too_late(runs):
    """The next address, 50 ps after the edge, gets through, and another cell is read and written."""
    assert not runs["one closer"].kept
