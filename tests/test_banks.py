"""Banks: their logic, and whole accesses at transistor level."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest
from conftest import needs_pdk, needs_sim
from test_control import settle

from asap7_sram import banks, control
from asap7_sram.banks import Bank
from asap7_sram.pex.wires import LENGTHS_64
from asap7_sram.sim import banks as sim
from asap7_sram.sim.access import Op

BANKS = [Bank(k, count) for count in (2, 4) for k in range(count)]


# --- gate level ----------------------------------------------------------------------------------

@needs_pdk
@pytest.mark.parametrize("bank", BANKS, ids=str)
def test_an_access_starts_in_the_addressed_bank_only(bank):
    n, first = banks.control_logic(16, bank), 6
    for address in range(bank.count << first):
        for ce in (0, 1):
            pins = {f"addr{i}": address >> i & 1 for i in range(first + bank.address_bits)}
            v = settle(n, {"VDD": 1, "wen": 1, "actn": 1, "donen": 1, "again": 1, "clk": 0, "ce": ce, "we": 0, **pins})
            assert v["pick"] == (ce and address >> first == bank.index)
            assert not v["act"]
            assert settle(n, {**v, "clk": 1}, ("s0",))["act"] == v["pick"]


@needs_pdk
@pytest.mark.parametrize("bank", BANKS, ids=str)
def test_every_net_has_one_driver(bank):
    """As in test_control.py. Only the last bank drives rd_out, from its own line and those of all others."""
    for n in (banks.control_logic(16, bank), banks.bit_slice(bank)):
        driven = Counter(net for g in n.gates for pin, net in g.nets.items() if pin in control.OUTPUTS)
        used = {net for g in n.gates for pin, net in g.nets.items() if pin not in control.OUTPUTS}
        assert set(driven.values()) == {1}
        assert used - set(driven) <= {p for p in n.pins if p not in driven}
        assert set(n.pins) <= used | set(driven) and set(n.internal()) <= used
        assert len({g.name for g in n.gates}) == len(n.gates)
    one = banks.bit_slice(bank)
    assert ("rd" in one.pins) == bank.last
    lines = {p for p in one.pins if p.startswith("line")}
    assert lines == ({f"line{k}" for k in range(bank.index)} if bank.last else {f"line{bank.index}"})


# --- transistor level ----------------------------------------------------------------------------

def address(bank, row, column=3):
    return 64 * bank + 4 * row + column


def run(jobs: dict) -> dict:
    with ThreadPoolExecutor(4) as pool:
        return dict(zip(jobs, pool.map(lambda job: job(), jobs.values())))


def without_gate(bank: Bank, net: str, instead: str) -> control.Netlist:
    """The control logic of 16 rows with the bank's register at the net before a gate, and without that gate."""
    n = banks.control_logic(16, bank)
    n.gates = [replace(g, nets={p: instead if x == net else x for p, x in g.nets.items()}) for g in n.gates
               if net not in (g.nets.get("Y"), g.nets.get("GCLK"))]
    return n


@pytest.fixture(scope="module")
def accesses():
    """Write in one bank, read others back to back, nothing for a cycle, write where the last read was."""
    def job(corner, cycle, last, middle, **more):
        a, b = address(0, 0), address(last, 15)
        ops = [Op(a, 2, we=True), Op(b), *(Op(address(k, 0)) for k in middle), Op(a), Op(b, 2, we=True, ce=False),
               Op(b, 2, we=True), Op(a), Op(b)]
        memory = {a: 1, b: 1, **{address(k, 0): 3 for k in middle}}
        return lambda: sim.simulate(ops, corner, cycle, last + 1, memory=memory, **more)

    clocked = {k: without_gate(Bank(k, 2), "bank_clk", "late_clk") for k in (0, 1)}
    return run({"TT": job("TT", 420, 1, ()), "SS": job("SS", 560, 1, ()), "FF": job("FF", 360, 1, ()),
                "4 banks": job("TT", 450, 3, (1, 2)),
                "register always clocked": job("TT", 420, 1, (), logic=clocked)})


@needs_pdk
@needs_sim
@pytest.mark.parametrize("case", ["TT", "SS", "FF", "4 banks"])
def test_reads_come_from_the_bank_that_was_addressed(accesses, case):
    """The output keeps its value while ce is low, and a write shows the old word."""
    r = accesses[case]
    assert r.ok, r
    idle = next(c for c in r.cycles if not c.op.ce)
    assert idle.first is None and idle.output is not None
    assert [c.output for c in r.cycles[-3:]] == [1, 2, 2]


@needs_pdk
@needs_sim
def test_register_without_a_gated_clock_loses_the_output(accesses):
    r = accesses["register always clocked"]
    assert r.kept and not r.ok
    assert next(c for c in r.cycles if not c.op.ce).output != 2


@pytest.fixture(scope="module")
def selections():
    """The hold time is shortest next to the pins of a small macro, and the setup time at the far end of a large one.
    These are 4 banks of 64 and of 128 rows, both with the control logic's wires in an array of 64 rows."""
    def job(corner, bank, **more):
        return lambda: sim.select(corner, bank, pitch=17.7 if bank else 10.75, cycle=560 if corner == "SS" else 420,
                                  wires=LENGTHS_64, **more)

    return run({**{(c, k): job(c, k) for c in ("TT", "SS", "FF") for k in (0, 3)},
                "late": job("TT", 3, setup=10.0), "short": job("SS", 0, hold=10.0),
                "register without delay": job("SS", 0, logic=without_gate(Bank(0, 4), "picked", "pick"))})


@needs_pdk
@needs_sim
@pytest.mark.parametrize("bank", [0, 3])
@pytest.mark.parametrize("corner", ["TT", "SS", "FF"])
def test_the_bank_is_picked_in_time(selections, corner, bank):
    """With the setup and hold time of FakeRAM, 50 ps each."""
    assert selections[corner, bank].ok, selections[corner, bank]


@needs_pdk
@needs_sim
@pytest.mark.parametrize("case", ["late", "short", "register without delay"])
def test_picking_the_bank_can_fail(selections, case):
    assert not selections[case].ok
