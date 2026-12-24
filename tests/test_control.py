"""The control logic: decoding at gate level, and whole accesses with all circuits at transistor level."""
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest
from conftest import needs_pdk, needs_sim
from test_pdk_baseline import SDT_PAST_ACTIVE

from asap7_sram import control
from asap7_sram.control import Timing
from asap7_sram.macro import predecode
from asap7_sram.sim import access, models
from asap7_sram.sim.access import Op

ROWS = (4, 8, 16, 32, 64)
CYCLE = {"TT": 355, "SS": 430, "FF": 295}  # ps, the shortest that work, in steps of 5 ps

# Column 3 of the first and of the last row. Only bits 0 and 7 are modelled. The amplifier's offset is against
# both of ONE's bits, and against none of OTHER's.
FAR, NEAR, ONE, OTHER = 3, 63, 0x01, 0x80
MEMORY = {FAR: OTHER, NEAR: ONE}
SEQUENCE = [Op(FAR, ONE, we=True), Op(FAR),  # write, read back
            Op(FAR, OTHER, we=True), Op(NEAR),  # write the opposite, then read ONE through the same column
            Op(FAR), Op(NEAR, OTHER, we=True, ce=False), Op(NEAR)]  # nothing may happen with ce low
SHORT = [Op(FAR, ONE, we=True), Op(FAR), Op(NEAR)]


# --- gate level ----------------------------------------------------------------------------------

def settle(n: control.Netlist, **known: int) -> dict[str, int]:
    """Values of all nets once nothing changes any more. Registers keep the values given in `known`."""
    v = dict(known)
    for _ in range(len(n.gates)):
        before = dict(v)
        for g in n.gates:
            kind = re.match(r"HB|BUF|INV|AND|NAND|TIEHI|DFF", g.cell).group()
            if kind == "DFF":
                continue
            out = next(net for pin, net in g.nets.items() if pin in ("Y", "H"))
            inputs = [v.get(net, 0) for pin, net in g.nets.items() if pin not in ("Y", "H")]
            v[out] = int(all(inputs)) ^ (kind in ("INV", "NAND"))
        if v == before:
            return v
    raise AssertionError("does not settle")


@needs_pdk
@pytest.mark.parametrize("rows", ROWS)
def test_every_address_selects_one_row_and_one_column(rows):
    n, (a, b) = control.control(rows), predecode(rows)
    # Without the first gate of the chain's end the logic stays in the phase before SENSE
    first = next(g for g in n.gates if g.nets.get("Y") == "s0")
    before = replace(n, gates=[g for g in n.gates if g is not first])
    bits = (4 * rows).bit_length() - 1
    for address in range(4 * rows):
        registers = {f"an{i}": 1 - (address >> i & 1) for i in range(bits)}
        row, col = divmod(address, 4)
        for netlist, sensing in ((before, False), (n, True)):
            v = settle(netlist, actn=0, wen=0, s0=0, **registers)
            assert [r for r in range(rows) if v[f"XA{r % a}"] and v[f"XB{r // a}"]] == [row]
            assert [c for c in range(4) if not v[f"YB{c}"]] == ([] if sensing else [col])
            assert [c for c in range(4) if v[f"WY{c}"]] == ([col] if sensing else [])
            assert v["SAE"] == sensing and v["PCHB"] == v["SPCB"] == 1
        assert not any(settle(n, actn=0, wen=1, **registers)[f"WY{c}"] for c in range(4))
        idle = settle(n, actn=1, wen=0, **registers)
        assert not any(idle[f"XA{i}"] or idle[f"WY{c}"] or not idle[f"YB{c}"] for i in range(a) for c in range(4))
        assert idle["SAE"] == idle["PCHB"] == idle["SPCB"] == 0


@needs_pdk
@pytest.mark.parametrize("rows", ROWS)
def test_every_net_has_one_driver(rows):
    for n in (control.control(rows), control.bit_slice()):
        driven = Counter(net for g in n.gates for pin, net in g.nets.items() if pin in ("Y", "QN", "H"))
        used = {net for g in n.gates for pin, net in g.nets.items() if pin not in ("Y", "QN", "H")}
        assert set(driven.values()) == {1}
        assert used - set(driven) <= {p for p in n.pins if p not in driven}
        assert set(n.pins) <= used | set(driven) and set(n.internal()) <= used
        assert len(n.devices()) == sum(len(control.library()[g.cell].devices) for g in n.gates)


@needs_pdk
def test_extracted_cells_have_the_transistors_of_the_schematic():
    def fins(text):
        found = Counter()
        for w in (line.lower().split() for line in text.splitlines() if line[0] == "N"):
            found[w[6]] += int(w[-1].removeprefix("nfin="))
        return found

    library = control.library()
    assert all(fins(control.extracted_cell(c)) == fins(library[c].spice()) for c in library)
    assert fins(control.extracted_cell("INVx1")) != fins(library["INVx2"].spice())


@needs_pdk
@pytest.mark.parametrize("rows", ROWS)
def test_no_cell_breaks_a_design_rule(rows):
    assert not SDT_PAST_ACTIVE & (set(control.control(rows).cells()) | set(control.bit_slice().cells()))


@needs_pdk
def test_cells_stay_within_the_area_budget():
    n, b = control.control(16), control.bit_slice()
    assert sum(n.width(p) for p in ("registers", "timing", "rows", "columns")) == n.width() <= 29_000
    register = control.widths()["DFFHQNx1"]
    assert b.width() - register <= register  # one row for the data register, one for everything else


# --- transistor level ----------------------------------------------------------------------------

def run(jobs: dict) -> dict:
    models.osdi()
    with ThreadPoolExecutor(8) as pool:
        return dict(zip(jobs, pool.map(lambda job: job(), jobs.values())))


def with_cell(net: str, cell: str) -> control.Netlist:
    """The control logic with another cell driving `net`."""
    n = control.control(16)
    n.gates = [replace(g, cell=cell) if g.nets.get("Y") == net else g for g in n.gates]
    assert n.cells() != control.control(16).cells()
    return n


def with_late_write(gates: int) -> control.Netlist:
    """The control logic with more gates between the read mux closing and the write mux opening."""
    n, late = control.control(16), "s5"
    for i in range(gates):
        late = n.add("BUFx2", f"late{i}", late)
    n.gates = [replace(g, nets={p: late if net == "s5" else net for p, net in g.nets.items()})
               if g.nets.get("Y") == "wgate" else g for g in n.gates]
    assert sum(late in g.nets.values() for g in n.gates) == 2
    return n


@pytest.fixture(scope="module")
def accesses():
    return run({c: lambda c=c: access.simulate(SEQUENCE, c, CYCLE[c], memory=dict(MEMORY)) for c in CYCLE})


@pytest.fixture(scope="module")
def variants():
    def short(cycle=450, corner="TT", rows=16, timing=None, **more):
        logic = control.control(rows, timing) if timing else None
        ops = [replace(op, addr=op.addr + 4 * (rows - 16)) if op.addr == NEAR else op for op in SHORT]
        memory = {op.addr: MEMORY[FAR if op.addr == FAR else NEAR] for op in ops}
        return lambda: access.simulate(ops, corner, cycle, rows, memory=memory, **{"logic": logic, **more})

    return run({
        "good": short(),
        "slow clock": short(600, "SS", flip=True),
        "low supply": short(650, "SS", vdd=0.63),
        "chain too short": short(timing=Timing(sense=("AND2x2",) * 3)),
        "no delay before SAE": short(timing=Timing(amplify=())),
        "write mux late": short(corner="SS", logic=with_late_write(2)),
        "write mux too late": short(corner="SS", logic=with_late_write(4)),
        "no delay before the precharge": short(timing=Timing(hold=())),
        "weak precharge driver": short(logic=with_cell("PCHB", "BUFx2")),
        "late inputs": short(setup=-20.0),
        "64 rows": short(600, "SS", 64),
    })


@pytest.fixture(scope="module")
def too_fast():
    return run({c: lambda c=c: access.simulate(SEQUENCE, c, CYCLE[c] - 5, memory=dict(MEMORY)) for c in CYCLE})


@pytest.fixture(scope="module")
def inputs():
    return run({c: lambda c=c: access.input_times(c) for c in CYCLE})


each = pytest.mark.parametrize("corner", CYCLE)


def comfortable(r: access.Result) -> bool:
    return r.ok and min(c.split for c in r.cycles if c.split is not None) > 100 and min(r.margins.values()) > 5


@needs_sim
@needs_pdk
@each
def test_accesses(accesses, corner):
    r = accesses[corner]
    assert comfortable(r), r
    # Reads and writes show the old word, as in FakeRAM. With ce low the output stays.
    assert [c.output for c in r.cycles] == [OTHER, ONE, ONE, ONE, OTHER, OTHER, ONE]
    assert all(c.delay is None or c.delay < 430 for c in r.cycles)


@needs_sim
@needs_pdk
@each
def test_a_shorter_cycle_is_worse(too_fast, corner):
    assert not comfortable(too_fast[corner])


@needs_sim
@needs_pdk
def test_low_supply(variants):
    """10 % less than nominal, at SS."""
    assert comfortable(variants["low supply"]), variants["low supply"]


@needs_sim
@needs_pdk
@pytest.mark.parametrize("case", ["good", "slow clock", "write mux late"])
def test_short_sequence(variants, case):
    assert variants[case].ok, variants[case]


@needs_sim
@needs_pdk
def test_a_short_chain_reads_wrong(variants):
    r = variants["chain too short"]
    assert not r.ok and r.kept and all(c.split < 30 for c in r.cycles)
    assert [c.output == ONE for c in r.cycles[1:]] == [False, False]


@needs_sim
@needs_pdk
def test_a_late_write_mux_does_not_write(variants):
    r = variants["write mux too late"]
    assert not r.ok and not r.kept and r.cycles[1].output == OTHER


@needs_sim
@needs_pdk
@pytest.mark.parametrize("case,rule", [
    ("no delay before SAE", "read mux off before sense amplifier on"),
    ("no delay before the precharge", "wordline off before precharge on"),
    ("weak precharge driver", "precharge off before wordline on"),
])
def test_each_ordering_rule_can_fail(variants, case, rule):
    assert not variants[case].ok and variants[case].margins[rule] < 0 < variants["good"].margins[rule]


@needs_sim
@needs_pdk
def test_late_inputs_fail(variants):
    assert not variants["late inputs"].ok


@needs_sim
@needs_pdk
def test_the_timing_does_not_fit_64_rows(variants):
    assert not variants["64 rows"].ok


@needs_sim
@needs_pdk
@each
def test_inputs_need_less_than_fakeram_asks(inputs, corner):
    for name, (setup, hold) in inputs[corner].items():
        assert setup <= 40 and hold <= 30 and setup + hold > 0, (name, setup, hold)
