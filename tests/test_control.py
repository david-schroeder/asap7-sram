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
from asap7_sram.pex.wires import LENGTHS_64
from asap7_sram.sim import access, cycles, models
from asap7_sram.sim.cycles import Op

ROWS = (4, 8, 16, 32, 64, 128)
CYCLE = {"TT": 395, "SS": 470, "FF": 340}  # ps, the shortest that work, in steps of 5 ps

# Column 3 of the first and of the last row. Only bits 0 and 7 are modelled. The amplifier's offset is against
# both of ONE's bits, and against none of OTHER's.
FAR, NEAR, ONE, OTHER = 3, 63, 0x01, 0x80
MEMORY = {FAR: OTHER, NEAR: ONE}
SEQUENCE = [Op(FAR, ONE, we=True), Op(FAR),  # write, read back
            Op(FAR, OTHER, we=True), Op(NEAR),  # write the opposite, then read ONE through the same column
            Op(FAR), Op(NEAR, OTHER, we=True, ce=False), Op(NEAR)]  # nothing may happen with ce low
SHORT = [Op(FAR, ONE, we=True), Op(FAR), Op(NEAR)]


# --- gate level ----------------------------------------------------------------------------------

def settle(n: control.Netlist, v: dict[str, int], hold: tuple[str, ...] = ()) -> dict[str, int]:
    """Values of all nets once nothing changes any more. `v` has those at the start, with new inputs. Flip-flops, gated
    clocks and the nets in `hold` keep theirs."""
    v, gates = dict(v), []
    for g in n.gates:
        kind = re.match(r"HB|BUF|INV|AND|NAND|OR|NOR|DFF|DLL|ICG", g.cell).group()
        nets = {pin: net for pin, net in g.nets.items() if pin not in control.OUTPUTS}
        out = next(net for pin, net in g.nets.items() if pin in control.OUTPUTS)
        if kind not in ("DFF", "ICG") and out not in hold:
            closed = nets.pop("CLK") if kind == "DLL" else None
            gates.append((out, any if kind in ("OR", "NOR") else all, list(nets.values()), kind in ("INV", "NAND", "NOR"),
                          closed))
    for _ in range(100):
        before = dict(v)
        for out, combine, inputs, inverted, closed in gates:
            if not v.get(closed, 0):
                v[out] = int(combine(v.get(net, 0) for net in inputs)) ^ inverted
        if v == before:
            return v
    raise AssertionError("does not settle")


def pins(rows: int, address: int) -> dict[str, int]:
    return {f"addr{i}": address >> i & 1 for i in range((4 * rows).bit_length() - 1)}


def start(n: control.Netlist, rows: int, address: int, we: int = 0, ce: int = 1,
          hold: tuple[str, ...] = ()) -> dict[str, int]:
    """The state after a rising edge of clk, with the delay chain cut at the nets in `hold`."""
    idle = {"VDD": 1, "wen": 1, "actn": 1, "donen": 1, "again": 1, "clk": 0, "ce": ce, "we": we}
    v = settle(n, {**idle, **pins(rows, address)}, hold)
    return settle(n, {**v, "clk": 1, "wen": 1 - we}, hold)


@needs_pdk
@pytest.mark.parametrize("rows", ROWS)
def test_every_address_selects_one_row_and_one_column(rows):
    n, (a, b) = control.control(rows), predecode(rows)
    for address in range(4 * rows):
        row, col = divmod(address, 4)
        for cut, sensing in ("s0", False), ("d0", True):
            v = start(n, rows, address, we=1, hold=(cut,))
            # other inputs do not matter any more, and neither does the falling edge of clk
            late = settle(n, {**v, **pins(rows, 4 * rows - 1 - address), "ce": 0}, (cut,))
            for v in (v, late, settle(n, {**late, "clk": 0}, (cut,))):
                assert [r for r in range(rows) if v[f"XA{r % a}"] and v[f"XB{r // a}"]] == [row]
                assert [c for c in range(4) if not v[f"YB{c}"]] == ([] if sensing else [col])
                assert [c for c in range(4) if v[f"WY{c}"]] == ([col] if sensing else [])
                assert v["SAE"] == sensing and v["PCHB"] == v["SPCB"] == 1
        read = start(n, rows, address, hold=("d0",))
        assert read["SAE"] and not any(read[f"WY{c}"] for c in range(4))
        for v in (start(n, rows, address), start(n, rows, address, we=1, ce=0)):  # it is over, or nothing happened
            assert not any(v[f"XA{i}"] or v[f"WY{c}"] or not v[f"YB{c}"] for i in range(a) for c in range(4))
            assert v["SAE"] == v["PCHB"] == v["SPCB"] == 0


def without_again() -> control.Netlist:
    """The control logic without the net that keeps an access from starting again while clk is high."""
    n = control.control(16)
    n.gates = [replace(g, nets={p: "VDD" if net == "again" else net for p, net in g.nets.items()})
               if g.nets.get("Y") == "set_n" else g for g in n.gates]
    assert sum("VDD" in g.nets.values() for g in n.gates) == 1
    return n


@needs_pdk
def test_one_access_per_clock_edge():
    n = control.control(16)
    over = start(n, 16, 0)
    assert not over["act"] and not over["again"]
    ready = settle(n, {**over, "clk": 0})
    assert not ready["act"] and ready["again"]
    assert settle(n, {**ready, "clk": 1}, ("s0",))["act"]
    assert start(without_again(), 16, 0)["act"]  # clk still sets ACT, so the wordline stays open


@needs_pdk
@pytest.mark.parametrize("rows", ROWS)
def test_every_net_has_one_driver(rows):
    for n in (control.control(rows), control.bit_slice()):
        driven = Counter(net for g in n.gates for pin, net in g.nets.items() if pin in control.OUTPUTS)
        used = {net for g in n.gates for pin, net in g.nets.items() if pin not in control.OUTPUTS}
        assert set(driven.values()) == {1}
        assert used - set(driven) <= {p for p in n.pins if p not in driven}
        assert set(n.pins) <= used | set(driven) and set(n.internal()) <= used
        assert len(n.devices()) == sum(len(control.library()[g.cell].devices) for g in n.gates)


@needs_pdk
@pytest.mark.parametrize("part,wanted", [
    ("control", {"set_n", "act", "actn", "wlen", "busy", "PCHB", "saen", "SAE", "XA0", "XA1", "XA2", "XA3"}),
    ("bit_slice", {"q", "qn", "rd"})])
def test_lvt_cells_are_on_the_critical_path_only(part, wanted):
    """Whatever clk goes through on its way to the wordline, and the way from SAE to the output, but no gate of the
    delay chain. The transistors stay the same but for their threshold."""
    rvt, n = (control.bit_slice(lvt) if part == "bit_slice" else control.control(16, lvt=lvt)
              for lvt in (False, True))
    assert {next(net for p, net in g.nets.items() if p in control.OUTPUTS)
            for g in n.gates if g.vt == "lvt"} == wanted
    assert {m.model.split("_")[1] for m in rvt.devices()} == {"rvt"}
    assert {m.model.split("_")[1] for m in n.devices()} == {"rvt", "lvt"}
    assert [replace(m, model=m.model.replace("lvt", "rvt")) for m in n.devices()] == rvt.devices()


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
@pytest.mark.parametrize("vt", ["rvt", "lvt"])
def test_extracted_cells_have_a_likely_capacitance(vt):
    """The extraction writes small values in farad and others in fF. Read wrongly, they add up to 34 times too much."""
    for c in control.library(vt):
        lines = [ln.split() for ln in control.extracted_cell(c, vt).splitlines()]
        per_fin = sum(float(w[3][:-1]) for w in lines if w[0][0] == "C") / \
            sum(int(w[-1].removeprefix("nfin=")) for w in lines if w[0][0] == "N")
        assert 0.02 < per_fin < 0.12, (c, per_fin)


@needs_pdk
@pytest.mark.parametrize("rows", ROWS)
def test_no_cell_breaks_a_design_rule(rows):
    n = control.control(rows, control.timing(rows))
    assert not SDT_PAST_ACTIVE & (set(n.cells()) | set(control.bit_slice().cells()))


@needs_pdk
def test_cells_stay_within_the_area_budget():
    n, b = control.control(16), control.bit_slice()
    # With more the 64 x 8 macro gets another cell row, see macro_layout
    assert sum(n.width(p) for p in ("registers", "timing", "rows", "columns")) == n.width() <= 30_200
    register = control.widths()["DFFHQNx1"]
    assert b.width() - register <= register  # one row for the data register, one for everything else


# --- transistor level ----------------------------------------------------------------------------

def run(jobs: dict) -> dict:
    models.osdi()
    with ThreadPoolExecutor(8) as pool:
        return dict(zip(jobs, pool.map(lambda job: job(), jobs.values())))


def with_cell(net: str, cell: str, timing: Timing = Timing()) -> control.Netlist:
    """The control logic with another cell driving `net`."""
    n = control.control(16, timing)
    n.gates = [replace(g, cell=cell) if g.nets.get("Y") == net else g for g in n.gates]
    assert n.cells() != control.control(16).cells()
    return n


def with_late_write(gates: int) -> control.Netlist:
    """The control logic with more gates between the read mux closing and the write mux opening."""
    n, sense = control.control(16), "s2"
    late = sense
    for i in range(gates):
        late = n.add("BUFx3", f"late{i}", late)
    n.gates = [replace(g, nets={p: late if net == sense else net for p, net in g.nets.items()})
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
        "chain too short": short(timing=Timing(sense=("AND2x2",))),
        "no delay before SAE": short(timing=Timing(amplify=())),
        "write mux late": short(600, "SS", logic=with_late_write(4)),
        "write mux too late": short(600, "SS", logic=with_late_write(8)),
        "no delay before the precharge": short(logic=with_cell("holdn", "INVx5", Timing(hold=()))),
        "weak precharge driver": short(logic=with_cell("PCHB", "BUFx2")),
        "late inputs": short(setup=-20.0),
        "64 rows": short(600, "SS", 64),
        "pessimistic wires": short(600, "SS", level="high"),
        "short clock pulse": short(high=0.1),
        "long clock pulse": short(600, high=0.85),
        "long clock pulse without again": short(600, high=0.85, logic=without_again()),
    })


def with_one_closer() -> control.Netlist:
    """The control logic of 64 rows with a single gate that closes all address latches."""
    n = control.control(64, control.timing(64))
    n.gates = [replace(g, nets={p: "closed0" if net == "closed1" else net for p, net in g.nets.items()})
               for g in n.gates if g.nets.get("Y") != "closed1"]
    return n


@pytest.fixture(scope="module")
def large():
    """64 rows x 72 columns, with the wires that such an array has."""
    far, near, one, other = 3, 255, 1, 1 << 17
    ops, memory = [Op(far, one, we=True), Op(far), Op(near)], {far: other, near: one}

    def job(corner, cycle, lvt=False, logic=None, wires=LENGTHS_64):
        logic = logic or control.control(64, control.timing(64), lvt)
        return lambda: access.simulate(ops, corner, cycle, 64, 72, memory=memory, logic=logic, wires=wires, lvt=lvt)

    long = {**LENGTHS_64, "closed0": 12.2}  # as long as it was
    return run({"SS": job("SS", 900), "FF": job("FF", 600), "FF, LVT": job("FF", 600, True),
                "one closer": job("SS", 900, logic=with_one_closer(), wires=long)})


@pytest.fixture(scope="module")
def too_fast():
    return run({c: lambda c=c: access.simulate(SEQUENCE, c, CYCLE[c] - 5, memory=dict(MEMORY)) for c in CYCLE})


@pytest.fixture(scope="module")
def inputs():
    return run({c: lambda c=c: access.input_times(c) for c in CYCLE})


each = pytest.mark.parametrize("corner", CYCLE)


def comfortable(r: cycles.Result) -> bool:
    return r.ok and min(c.split for c in r.cycles if c.split is not None) > 100 and min(r.margins.values()) > 5


@needs_sim
@needs_pdk
@each
def test_accesses(accesses, corner):
    r = accesses[corner]
    assert comfortable(r), r
    # Reads and writes show the old word, as in FakeRAM. With ce low the output stays.
    assert [c.output for c in r.cycles] == [OTHER, ONE, ONE, ONE, OTHER, OTHER, ONE]
    assert all(c.delay is None or c.delay < 360 for c in r.cycles)


@needs_sim
@needs_pdk
@each
def test_a_shorter_cycle_is_worse(too_fast, corner):
    assert not comfortable(too_fast[corner])


@needs_sim
@needs_pdk
@pytest.mark.parametrize("case", ["low supply", "pessimistic wires"])
def test_worst_cases(variants, case):
    """Both at SS: 10 % less supply than nominal, and the high level of all wires and contacts."""
    assert comfortable(variants[case]), variants[case]


@needs_sim
@needs_pdk
@pytest.mark.parametrize("case", ["good", "slow clock", "write mux late", "short clock pulse", "long clock pulse"])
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
def test_the_clock_pulse_does_not_change_an_access(variants):
    """An access takes as long as its delay chain, whether clk falls during it or long after."""
    good = variants["good"]
    for case in ("short clock pulse", "long clock pulse"):
        for a, b in zip(good.cycles, variants[case].cycles):
            assert abs(a.split - b.split) < 5 and (a.delay is None or abs(a.delay - b.delay) < 3)
    assert not variants["long clock pulse without again"].ok


@needs_sim
@needs_pdk
def test_late_inputs_fail(variants):
    assert not variants["late inputs"].ok


@needs_sim
@needs_pdk
def test_the_timing_does_not_fit_64_rows(variants):
    """It reads right, but with less than the 100 mV that everything else has."""
    assert not comfortable(variants["64 rows"])


@needs_sim
@needs_pdk
def test_64_rows_need_their_own_timing(large):
    """The smallest split of the bitlines is at SS or FF, the smallest margins between the lines are at FF."""
    for case in ("SS", "FF", "FF, LVT"):
        r = large[case]
        assert r.ok and min(c.split for c in r.cycles if c.split is not None) > 60, (case, r)
    assert large["FF, LVT"].cycles[1].delay < large["FF"].cycles[1].delay - 10


@needs_sim
@needs_pdk
def test_one_gate_closes_the_latches_of_64_rows_too_late(large):
    """The next address, 50 ps after the edge, gets through, and another cell is read and written."""
    assert not large["one closer"].kept


@needs_sim
@needs_pdk
@each
def test_inputs_need_less_than_fakeram_asks(inputs, corner):
    for name, (setup, hold) in inputs[corner].items():
        assert setup <= 40 and hold <= 40 and setup + hold > 0, (name, setup, hold)
