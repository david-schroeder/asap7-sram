"""Macros with banks: their logic, their layout, and whole accesses at transistor level."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import klayout.db as kdb
import pytest
from conftest import needs_klayout, needs_pdk, needs_sim, without
from test_control import settle

from asap7_sram import banks, control, geom, macro_layout, tech, views
from asap7_sram.banks import Bank
from asap7_sram.cells import BITCELLS
from asap7_sram.macro_layout import assembly, openroad
from asap7_sram.pex.wires import LENGTHS_64
from asap7_sram.sim import banks as sim
from asap7_sram.sim.cycles import Op
from asap7_sram.verify import drc, lvs

CELL = BITCELLS["111"]
BANKS = [Bank(k, count) for count in (2, 4) for k in range(count)]
needs_openroad = pytest.mark.skipif(not openroad.available(), reason="openroad not on PATH")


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


@pytest.mark.parametrize("words,bits,number,count", [(256, 36, 1, 2), (264, 8, 2, 1), (512, 18, 2, 1), (512, 32, 2, 2),
                                                     (1024, 8, 4, 1), (1024, 32, 4, 2)])
def test_choice_of_the_split(words, bits, number, count):
    assert assembly.split(words, bits) == (number, count)


@pytest.mark.parametrize("words,bits", [(1028, 8), (512, 37)])
def test_impossible_sizes_are_rejected(words, bits):
    with pytest.raises(ValueError):
        assembly.split(words, bits)


# --- layout --------------------------------------------------------------------------------------

def build(*args, **kwargs):
    ly = geom.new_layout()
    built = assembly.build(ly, CELL, *args, **kwargs)
    return ly, built, assembly.reference(built, CELL)


@pytest.fixture(scope="module")
def four():
    """4 banks of 2 arrays, of 16 x 8, with a spare bit: every kind of joint there is."""
    return build(256, 3, number=4, count=2)


@pytest.fixture(scope="module", params=["four", "two", "two of one array, with LVT cells"])
def macro(request):
    if request.param == "two":
        return build(128, 4, number=2, count=2)
    if request.param != "four":
        return build(128, 3, number=2, count=1, lvt=True)
    return request.getfixturevalue("four")


def markers(ly, cell, path):
    return drc.run(geom.write_gds(ly, cell, path / "x.gds"))


@needs_pdk
@needs_openroad
@needs_klayout
def test_macro_is_drc_clean(macro, tmp_path):
    ly, built, _ = macro
    found = markers(ly, built.cell, tmp_path)
    assert not found, drc.summary(found)


@needs_pdk
@needs_openroad
def test_macro_matches(macro):
    ly, built, ref = macro
    res = lvs.check(ly, built.cell, *ref)
    assert res.match, res.log[:20]


@needs_pdk
@needs_openroad
@needs_klayout
def test_large_banks(tmp_path):
    """1024 words, in as many banks as `split` says. All free M4 tracks beside a bit's columns are taken."""
    ly, built, ref = build(1024, 4, control.timing(64))
    assert (built.banks, len(built.arrays), built.arrays[0].block.plan.rows) == (4, 4, 64)
    res = lvs.check(ly, built.cell, *ref)
    assert res.match, res.log[:20]
    found = markers(ly, built.cell, tmp_path)
    assert not found, drc.summary(found)


@needs_pdk
@needs_openroad
def test_views_accept_the_layout(macro, tmp_path):
    ly, built, _ = macro
    m = macro_layout.description(built)
    views.check(m)
    assert (m.words, m.bits) == (built.words, built.bits)
    assert all(p.name.startswith("MADE_UP_") for p in views.write(m, ly, built.cell, tmp_path))
    assert all(built.cell.bbox_per_layer(ly.layer(*tech.LAYERS[name])).empty() for name in ("v4", "m5"))


@needs_pdk
@needs_openroad
def test_inputs_are_on_the_left_and_outputs_on_the_right(macro):
    _, built, _ = macro
    for net, (rect, *_) in built.pins.items():
        if net not in assembly.SUPPLIES:
            assert (rect[2] == built.width) if net.startswith("rd_out") else rect[0] == 0, net
    ys = [built.pins[f"wd_in[{i}]"][0][1] for i in range(built.bits)]
    assert ys == sorted(ys)
    assert len({a.bits for a in built.arrays}) == len(built.arrays) // built.banks  # the same in every bank


@needs_pdk
@needs_openroad
def test_lines_between_banks_are_no_longer_than_the_macro(macro):
    """But for the short way to their cells at both ends."""
    _, built, _ = macro
    banks_between = (built.banks - 1) * (built.arrays[0].block.width + assembly.GAP) / 1000
    assert banks_between < built.line_length() < banks_between + 5


@needs_pdk
@needs_openroad
def test_outputs_keep_away_from_the_tie_of_a_spare_bit(macro):
    """It is as long as the array, on the track of wd_in, and any of the bits could be the spare one."""
    _, built, _ = macro
    for a in (a for a in built.arrays if a.bank.last):
        ties = [a.block.pins[f"wd_in[{i}]"][0] for i in range(a.block.bits)]
        for i in range(a.block.bits):
            y = a.block.pins[f"rd_out[{i}]"][0][1]
            assert all(abs(y - tie[1]) > 48 for tie in ties)


@needs_pdk
@needs_openroad
def test_undamaged_copy_matches(four):
    ly, built, ref = four
    for layer in ("m3", "m4", "v3"):
        assert lvs.check(*without(ly, built.cell, layer), *ref).match


def cut(built, k, y0, y1):
    """Through a wire on its way from bank k - 1 to bank k."""
    x = next(a.x for a in built.arrays if a.bank.index == k) + 500
    return x - 10, y0 - 1, x + 10, y1 + 1


@needs_pdk
@needs_openroad
@pytest.mark.parametrize("name,bank", [("line0", 1), ("line0", 3), ("line1", 2), ("line2", 3), ("wd_in", 1),
                                       ("wd_in", 3)])
def test_open_wire_between_banks_fails_lvs(four, name, bank):
    ly, built, ref = four
    a = next(a for a in built.arrays if a.bank.last)
    _, y0, _, y1 = a.rect(a.block.pins[f"{name}[0]"][0])
    assert not lvs.check(*without(ly, built.cell, "m4", cut(built, bank, y0, y1)), *ref).match


@needs_pdk
@needs_openroad
@pytest.mark.parametrize("net", ["ce_in", "addr_in[6]", "addr_in[7]", "addr_in[0]", "clk"])
def test_open_input_fails_lvs(four, net):
    """Of the inputs that pick the bank both lines are cut."""
    ly, built, ref = four
    channel = assembly._Channel.make(built.arrays[0].block, 2, assembly.CLK_WIDTH[len(built.arrays)], built.banks)
    assert len(assembly._wires(channel.lines[net])) == (2 if net in ("ce_in", "addr_in[6]", "addr_in[7]") else 1)
    assert not lvs.check(*without(ly, built.cell, "m4", cut(built, 2, *channel.lines[net])), *ref).match


@needs_pdk
@needs_openroad
@pytest.mark.parametrize("a,b", [("addr_in[6]", "addr_in[7]"), ("ce_in", "addr_in[6]"), ("rd_out[0]", "rd_out[1]"),
                                 ("lower_line0[0]", "lower_line1[0]"), ("a0_off", "a1_off")])
def test_swapped_nets_fail_lvs(four, a, b):
    """Among them the bits of the bank's number, and two banks' lines, whose loads are the same."""
    ly, built, (devices, pins) = four
    swap = {a: b, b: a}
    assert {a, b} <= {getattr(m, t) for m in devices for t in "dgs"}
    # a line is only swapped at its gate in the last bank, and `off` only at the gates of the bits
    wrong = [replace(m, g=swap.get(m.g, m.g)) if a[0] in "la" and "addr" not in a else
             replace(m, **{t: swap.get(getattr(m, t), getattr(m, t)) for t in "dgs"}) for m in devices]
    assert not lvs.check(ly, built.cell, wrong, pins).match


@needs_pdk
@needs_openroad
@needs_klayout
def test_line_too_close_to_an_output_fails_drc(four, tmp_path):
    """In the last bank a line may stop on the track that rd_out has from there on. M4 needs 40 nm end to end."""
    ly, built, _ = four
    pin = kdb.Region(kdb.Box(*map(geom.dbu, built.pins["rd_out[0]"][0])))
    for gap, clean in (40, True), (30, False):
        copy, cell = without(ly, built.cell, "m4")
        shapes = cell.shapes(copy.layer(*tech.LAYERS["m4"]))
        wire = kdb.Region(shapes).merged().interacting(pin).bbox()
        shapes.insert(kdb.Box(wire.left - geom.dbu(gap + 200), wire.bottom, wire.left - geom.dbu(gap), wire.top))
        found = markers(copy, cell, tmp_path)
        assert not found if clean else found, drc.summary(found)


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
                "shorter": job("SS", 0, hold=40.0),
                "register without delay": job("SS", 0, hold=40.0, logic=without_gate(Bank(0, 4), "picked", "pick"))})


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
    """The register's delay is worth more than 10 ps of hold time: with it 40 ps are enough, without it they are not."""
    assert selections["shorter"].ok
    assert not selections[case].ok
