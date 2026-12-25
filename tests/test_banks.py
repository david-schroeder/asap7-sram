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
from asap7_sram.pex.wires import LENGTHS_64, LENGTHS_128
from asap7_sram.sim import banks as sim
from asap7_sram.sim.access import Op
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
def test_one_access_per_clock_edge_without_a_latch_for_ce():
    """It goes on when ce is gone, and ce does not start one while clk is high."""
    n = banks.control_logic(16, Bank(0, 2))
    idle = {"VDD": 1, "wen": 1, "actn": 1, "donen": 1, "again": 1, "clk": 0, "ce": 1, "we": 0}
    v = settle(n, {**settle(n, idle), "clk": 1}, ("s0",))
    assert v["act"] and v["pick"]
    v = settle(n, {**v, "ce": 0}, ("s0",))
    assert v["act"] and not v["pick"] and not v["set"]
    v = settle(n, v)
    assert not v["act"] and v["actn"]
    assert not settle(n, {**v, "ce": 1})["act"]
    late = settle(n, {**settle(n, {**idle, "ce": 0}), "clk": 1})
    assert not settle(n, {**late, "ce": 1})["act"]


@needs_pdk
@pytest.mark.parametrize("bank", BANKS, ids=str)
def test_every_net_has_one_driver(bank):
    """As in test_control.py. Only the last bank drives rd_out, from its own line and those of all others."""
    for n in (banks.control_logic(16, bank), banks.control_logic(64, bank, control.timing(64), cols=72),
              banks.control_logic(128, bank, control.timing(128), cols=72), banks.bit_slice(bank),
              banks.bit_slice(bank, masked=True)):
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


@needs_pdk
@pytest.mark.parametrize("bank", BANKS, ids=str)
def test_the_cells_of_a_bit_fit_into_two_rows(bank):
    """Besides the data register, which has a row of its own. The last of four banks has the most: there the wider gate
    of the other banks is one gate pitch too much."""
    n, room = banks.bit_slice(bank), 2 * 20 * tech.CPP
    wide = replace(n, gates=[replace(g, cell="NAND2x1") if g.nets.get("Y") == "qn" else g for g in n.gates])
    register = control.widths()["DFFHQNx1"]
    assert n.width() - register <= room
    assert (wide.width() - register > room) == (bank == Bank(3, 4))


@pytest.mark.parametrize("words,bits,number,count", [(256, 36, 1, 2), (512, 8, 2, 1), (512, 18, 2, 1), (512, 32, 2, 2),
                                                     (1024, 8, 4, 1), (1024, 32, 4, 2), (512, 37, 1, 4),
                                                     (512, 72, 1, 4), (2048, 8, 4, 1), (2048, 32, 4, 2),
                                                     (1024, 37, 4, 3), (2048, 39, 4, 3), (2048, 72, 4, 4)])
def test_choice_of_the_split(words, bits, number, count):
    """Up to 4 banks of 64 rows, and taller arrays only for what does not fit there. A bank gets more than 2 arrays only
    if nothing else is left."""
    assert assembly.split(words, bits) == (number, count)


@pytest.mark.parametrize("words,bits", [(4096, 8), (1024, 73), (2048, 73)])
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


@pytest.fixture(scope="module")
def masked():
    """The same with a mask bit for every bit."""
    return build(256, 3, number=4, count=2, mask=1)


@pytest.fixture(scope="module")
def shared():
    """One mask bit for the bits of both arrays of a bank, and in two banks."""
    return build(128, 4, number=2, count=2, mask=4)


@pytest.fixture(scope="module")
def three_high():
    """4 banks of 3 arrays, with two channels, of which the upper one has a single row of arrays."""
    return build(256, 3, number=4, count=3)


@pytest.fixture(scope="module")
def four_high():
    """2 banks of 4 arrays with a shared mask, of which the first bit is needed in both channels. Only one of the two
    mask registers of an array has room beside the bits, and the other one is among the control logic."""
    return build(128, 12, number=2, count=4, mask=4)


@pytest.fixture(scope="module", params=["four", "masked", "shared", "two", "two of one array, with RVT cells",
                                        "three_high", "four_high", "four high, own mask"])
def macro(request):
    if request.param == "two":
        return build(128, 4, number=2, count=2)
    if request.param == "four high, own mask":
        return build(256, 3, number=4, count=4, mask=1)
    if request.param.startswith("two of one"):
        return build(128, 3, number=2, count=1, lvt=False)
    return request.getfixturevalue(request.param)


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
@pytest.mark.parametrize("rows,split", [(64, {}), (128, {"number": 2, "count": 1})])
def test_large_banks(rows, split, tmp_path):
    """1024 words, first in as many banks as assembly.split says. With 4 of them and a mask bit for every bit, all
    free M4 tracks beside a bit's columns are taken."""
    ly, built, ref = build(1024, 4, mask=1, **split)
    assert (built.banks * rows, len(built.arrays), built.arrays[0].block.plan.rows) == (256, built.banks, rows)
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
    assert (m.words, m.bits, m.mask) == (built.words, built.bits, built.mask)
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
    # A group that arrays share is spread over them, so only the groups and the bits in each count up
    m = built.mask if isinstance(built.arrays[0].block.mask, tuple) else built.bits
    assert all(part == sorted(part) for part in (ys[::m], *(ys[k:k + m] for k in range(0, built.bits, m))))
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
    """It is as long as the array, on the track of wd_in or the mask, and any of the bits could be the spare one."""
    _, built, _ = macro
    for a in (a for a in built.arrays if a.bank.last):
        signals = ("wd_in", "w_mask_in") if built.mask == 1 else ("wd_in",)
        ties = [a.block.pins[f"{signal}[{i}]"][0] for i in range(a.block.bits) for signal in signals]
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
@pytest.mark.parametrize("bank", [1, 3])
def test_open_mask_between_banks_fails_lvs(masked, bank):
    ly, built, ref = masked
    assert lvs.check(*without(ly, built.cell, "m4"), *ref).match
    _, y0, _, y1 = built.pins["w_mask_in[0]"][0]
    assert not lvs.check(*without(ly, built.cell, "m4", cut(built, bank, y0, y1)), *ref).match


@needs_pdk
@needs_openroad
def test_open_shared_mask_fails_lvs(shared):
    ly, built, ref = shared
    assert lvs.check(*without(ly, built.cell, "m4"), *ref).match
    _, y0, _, y1 = built.pins["w_mask_in[0]"][0]
    assert not lvs.check(*without(ly, built.cell, "m4", cut(built, 1, y0, y1)), *ref).match


def stack_of(built):
    high = 1 + max(a.row for a in built.arrays)
    masks = [{a.net(n) for a in built.arrays if a.row == row for n in a.block.pins if n.startswith("w_mask")}
             for row in range(high)]
    return assembly._Stack.make(built.arrays[0].block, high, assembly.CLK_WIDTH[len(built.arrays)], built.banks, masks)


@needs_pdk
@needs_openroad
@pytest.mark.parametrize("fixture,net", [("three_high", n) for n in ("clk", "ce_in", "addr_in[7]", "addr_in[0]")]
                         + [("four_high", n) for n in ("clk", "ce_in", "w_mask_in[0]")])
def test_open_trunk_fails_lvs(request, fixture, net):
    """The M3 that joins the two channels is cut below the upper one."""
    ly, built, ref = request.getfixturevalue(fixture)
    assert lvs.check(*without(ly, built.cell, "m3"), *ref).match
    stack = stack_of(built)
    (x0, x1), y = stack.trunk[net], stack.channels[1].lines[net][0] - 100
    assert not lvs.check(*without(ly, built.cell, "m3", (x0, y - 5, x1, y + 5)), *ref).match


@needs_pdk
@needs_openroad
def test_lines_between_banks_are_those_of_one_row(three_high):
    """Each of the three rows of arrays has its own bits, and the lines of the upper channel have names of their own."""
    ly, built, (devices, pins) = three_high
    assert sorted(a.row for a in built.arrays if a.bank.last) == [0, 1, 2]
    a, b = "upper_line0[0]", "upper2_line0[0]"
    swap = {a: b, b: a}
    assert {a, b} <= {m.g for m in devices}
    wrong = [replace(m, g=swap.get(m.g, m.g)) for m in devices]
    assert not lvs.check(ly, built.cell, wrong, pins).match


@needs_pdk
@needs_openroad
@pytest.mark.parametrize("net", ["VDD", "VSS"])
def test_open_supply_of_the_third_row_fails_lvs(three_high, net):
    """All straps that go on through the upper channel, which has arrays on one side only."""
    ly, built, ref = three_high
    y, cuts = stack_of(built).channels[1].upper - 20, []
    for a in (a for a in built.arrays if a.row == 2):
        for s in (s for s in a.block.plan.straps if s.net == net):
            x0, _, x1, _ = a.rect((s.x - s.width / 2, 0, s.x + s.width / 2, 0))
            cuts.append((x0, y - 5, x1, y + 5))
    assert not lvs.check(*without(ly, built.cell, "m3", *cuts), *ref).match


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

# The wires of a macro of 2048 x 39, up to a channel that is as far away from the pins as in 2048 x 72
UPPER = {"pitch": 17.7, "trunk": 21.0}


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


def without_held(lvt: bool) -> control.Netlist:
    """The control logic of 128 rows where only ACT itself closes its loop."""
    n = banks.control_logic(128, Bank(0, 4), control.timing(128, 64), lvt, 64)
    n.gates = [replace(g, nets={p: "act" if x == "held" else x for p, x in g.nets.items()}) for g in n.gates
               if g.nets.get("Y") != "held"]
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

    def write(mask, cols):
        """The same word in two banks, first one bit of each, then all, with a short pulse of clk. The outermost two
        bits are modelled, and `mask` bits share one of the mask."""
        near, far = address(0, 15), address(1, 15)
        first, last, both = 1, 1 << (cols // 4 - 1) // mask, (1 << cols // 4) - 1
        ops = [Op(near, both, we=True, mask=first), Op(far, both, we=True, mask=last), Op(near), Op(far),
               Op(near, both, we=True), Op(near), Op(far)]
        return lambda: sim.simulate(ops, "TT", 420, 2, cols=cols, mask=mask, high=120 / 420)

    clocked = {k: without_gate(Bank(k, 2), "bank_clk", "late_clk") for k in (0, 1)}
    return run({"TT": job("TT", 420, 1, ()), "SS": job("SS", 560, 1, ()), "FF": job("FF", 360, 1, ()),
                "SS, RVT": job("SS", 560, 1, (), lvt=False), "4 banks": job("TT", 450, 3, (1, 2)),
                "two channels": job("TT", 470, 3, (), full=(0, 3), **UPPER),
                "two channels, SS": job("SS", 620, 3, (), full=(0, 3), **UPPER),
                "own mask": write(1, 8), "shared mask": write(2, 16),
                "register always clocked": job("TT", 420, 1, (), logic=clocked)})


@needs_pdk
@needs_sim
@pytest.mark.parametrize("case", ["TT", "SS", "FF", "SS, RVT", "4 banks", "two channels", "two channels, SS"])
def test_reads_come_from_the_bank_that_was_addressed(accesses, case):
    """The output keeps its value while ce is low, and a write shows the old word."""
    r = accesses[case]
    assert r.ok, r
    idle = next(c for c in r.cycles if not c.op.ce)
    assert idle.first is None and idle.output is not None
    assert [c.output for c in r.cycles[-3:]] == [1, 2, 2]


@needs_pdk
@needs_sim
@pytest.mark.parametrize("case,last", [("own mask", 2), ("shared mask", 8)])
def test_the_mask_reaches_every_bank(accesses, case, last):
    r = accesses[case]
    assert r.ok, r
    assert [c.output for c in r.cycles] == [0, 0, 1, last, 1, last + 1, last]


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
        return lambda: sim.select(corner, bank, cycle=560 if corner == "SS" else 420,
                                  **{"pitch": 17.7 if bank else 10.75, "wires": LENGTHS_64, **more})

    def tall(lvt, hold, logic=None):
        return job("SS", 0, hold=hold, rows=128, pitch=17.7, wires=LENGTHS_128, lvt=lvt, logic=logic)

    return run({**{(c, k): job(c, k) for c in ("TT", "SS", "FF") for k in (0, 3)},
                **{(c, k, "upper channel"): job(c, k, **UPPER) for c in ("TT", "SS", "FF") for k in (0, 3)},
                "late": job("TT", 3, setup=10.0), "short": job("SS", 0, hold=10.0),
                "shorter": job("SS", 0, hold=40.0),
                "register without delay": job("SS", 0, hold=40.0, logic=without_gate(Bank(0, 4), "picked", "pick")),
                "128 rows": tall(True, 30.0), "128 rows without held": tall(True, 30.0, without_held(True)),
                "128 rows, RVT": tall(False, 40.0),
                "128 rows, RVT, without held": tall(False, 40.0, without_held(False))})


@needs_pdk
@needs_sim
@pytest.mark.parametrize("bank", [0, 3])
@pytest.mark.parametrize("corner", ["TT", "SS", "FF"])
def test_the_bank_is_picked_in_time(selections, corner, bank):
    """With the setup and hold time of FakeRAM, 50 ps each."""
    assert selections[corner, bank].ok, selections[corner, bank]
    assert selections[corner, bank, "upper channel"].ok, selections[corner, bank, "upper channel"]


@needs_pdk
@needs_sim
@pytest.mark.parametrize("case,good", [("late", ("TT", 3)), ("short", ("SS", 0)), ("register without delay", "shorter"),
                                       ("128 rows without held", "128 rows"),
                                       ("128 rows, RVT, without held", "128 rows, RVT")])
def test_picking_the_bank_can_fail(selections, case, good):
    """The delay before the register and the gate that closes the loop of ACT both save 10 ps of hold time."""
    assert selections[good].ok
    assert not selections[case].ok
