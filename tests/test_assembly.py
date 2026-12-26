"""Macros of several arrays. The damaged versions are copies of the smallest ones that have every kind of joint: four
arrays of one bit each, of which one is spare, eight arrays for the bits that cross another array, and sixteen for two
channels."""
from collections import Counter
from dataclasses import replace

import pytest
from conftest import needs_klayout, needs_pdk, without

from asap7_sram import characterized, cli, geom, macro_layout, tech, views
from asap7_sram.cells import BITCELLS
from asap7_sram.macro_layout import assembly, openroad
from asap7_sram.macro_layout.floorplan import Seat
from asap7_sram.verify import drc, lvs

pytestmark = [needs_pdk, pytest.mark.skipif(not openroad.available(), reason="openroad not on PATH")]

CELL = BITCELLS["111"]


def build(*args, **kwargs):
    ly = geom.new_layout()
    built = assembly.build(ly, CELL, *args, **kwargs)
    return ly, built, assembly.reference(built, CELL)


@pytest.fixture(scope="module")
def four():
    return build(64, 3, count=4)


@pytest.fixture(scope="module")
def eight():
    return build(64, 7, count=8)


@pytest.fixture(scope="module")
def sixteen():
    return build(64, 15, count=16)


@pytest.fixture(scope="module", params=["two", "four", "eight", "four with RVT cells", "twelve", "sixteen"])
def macro(request):
    if request.param == "two":
        return build(64, 4, count=2)
    if request.param == "twelve":
        return build(64, 11, count=12)
    if request.param == "four with RVT cells":
        return build(64, 4, count=4, lvt=False)
    return request.getfixturevalue(request.param)


def markers(ly, cell, path):
    return drc.run(geom.write_gds(ly, cell, path / "x.gds"))


@needs_klayout
def test_macro_is_drc_clean(macro, tmp_path):
    ly, built, _ = macro
    found = markers(ly, built.cell, tmp_path)
    assert not found, drc.summary(found)


def test_macro_matches(macro):
    ly, built, ref = macro
    res = lvs.check(ly, built.cell, *ref)
    assert res.match, res.log[:20]


def test_other_circuits_have_another_name(four):
    """So the results of one are never those of the other, and a design can have both."""
    ly, built, _ = build(64, 3, count=4, lvt=False)
    assert built.cell.name == four[1].cell.name + "_rvt"
    assert characterized.file(built) != characterized.file(four[1])
    layouts = [characterized.fingerprint(b, layout)["layout"] for b, layout in ((built, ly), (four[1], four[0]))]
    assert layouts[0] != layouts[1]


def test_views_accept_the_layout(macro, tmp_path):
    ly, built, _ = macro
    m = macro_layout.description(built)
    views.check(m)
    assert (m.words, m.bits, m.made_up) == (built.words, built.bits, "all timing and power")
    assert all(p.name.startswith("MADE_UP_") for p in views.write(m, ly, built.cell, tmp_path))


@needs_klayout
@pytest.mark.parametrize("bits,arrays", [(15, [(64, 60, 0)]), (23, [(64, 48, 0), (64, 48, 1)])])
def test_large_macro(tmp_path, bits, arrays):
    """256 words as one array, and as two with a spare bit."""
    ly, built, ref = build(256, bits)
    if len(arrays) == 1:
        assert [(built.plan.rows, built.plan.cols, 0)] == arrays
    else:
        assert [(a.block.plan.rows, a.block.plan.cols, a.bits.count(None)) for a in built.arrays] == arrays
    res = lvs.check(ly, built.cell, *ref)
    assert res.match, res.log[:20]
    found = markers(ly, built.cell, tmp_path)
    assert not found, drc.summary(found)
    views.write(macro_layout.description(built), ly, built.cell, tmp_path)


def test_nothing_is_above_m4(eight):
    ly, built, _ = eight
    above = [ly.layer(*ld) for name, ld in tech.LAYERS.items() if name in ("v4", "m5")]
    assert above and all(built.cell.bbox_per_layer(li).empty() for li in above)


@pytest.mark.parametrize("words,bits,count", [(256, 8, 1), (256, 18, 1), (256, 19, 2), (256, 23, 2), (256, 36, 2),
                                              (256, 37, 4), (256, 57, 4), (256, 120, 8), (256, 144, 8), (256, 145, 12),
                                              (64, 216, 12), (64, 217, 16), (256, 256, 16), (512, 288, 16)])
def test_choice_of_the_split(words, bits, count):
    assert assembly.split(words, bits) == (1, count)


@pytest.mark.parametrize("words,bits,message", [
    (256, 289, "Up to 512 words can have 288 bits, and up to 2048 words 72"), (62, 8, "power of two"),
    (8, 8, "at least 16"), (64, 0, "0 bits")])
def test_impossible_sizes_are_rejected(words, bits, message):
    with pytest.raises(ValueError, match=message):
        build(words, bits)


def test_clear_error_on_the_command_line(capsys):
    with pytest.raises(SystemExit) as error:
        cli.main(["macro", "--words", "4096", "--bits", "8"])
    assert str(error.value).startswith("asram: no macro has 4096 words of 8 bits")


def test_there_is_no_floorplan_for_every_count():
    for number, count in ((1, 3), (1, 32), (2, 5), (3, 2)):
        with pytest.raises(ValueError, match="no floorplan"):
            build(256, 8, number=number, count=count)


@pytest.mark.parametrize("fixture", ["four", "eight", "sixteen"])
def test_every_bit_has_one_pin(request, fixture):
    """Bits count up along the left edge, then along the right one, and every array has its share."""
    _, built, _ = request.getfixturevalue(fixture)
    each = built.arrays[0].block.bits
    assert Counter(b for a in built.arrays for b in a.bits if b is not None) == Counter(range(built.bits))
    assert sum(a.bits.count(None) for a in built.arrays) == each * len(built.arrays) - built.bits
    at = [built.pins[f"rd_out[{i}]"][0] for i in range(built.bits)]
    assert at == sorted(at, key=lambda r: (r[0] > 0, r[1]))
    for i in range(built.bits):
        assert built.pins[f"wd_in[{i}]"][0][::2] == at[i][::2]


def test_arrays_of_eight_have_their_seats(eight):
    seats = [a.seat for a in eight[1].arrays]
    assert seats == 2 * [Seat.CROSSED, Seat.INNER, Seat.INNER, Seat.CROSSED]


def test_way_of_clk_in_two_channels(sixteen):
    """The pin is half way between the channels, so arrays above each other get clk after the same length of wire."""
    built = sixteen[1]
    away = {(a.row, a.x): built.to_clk(a) for a in built.arrays}
    for (row, x), um in away.items():
        assert abs(um - away[row ^ 2, x]) < 1.5
    assert max(away.values()) < (built.width + built.height / 2) / 1000


@pytest.mark.parametrize("fixture", ["four", "eight", "sixteen"])
def test_undamaged_copy_matches(request, fixture):
    ly, built, ref = request.getfixturevalue(fixture)
    for layer in ("m3", "m4", "v3"):
        assert lvs.check(*without(ly, built.cell, layer), *ref).match


def across(rect, x, half=10):
    """A cut through a wire along x."""
    return x - half, rect[1] - 1, x + half, rect[3] + 1


def stack_of(built):
    high = 1 + max(a.row for a in built.arrays)
    return assembly._Stack.make(built.arrays[0].block, high, assembly.CLK_WIDTH[len(built.arrays)], 1, [set()] * high)


def channel_of(built):
    return assembly._Channel.make(built.arrays[0].block, 2, assembly.CLK_WIDTH[len(built.arrays)])


@pytest.mark.parametrize("net", ["clk", "addr_in[0]", "ce_in"])
def test_open_line_fails_lvs(four, net):
    """An input reaches the left arrays, but not the right ones."""
    ly, built, ref = four
    y0, y1 = channel_of(built).lines[net]
    rect = 0, y0, built.width, y1
    assert not lvs.check(*without(ly, built.cell, "m4", across(rect, built.width / 2)), *ref).match


@pytest.mark.parametrize("net", ["clk", "addr_in[3]"])
def test_open_pin_fails_lvs(four, net):
    """The M4 at the pin is cut before it gets anywhere."""
    ly, built, ref = four
    rect = built.pins[net][0]
    assert not lvs.check(*without(ly, built.cell, "m4", across(rect, rect[2] + 20)), *ref).match


@pytest.mark.parametrize("upper", [False, True])
def test_open_drop_fails_lvs(four, upper):
    """One of the M3 lines from an input's M4 into the upper or the lower array."""
    ly, built, ref = four
    a = next(a for a in built.arrays if a.lower != upper)
    x0, _, x1, _ = a.rect(a.block.pins["we_in"][0])
    channel = channel_of(built)
    y = channel.upper - 20 if upper else channel.lower + 20
    assert not lvs.check(*without(ly, built.cell, "m3", (x0, y - 5, x1, y + 5)), *ref).match


def test_spare_bit_without_its_tie_fails_lvs(four):
    ly, built, ref = four
    a = next(a for a in built.arrays if None in a.bits)
    rect = a.rect(a.block.pins[f"wd_in[{a.bits.index(None)}]"][0])
    assert not lvs.check(*without(ly, built.cell, "v3", rect), *ref).match


@pytest.mark.parametrize("net", ["VDD", "VSS"])
def test_open_supply_between_the_halves_fails_lvs(four, net):
    """All M3 straps of one supply end in the channel."""
    ly, built, ref = four
    y = channel_of(built).upper - 20
    cuts = []
    for a in built.arrays:
        for s in (s for s in a.block.plan.straps if s.net == net):
            x0, _, x1, _ = a.rect((s.x - s.width / 2, 0, s.x + s.width / 2, 0))
            cuts.append((x0, y - 5, x1, y + 5))
    assert not lvs.check(*without(ly, built.cell, "m3", *cuts), *ref).match


@pytest.mark.parametrize("signal", ["wd_in", "rd_out"])
def test_open_crossing_fails_lvs(eight, signal):
    """A bit of an inner array on its way over the outer one."""
    ly, built, ref = eight
    bit = next(b for a in built.arrays if a.seat is Seat.INNER for b in a.bits if b is not None)
    rect = built.pins[f"{signal}[{bit}]"][0]
    x = rect[2] + 500 if rect[0] == 0 else rect[0] - 500
    assert not lvs.check(*without(ly, built.cell, "m4", across(rect, x)), *ref).match


@pytest.mark.parametrize("net", ["clk", "addr_in[0]", "ce_in"])
@pytest.mark.parametrize("k", [0, 1])
def test_open_trunk_fails_lvs(sixteen, net, k):
    """An input on its way from the pin to one of the two channels, first the M3 and then a via at its end."""
    ly, built, ref = sixteen
    stack = stack_of(built)
    (x0, x1), pin = stack.trunk[net], stack.pins[net]
    y0, y1 = stack.channels[k].lines[net]
    middle = (y0 + pin[0]) / 2
    assert not lvs.check(*without(ly, built.cell, "m3", (x0, middle - 5, x1, middle + 5)), *ref).match
    assert not lvs.check(*without(ly, built.cell, "v3", (x0, y0, x1, y1)), *ref).match


def test_swapped_inputs_of_one_channel_fail_lvs(sixteen):
    """In the netlist two address bits are swapped for the upper two rows of arrays."""
    ly, built, (_, pins) = sixteen
    swap, devices = {"addr_in[0]": "addr_in[1]", "addr_in[1]": "addr_in[0]"}, []
    for a in built.arrays:
        own = macro_layout.reference(a.block, CELL)[0]
        names = {n: a.net(n) for m in own for n in (m.d, m.g, m.s)}
        names = {n: swap.get(net, net) if a.row > 1 else net for n, net in names.items()}
        devices += [replace(m, d=names[m.d], g=names[m.g], s=names[m.s]) for m in own]
    assert not lvs.check(ly, built.cell, devices, pins).match


@pytest.mark.parametrize("net", ["VDD", "VSS"])
def test_open_supply_between_the_channels_fails_lvs(sixteen, net):
    ly, built, ref = sixteen
    y = stack_of(built).pins["clk"][0] - 60
    cuts = []
    for a in (a for a in built.arrays if a.row == 1):
        for s in (s for s in a.block.plan.straps if s.net == net and s.y1 == a.block.height):
            x0, _, x1, _ = a.rect((s.x - s.width / 2, 0, s.x + s.width / 2, 0))
            cuts.append((x0, y - 5, x1, y + 5))
    assert not lvs.check(*without(ly, built.cell, "m3", *cuts), *ref).match


def test_open_bit_beside_the_trunk_fails_lvs(sixteen):
    ly, built, ref = sixteen
    rect = built.pins["rd_out[0]"][0]
    assert rect[0] == 0 and rect[2] + 500 < stack_of(built).left
    assert not lvs.check(*without(ly, built.cell, "m4", across(rect, rect[2] + 500)), *ref).match


@pytest.mark.parametrize("a,b", [("rd_out[0]", "rd_out[1]"), ("wd_in[0]", "wd_in[2]"), ("addr_in[0]", "addr_in[1]"),
                                 ("we_in", "ce_in")])
def test_swapped_pins_fail_lvs(four, a, b):
    ly, built, (devices, pins) = four
    swap = {a: b, b: a}
    wrong = [replace(m, **{t: swap.get(getattr(m, t), getattr(m, t)) for t in "dgs"}) for m in devices]
    assert not lvs.check(ly, built.cell, wrong, pins).match


def test_wrong_threshold_fails_lvs():
    """One of the LVT gates on the critical path is RVT in the netlist, and the other way round."""
    ly, built, ref = build(64, 2, count=1)
    assert lvs.check(ly, built.cell, *ref).match
    logic = built.parts[0]
    for vt, other in (("lvt", "rvt"), ("rvt", "lvt")):
        wrong = next(g for g in logic.netlist.gates if g.vt == vt)
        gates = [replace(g, vt=other) if g is wrong else g for g in logic.netlist.gates]
        parts = [replace(logic, netlist=replace(logic.netlist, gates=gates)), *built.parts[1:]]
        assert not lvs.check(ly, built.cell, *assembly.reference(replace(built, parts=parts), CELL)).match


@needs_klayout
def test_gap_between_arrays_needs_its_fill(four, tmp_path):
    """Without the fins and gates that assembly.py adds, both are interrupted."""
    ly, built, _ = four
    a = next(a for a in built.arrays if a.left)
    gap = a.x, 0, a.x + assembly.GAP, built.height
    assert not markers(*without(ly, built.cell, "gate"), tmp_path)
    for layer in ("gate", "fin"):
        assert markers(*without(ly, built.cell, layer, gap), tmp_path)


@needs_klayout
def test_gaps_around_the_trunk_need_their_fill(sixteen, tmp_path):
    """Between the two channels, below the upper edge of the arrays there, and under the trunk."""
    ly, built, _ = sixteen
    stack = stack_of(built)
    y = stack.pins["clk"][0]
    a = next(a for a in built.arrays if a.row == 1 and a.left)
    assert not markers(*without(ly, built.cell, "gate"), tmp_path)
    for gap in ((stack.left, y, built.width, y + 200), a.rect((a.block.plan.right, a.block.height - 100, a.block.width,
                                                               a.block.height)), (0, 5000, stack.left, 6000)):
        assert markers(*without(ly, built.cell, "gate", gap), tmp_path), gap
