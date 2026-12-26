"""Macros of several arrays. The damaged versions are copies of the smallest ones that have every kind of joint: four
arrays of one bit each, of which one is spare, and eight arrays for the bits that cross another array."""
from collections import Counter
from dataclasses import replace

import pytest
from conftest import needs_klayout, needs_pdk, without

from asap7_sram import characterized, geom, macro_layout, tech, views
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


@pytest.fixture(scope="module", params=["two", "four", "eight", "four with RVT cells"])
def macro(request):
    if request.param == "two":
        return build(64, 4, count=2)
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
                                              (256, 37, 4), (256, 57, 4), (256, 120, 8), (256, 144, 8)])
def test_choice_of_the_split(words, bits, count):
    assert assembly.split(words, bits) == (1, count)


@pytest.mark.parametrize("words,bits", [(256, 145), (62, 8), (64, 0), (48, 8)])
def test_impossible_sizes_are_rejected(words, bits):
    with pytest.raises(ValueError):
        build(words, bits)


@pytest.mark.parametrize("fixture", ["four", "eight"])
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


@pytest.mark.parametrize("fixture", ["four", "eight"])
def test_undamaged_copy_matches(request, fixture):
    ly, built, ref = request.getfixturevalue(fixture)
    for layer in ("m3", "m4", "v3"):
        assert lvs.check(*without(ly, built.cell, layer), *ref).match


def across(rect, x, half=10):
    """A cut through a wire along x."""
    return x - half, rect[1] - 1, x + half, rect[3] + 1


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
