"""Write masks, with a bit of w_mask_in for every bit of data and with bits that share one: layouts with damaged copies,
and whole accesses in simulation."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from types import SimpleNamespace

import pytest
from conftest import needs_klayout, needs_pdk, needs_sim, without

from asap7_sram import control, geom, macro_layout, views
from asap7_sram.banks import Bank
from asap7_sram.cells import BITCELLS
from asap7_sram.macro_layout import assembly, logic, openroad
from asap7_sram.macro_layout.floorplan import Seat
from asap7_sram.pex.wires import LENGTHS
from asap7_sram.sim import access, cycles, models
from asap7_sram.sim.cycles import Op
from asap7_sram.verify import drc, lvs

pytestmark = needs_pdk
needs_openroad = pytest.mark.skipif(not openroad.available(), reason="openroad not on PATH")
CELL = BITCELLS["111"]

# (words, bits, arrays, bits per mask bit)
MACROS = {
    "own": (64, 2, 1, 1),
    "shared": (64, 4, 1, 2),
    "own, two arrays with a spare bit": (64, 3, 2, 1),
    "own, crossing": (64, 8, 8, 1),
    "shared, with a spare group": (64, 6, 4, 2),
    "one for two arrays": (64, 8, 4, 4),
    "whole, and parts of others": (64, 28, 4, 4),
    "one for all, in two channels": (64, 15, 16, 15),
}


@pytest.fixture(scope="module")
def build():
    """Every macro once, as (layout, macro, reference netlist)."""
    done = {}

    def get(name):
        if name not in done:
            words, bits, count, mask = MACROS[name]
            ly = geom.new_layout()
            built = assembly.build(ly, CELL, words, bits, count=count, mask=mask)
            done[name] = ly, built, assembly.reference(built, CELL)
        return done[name]

    return get


def markers(ly, cell, path):
    return drc.run(geom.write_gds(ly, cell, path / "x.gds"))


@needs_openroad
@needs_klayout
@pytest.mark.parametrize("name", MACROS)
def test_macro_is_clean_and_matches(build, name, tmp_path):
    ly, built, ref = build(name)
    res = lvs.check(ly, built.cell, *ref)
    assert res.match, res.log[:20]
    found = markers(ly, built.cell, tmp_path)
    assert not found, drc.summary(found)


@needs_openroad
@pytest.mark.parametrize("name", MACROS)
def test_views_have_the_mask(build, name, tmp_path):
    ly, built, _ = build(name)
    _, bits, _, mask = MACROS[name]
    m = macro_layout.description(built)
    assert m.signals["w_mask_in"] == (bits // mask, "input") and m.name.endswith(f"_m{mask}")
    text = {p.suffix: p.read_text() for p in views.write(m, ly, built.cell, tmp_path)}
    assert text[".lef"].count("  PIN w_mask_in[") == bits // mask
    assert f"[{bits // mask - 1}:0] w_mask_in" in text[".v"] and "bus(w_mask_in)" in text[".lib"]


@needs_openroad
def test_every_bit_gets_its_mask_bit(build):
    """By the reference that the layout matches: the register of each mask bit drives the WM of its bits only."""
    for name, (_, bits, count, mask) in MACROS.items():
        built = build(name)[1]
        if count == 1:
            continue
        for a in built.arrays:
            for i, bit in enumerate(a.bits):
                if bit is not None:
                    starts = [first for first, _ in logic.shared_masks(a.block.mask, a.block.bits)] or range(i + 1)
                    register = sum(first <= i for first in starts) - 1
                    assert a.net(f"w_mask_in[{register}]") == f"w_mask_in[{bit // mask}]"


@pytest.mark.parametrize("groups,together,count,parts", [
    (6, 11, 4, (11, 6)),  # half a group more in each array
    (9, 8, 4, (8, 8, 2)), (7, 4, 4, (4, 2, 1)), (8, 9, 4, (9, 9)), (2, 4, 4, (2,)),
    (3, 2, 4, (2,)),  # as many bits as two halves would be, but with one register less
    (57, 1, 4, (1,) * 15), (32, 8, 16, (8, 8)), (1, 15, 16, (1,)), (2, 18, 3, (6, 6))])
def test_groups_are_shared_evenly(groups, together, count, parts):
    assert tuple(part for part, _ in assembly.share(groups, together, count)) == parts


def test_every_group_has_a_place():
    """For all sizes. Never more bits per array than with whole groups only, and nearly always within the limit."""
    too_many = total = 0
    for count in (2, 3, 4, 8, 12, 16):
        for together in range(1, 73):
            for groups in range(1, 18 * count // together + 1):
                parts = assembly.share(groups, together, count)
                each = sum(part for part, _ in parts)
                assert sum(count // arrays for _, arrays in parts) >= groups
                assert all(part * arrays >= together for part, arrays in parts)
                assert -(-groups * together // count) <= each <= together * -(-groups // count)
                too_many, total = too_many + (each > 18), total + 1
    assert too_many < total / 200


def stub(bits: int, registers: int, seat: Seat):
    """What assembly.py needs of an array to number its bits and to arrange the channels."""
    pins = {f"{signal}[{i}]": ((0, y, 84, y + 24),) for i in range(bits)
            for signal, y in (("rd_out", 864 * i + 5000 + 480 * (seat is Seat.INNER)), ("wd_in", 864 * i + 5240))}
    pins |= dict.fromkeys(("addr_in[0]", "addr_in[1]", "we_in", "ce_in"), ((0, 0, 18, 60),))
    pins |= {f"w_mask_in[{r}]": ((36 * r, 0, 36 * r + 18, 60),) for r in range(registers)}
    return SimpleNamespace(pins=pins, width=5508, height=864 * bits + 5000, plan=SimpleNamespace(origin=(0, 1200)))


@pytest.mark.parametrize("number,count", [(1, 2), (1, 4), (1, 8), (1, 12), (1, 16), (2, 3), (2, 4)])
def test_mask_lines_of_opposite_arrays_do_not_meet(number, count):
    """They go down and up to registers at the same x. If these need different mask bits, the one for the lower array
    has to have the lower line."""
    seats = {2: ("edge",), 4: ("crossed", "inner")}
    kinds = {f"bank{k}": (Seat.EDGE, Bank(k, number)) for k in range(number)} if number > 1 else {
        name: (Seat[name.upper()], None) for name in seats[assembly.ABREAST[count]]}
    high = count if number > 1 else count // assembly.ABREAST[count]
    for mask in range(2, 19):
        for groups in range(1, 18 * count // mask + 1):
            pattern, bits = assembly.share(groups, mask, count), groups * mask
            blocks = {k: stub(sum(part for part, _ in pattern), len(pattern), seat) for k, (seat, _) in kinds.items()}
            needed = [set()] * high
            for _ in range(2):
                stack = assembly._Stack.make(next(iter(blocks.values())), high, 312, number, needed)
                arrays = assembly._number(assembly._place(blocks, kinds, high, stack, mask), pattern, bits, mask)
                needed = [{a.net(f"w_mask_in[{m}]") for a in arrays if a.row == row for m in range(len(pattern))}
                          for row in range(high)]
            at = {(a.row, a.x): a for a in arrays}
            for a in (a for a in arrays if a.lower):
                lines = stack.channels[a.row // 2].lines
                for m in range(len(pattern)):
                    below, above = (b.net(f"w_mask_in[{m}]") for b in (a, at[a.row + 1, a.x]))
                    assert below == above or lines[below][0] < lines[above][0]


@needs_openroad
@pytest.mark.parametrize("name", ["own", "shared"])
def test_undamaged_copy_matches(build, name):
    ly, built, ref = build(name)
    for metal in ("m2", "m3", "m4"):
        assert lvs.check(*without(ly, built.cell, metal), *ref).match


@needs_openroad
@pytest.mark.parametrize("name,line", [("own", "WM0"), ("own", "WM1"), ("shared", "WM0"), ("shared", "WM1"),
                                       ("shared", "WM3")])
def test_open_mask_line_fails_lvs(build, name, line):
    """The line is cut just before the write driver's end, also that of a bit that shares its register."""
    ly, built, ref = build(name)
    metal, (x0, y0, _, y1) = built.joints[line]
    assert not lvs.check(*without(ly, built.cell, metal, (x0 - 30, y0, x0 - 10, y1)), *ref).match


@needs_openroad
@pytest.mark.parametrize("name", ["own", "shared"])
def test_swapped_masks_fail_lvs(build, name):
    ly, built, (devices, pins) = build(name)
    swap = {"w_mask_in[0]": "w_mask_in[1]", "w_mask_in[1]": "w_mask_in[0]"}
    wrong = [replace(m, **{t: swap.get(getattr(m, t), getattr(m, t)) for t in "dgs"}) for m in devices]
    assert not lvs.check(ly, built.cell, wrong, pins).match


@needs_openroad
def test_open_mask_of_a_shared_group_fails_lvs(build):
    """The bit that a quarter of the arrays' groups has: in one of the arrays its register is cut off."""
    ly, built, ref = build("whole, and parts of others")
    assert built.arrays[0].block.mask == (4, 2, 1)
    assert lvs.check(*without(ly, built.cell, "m3"), *ref).match
    a = built.arrays[-1]
    x0, y0, x1, y1 = a.rect(a.block.pins["w_mask_in[2]"][0])
    y = y1 + 10 if a.lower else y0 - 10
    assert not lvs.check(*without(ly, built.cell, "m3", (x0, y - 5, x1, y + 5)), *ref).match


@needs_openroad
def test_open_mask_between_two_channels_fails_lvs(build):
    ly, built, ref = build("one for all, in two channels")
    masks = [{"w_mask_in[0]"}] * 4
    stack = assembly._Stack.make(built.arrays[0].block, 4, assembly.CLK_WIDTH[16], 1, masks)
    x0, x1 = stack.trunk["w_mask_in[0]"]
    y = stack.pins["w_mask_in[0]"][1] + 1000
    assert lvs.check(*without(ly, built.cell, "m3"), *ref).match
    assert not lvs.check(*without(ly, built.cell, "m3", (x0, y - 5, x1, y + 5)), *ref).match


@needs_openroad
def test_open_crossing_and_drop_fail_lvs(build):
    """A mask bit on its way over another array, and one that two arrays share on its way to the second."""
    ly, built, ref = build("own, crossing")
    a = next(a for a in built.arrays if a.seat is macro_layout.floorplan.Seat.INNER)
    x0, y0, x1, y1 = built.pins[f"w_mask_in[{a.bits[0]}]"][0]
    x = x1 + 500 if x0 == 0 else x0 - 500
    assert lvs.check(*without(ly, built.cell, "m4"), *ref).match
    assert not lvs.check(*without(ly, built.cell, "m4", (x - 10, y0 - 1, x + 10, y1 + 1)), *ref).match
    ly, built, ref = build("one for two arrays")
    assert lvs.check(*without(ly, built.cell, "m3"), *ref).match
    for a in built.arrays:
        x0, y0, x1, y1 = a.rect(a.block.pins["w_mask_in[0]"][0])
        y = y1 + 10 if a.lower else y0 - 10
        assert not lvs.check(*without(ly, built.cell, "m3", (x0, y - 5, x1, y + 5)), *ref).match


@needs_openroad
@pytest.mark.parametrize("bits,mask", [(8, 3), (9, 2), (8, 16), (8, 0)])
def test_impossible_masks_are_rejected(bits, mask):
    with pytest.raises(ValueError, match="share"):
        assembly.build(geom.new_layout(), CELL, 64, bits, mask=mask)


@pytest.mark.parametrize("words,bits,mask,split", [(64, 66, 11, (1, 4)), (64, 72, 8, (1, 4)), (512, 72, 9, (1, 4)),
                                                   (64, 143, 13, (1, 12)), (1024, 36, 4, (4, 2))])
def test_split_with_a_mask(words, bits, mask, split):
    """64 x 143 would need 19 bits per array with 8 of them."""
    assert assembly.split(words, bits, mask) == split


def test_a_bit_with_its_own_mask_has_the_same_rows():
    """One row for each register and one for everything else, see macro_layout.floorplan.STRIP."""
    n = control.bit_slice(masked=True)
    register = control.widths()["DFFHQNx1"]
    assert Counter(g.cell for g in n.gates)["DFFHQNx1"] == 2 and n.width() <= 3 * register


# --- simulation --------------------------------------------------------------------------------------------

FAR, NEAR = 3, 63
CYCLE = {"TT": 400, "SS": 500, "FF": 340}


def test_which_bits_a_mask_bit_writes():
    """Also if a macro divides them unevenly among its arrays. Then an array has a number of bits for each register."""
    def left(mask) -> int:
        return cycles.written(Op(FAR, 0b000111, we=True, mask=0b010), 0b111000, mask)

    assert [cycles.mask_bit((1, 3, 2), b) for b in range(6)] == [0, 1, 1, 1, 2, 2]
    assert left((1, 3, 2)) == 0b110110 and left((2, 2, 2)) == left(2) == 0b110100 and left(None) == 0b000111


def masked(corner: str, mask: int) -> cycles.Result:
    """Bits 0 and 7 are modelled. Both change in turn while the other one is masked, then neither does. With 2 bits per
    mask bit its register is far away, as if it had no room beside the bits: 16.3 um in a bank of 64 x 64."""
    wires = LENGTHS | {"WM": 20.0} if mask == 2 else LENGTHS
    high = 1 << 7 // mask
    ops = [Op(FAR, 0x81, we=True, mask=1), Op(FAR), Op(FAR, 0x80, we=True, mask=high), Op(FAR),
           Op(FAR, 0, we=True, mask=0), Op(FAR), Op(FAR, 0, we=True), Op(FAR)]
    return access.simulate(ops, corner, CYCLE[corner], memory={FAR: 0, NEAR: 0x81}, mask=mask, wires=wires)


@pytest.fixture(scope="module")
def writes():
    models.osdi()
    jobs = [(corner, mask) for mask in (1, 2) for corner in ("TT", "SS", "FF")] + [("TT", 4), ("SS", 4)]
    with ThreadPoolExecutor(5) as pool:
        return dict(zip(jobs, pool.map(lambda job: masked(*job), jobs)))


@needs_sim
@pytest.mark.parametrize("corner,mask", [("TT", 1), ("SS", 1), ("FF", 1), ("TT", 2), ("SS", 2), ("FF", 2), ("TT", 4),
                                         ("SS", 4)])
def test_only_masked_bits_are_written(writes, corner, mask):
    r = writes[corner, mask]
    assert r.ok, r
    assert [c.output for c in r.cycles] == [0, 1, 1, 0x81, 0x81, 0x81, 0x81, 0]


@needs_sim
def test_a_mask_that_is_ignored_is_noticed(monkeypatch):
    """The mask register gets its bit inverted."""
    bit_slice = control.bit_slice

    def wrong(*args):
        n = bit_slice(*args)
        n.gates = [replace(g, cell="BUFx3") if g.nets.get("Y") == "WM" else g for g in n.gates]
        return n

    monkeypatch.setattr(control, "bit_slice", wrong)
    r = masked("TT", 1)
    assert not r.ok and r.cycles[1].output == 0x80
