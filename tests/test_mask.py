"""Write masks, with a bit of w_mask_in for every bit of data and with bits that share one: layouts with damaged copies,
and whole accesses in simulation."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest
from conftest import needs_klayout, needs_pdk, needs_sim, without

from asap7_sram import control, geom, macro_layout, views
from asap7_sram.cells import BITCELLS
from asap7_sram.macro_layout import assembly, openroad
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
                    assert a.net(f"w_mask_in[{i // a.block.mask}]") == f"w_mask_in[{bit // mask}]"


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
@pytest.mark.parametrize("bits,count,mask", [(8, 1, 3), (9, 2, 2), (6, 4, 6), (24, 4, 8), (2, 2, 2), (72, 4, 8)])
def test_impossible_masks_are_rejected(bits, count, mask):
    """Among them one bit per array, and arrays that would get more columns than they may have."""
    with pytest.raises(ValueError, match="share"):
        assembly.build(geom.new_layout(), CELL, 64, bits, count=count, mask=mask)


def test_a_bit_with_its_own_mask_has_the_same_rows():
    """One row for each register and one for everything else, see macro_layout.floorplan.STRIP."""
    n = control.bit_slice(masked=True)
    register = control.widths()["DFFHQNx1"]
    assert Counter(g.cell for g in n.gates)["DFFHQNx1"] == 2 and n.width() <= 3 * register


# --- simulation --------------------------------------------------------------------------------------------

FAR, NEAR = 3, 63
CYCLE = {"TT": 400, "SS": 500, "FF": 340}


def masked(corner: str, mask: int) -> cycles.Result:
    """Bits 0 and 7 are modelled. Both change in turn while the other one is masked, then neither does."""
    high = 1 << 7 // mask
    ops = [Op(FAR, 0x81, we=True, mask=1), Op(FAR), Op(FAR, 0x80, we=True, mask=high), Op(FAR),
           Op(FAR, 0, we=True, mask=0), Op(FAR), Op(FAR, 0, we=True), Op(FAR)]
    return access.simulate(ops, corner, CYCLE[corner], memory={FAR: 0, NEAR: 0x81}, mask=mask)


@pytest.fixture(scope="module")
def writes():
    models.osdi()
    jobs = [("TT", 1), ("SS", 1), ("FF", 1), ("TT", 4), ("SS", 4)]
    with ThreadPoolExecutor(5) as pool:
        return dict(zip(jobs, pool.map(lambda job: masked(*job), jobs)))


@needs_sim
@pytest.mark.parametrize("corner,mask", [("TT", 1), ("SS", 1), ("FF", 1), ("TT", 4), ("SS", 4)])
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
