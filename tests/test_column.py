"""Precharge, write mux and read mux: damaged copies must fail, and the three must work next to a real
array. tests/test_blocks.py checks each of them on its own."""
import klayout.db as kdb
import pytest
from conftest import needs_klayout, without

from asap7_sram import array, geom, tech
from asap7_sram.cells import BITCELLS
from asap7_sram.cells import bitcell as bitcells
from asap7_sram.cells.column import Precharge, ReadMux, WriteMux
from asap7_sram.cells.periphery import BIT, BL_ENTRY, BL_TRACKS, END, reference_devices
from asap7_sram.verify import drc, lvs

CHAIN = (Precharge, WriteMux, ReadMux)  # in order from the array


def matches(ly, top, devices, pins, bulk=True):
    ref = lvs.reference(top.name, devices, pins, bulk=bulk)
    return lvs.compare(lvs.extract(ly, top, bulk=bulk), ref).match


def rules(ly, top, path):
    return {m.rule for m in drc.run(geom.write_gds(ly, top, path))}


@pytest.fixture
def drawn(request):
    ly = geom.new_layout()
    return ly, request.param.build(ly, 4), request.param


# Columns are 216 tall and start at y = 0; odd ones are upside down.
@pytest.mark.parametrize("drawn,layer,rects", [
    (Precharge, "v1", [(153, 27, 171, 45)]),
    (Precharge, "v0", [(x, y, x + 18, y + 18) for x in (99, 261) for y in (-76.5, 922.5)]),
    (WriteMux, "lig", [(230, 402, 246, 418)]),
    (WriteMux, "gcut", [(0, 200, 486, 232)]),
    (WriteMux, "v2", [(207, 351, 225, 369)]),
    (WriteMux, "m1", [(99, 99, 333, 765)]),
    (WriteMux, "v1", [(x - 9, y - 9, x + 9, y + 9) for x in (108, 216, 324, 432) for y in (0, 864)]),
    (ReadMux, "v1", [(153, 369, 171, 387)]),
    (ReadMux, "gcut", [(0, 632, 378, 664)]),
    (ReadMux, "m1", [(334, -80, 350, -50), (334, 910, 350, 945)]),
], ids=["precharge: BL0 open", "precharge: no well taps", "write mux: half of WY1 open", "write mux: WY0 on WY1",
        "write mux: WDL not on M4", "write mux: write lines cut", "write mux: no substrate taps",
        "read mux: RDL not on M2", "read mux: YB2 on YB3", "read mux: no well taps"], indirect=["drawn"])
def test_broken_block_fails_lvs(drawn, layer, rects):
    ly, top, block = drawn
    ref = reference_devices(block, 4)
    # the same copy with nothing removed must match, or the second check would prove nothing
    assert matches(*without(ly, top, layer), *ref)
    assert not matches(*without(ly, top, layer, *rects), *ref)


@pytest.mark.parametrize("drawn,layer,rects,rule", [
    (Precharge, "active", [(0, -135, 324, -10), (0, 874, 324, 999)], "ACTIVE.LUP.1"),
    (WriteMux, "m2", [(12, 27, 20, 45)], "M2.W.1"),
    (ReadMux, "m1", [(261, 189, 279, 194)], "M1.S.2"),
], ids=["precharge: no well taps", "write mux: thin bitline", "read mux: short BLB pad"], indirect=["drawn"])
@needs_klayout
def test_broken_block_fails_drc(drawn, layer, rects, rule, tmp_path):
    ly, top, _ = drawn
    assert rules(*without(ly, top, layer), tmp_path / "control.gds") == set()
    assert rule in rules(*without(ly, top, layer, *rects), tmp_path / "damaged.gds")


@pytest.fixture(scope="module")
def chain():
    """array + precharge + write mux + read mux, column 0 of all at y = 0: (layout, cell, reference)."""
    rows, cols, cell = 16, 8, BITCELLS["111"]
    ly = geom.new_layout()
    core = array.array(ly, cell, rows, cols, dummies=1)
    devices, pins = bitcells.reference_devices(cell, rows, cols, 1, 1)
    parts = [(core, 0, -END)]
    x = 2 * cell.ROW_END + (rows + 2) * cell.WIDTH
    for block in CHAIN:
        parts.append((block.build(ly, cols), x, 0))
        x += block.DEPTH
        more, names = reference_devices(block, cols)
        devices, pins = devices + more, pins + [n for n in names if n not in pins]
    top = ly.create_cell("chain")
    for part, px, py in parts:
        at = kdb.Trans(kdb.Vector(geom.dbu(px), geom.dbu(py)))
        top.insert(kdb.CellInstArray(part.cell_index(), at))
        # LVS only reads the labels of the top cell. The bitlines are named by the array and the blocks.
        for m in ("m1", "m2", "m3", "m4"):
            li = ly.layer(tech.LAYERS[m][0], tech.LABEL_DATATYPE)
            for s in part.shapes(li).each(kdb.Shapes.STexts):
                top.shapes(li).insert(s.text.transformed(at))
    return ly, top, (devices, pins)


@needs_klayout
def test_chain_next_to_an_array_is_drc_clean(chain, tmp_path):
    ly, top, _ = chain
    markers = drc.run(geom.write_gds(ly, top, tmp_path / "chain.gds"))
    assert not markers, drc.summary(markers)


# Without bulk, only metal connects the supplies: a well or the substrate cannot stand in for a strap.
@pytest.mark.parametrize("bulk", [True, False])
def test_chain_next_to_an_array_matches(chain, bulk):
    ly, top, ref = chain
    assert matches(*without(ly, top, "m2"), *ref, bulk)
    # open BLB5 where the array meets the precharge block
    y = 216 * 5 + 54
    assert not matches(*without(ly, top, "m2", (2260, y - 9, 2276, y + 9)), *ref, bulk)


@pytest.mark.parametrize("block", CHAIN)
def test_metal_alone_connects_the_block(block):
    ly = geom.new_layout()
    assert matches(ly, block.build(ly, 8), *reference_devices(block, 8), bulk=False)


def test_precharge_supply_needs_its_m1():
    """Opens both M1 lines that join the VDD rails between columns 1 and 2."""
    ly = geom.new_layout()
    top, ref = Precharge.build(ly, 4), reference_devices(Precharge, 4)
    assert matches(*without(ly, top, "m1"), *ref, bulk=False)
    cut = without(ly, top, "m1", (99, 420, 117, 444), (261, 420, 279, 444))
    assert not matches(*cut, *ref, bulk=False)


@pytest.mark.parametrize("block", CHAIN)
def test_bl_and_blb_have_the_same_metal(block):
    """Follows each bitline from its left edge pin down to its contact."""
    ly = geom.new_layout()
    top = block.build(ly, 4)
    region = {n: kdb.Region(top.begin_shapes_rec(ly.layer(*tech.LAYERS[n]))).merged()
              for n in ("m2", "v1", "m1", "v0", "lisd", "sdt")}
    for col in range(4):
        length = []
        for y in (BL_ENTRY if block is Precharge else BL_TRACKS).values():
            pin = kdb.Region(kdb.Box(*map(geom.dbu, (1, 216 * col + y - 2, 3, 216 * col + y + 2))))
            net = {"m2": region["m2"].interacting(pin)}
            for upper, lower in zip(region, list(region)[1:]):
                net[lower] = region[lower].interacting(net[upper])
            assert net["sdt"].count() == 1
            length.append(sum(net[m].area() for m in ("m1", "m2")) / geom.dbu(1) ** 2 / 18)
        assert length[0] == pytest.approx(length[1], abs=11)


@pytest.mark.parametrize("block", CHAIN)
def test_every_joint_of_the_straps_connects(block):
    """With M1 and gates cut between all bits, only its own joint holds a bit on the M3 line."""
    ly = geom.new_layout()
    top, ref = block.build(ly, 8), reference_devices(block, 8)
    lines = [(block.LINES[net], x, column) for net, (x, column) in block.STRAPS.items()]
    cut = without(ly, top, "m1", *((x - 9, BIT * k - 9, x + 9, BIT * k + 9) for x, *_ in lines for k in range(3)))
    cut = without(*cut, "gate", *((0, BIT * k - 9, block.DEPTH, BIT * k + 9) for k in range(3)))
    assert matches(*without(*cut, "v2"), *ref)
    half = block.STRAP_WIDTH / 2
    for _, x, column in lines:
        y = 216 * column + (144 if column % 2 else 72)
        for bit in range(2):
            joint = x - half, BIT * bit + y - 9, x + half, BIT * bit + y + 9
            assert not matches(*without(*cut, "v2", joint), *ref)


@needs_klayout
def test_narrow_via_under_a_strap_fails_drc(tmp_path):
    ly = geom.new_layout()
    top = Precharge.build(ly, 4)
    assert rules(*without(ly, top, "v2"), tmp_path / "control.gds") == set()
    assert rules(*without(ly, top, "v2", (63, 63, 90, 81)), tmp_path / "damaged.gds") == {"V2.M3.AUX.2"}


@pytest.mark.parametrize("units", [0, 6, 260])
def test_impossible_sizes_are_rejected(units):
    with pytest.raises(ValueError):
        ReadMux.build(geom.new_layout(), units)
