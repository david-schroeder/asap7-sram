"""Finished arrays must pass every DRC rule, outline included, and match their netlist down to the
wells and the substrate."""
import klayout.db as kdb
import pytest
from conftest import needs_klayout

from asap7_sram import array, geom, tech
from asap7_sram.cells import BITCELLS
from asap7_sram.cells.bitcell import reference_devices
from asap7_sram.verify import drc, lvs

CELL = BITCELLS["111"]


def matches(ly, top, bitcell, rows, cols, dummies):
    ref = lvs.reference(top.name, *reference_devices(bitcell, rows, cols, dummies, dummies), bulk=True)
    return lvs.compare(lvs.extract(ly, top, bulk=True), ref).match


def without(ly, top, layer, *rects):
    """Flat copy of `top` with `layer` removed inside the given rectangles (nm, array coordinates)."""
    copy, cell = lvs.flat_copy(ly, top)
    shapes = cell.shapes(copy.layer(*tech.LAYERS[layer]))
    before = kdb.Region(shapes)
    after = before - kdb.Region([kdb.Box(*map(geom.dbu, r)) for r in rects])
    assert not rects or not (before ^ after).is_empty(), "nothing removed"
    shapes.clear()
    shapes.insert(after)
    return copy, cell


@pytest.mark.parametrize("rows,cols,dummies", [(2, 2, 0), (4, 2, 1), (16, 8, 1), (4, 4, 2)])
@pytest.mark.parametrize("name", BITCELLS)
@needs_klayout
def test_array_is_clean_and_matches(name, rows, cols, dummies, tmp_path):
    ly = geom.new_layout()
    top = array.array(ly, BITCELLS[name], rows, cols, dummies)
    markers = drc.run(geom.write_gds(ly, top, tmp_path / "array.gds"))
    assert not markers, drc.summary(markers)
    assert matches(ly, top, BITCELLS[name], rows, cols, dummies)


@pytest.fixture
def small():
    ly = geom.new_layout()
    return ly, array.array(ly, CELL, 4, 2, 1)


# Array outline of `small`: x 0..972, y 0..972, core from (162, 54). Column 0 is a dummy column.
@pytest.mark.parametrize("layer,rects", [
    ("active", [(0, y - 41, 162, y + 41) for y in (162, 378, 594, 810)]
     + [(810, y - 41, 972, y + 41) for y in (162, 378, 594, 810)]),
    ("v2", [(80, 144, 140, 180), (832, 144, 892, 180)]),
    ("v1", [(99, 90, 117, 240), (855, 90, 873, 240)]),
    ("v1", [(189, 40, 243, 68), (189, 904, 243, 932)]),
], ids=["no well taps", "one column cut off from VDD", "dummy bitlines not tied", "dummy wordline not tied"])
def test_broken_array_fails_lvs(small, layer, rects):
    # the same copy with nothing removed must match, or the second check would prove nothing
    assert matches(*without(*small, layer), CELL, 4, 2, 1)
    assert not matches(*without(*small, layer, *rects), CELL, 4, 2, 1)


@needs_klayout
def test_missing_taps_fail_latchup_rule(small, tmp_path):
    bare = without(*small, "active", (0, 0, 100, 972), (872, 0, 972, 972))
    rules = {m.rule for m in drc.run(geom.write_gds(*bare, tmp_path / "bare.gds"))}
    assert rules == {"ACTIVE.LUP.1"}


@pytest.mark.parametrize("rows,cols", [(3, 2), (2, 3), (1000, 2)])
def test_impossible_sizes_are_rejected(rows, cols):
    with pytest.raises(ValueError):
        array.array(geom.new_layout(), CELL, rows, cols)
