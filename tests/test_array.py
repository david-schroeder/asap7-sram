"""Finished arrays must pass every DRC rule, outline included, and match their netlist down to the
wells and the substrate."""
import pytest
from conftest import needs_klayout, without

from asap7_sram import array, geom
from asap7_sram.cells import BITCELLS
from asap7_sram.cells.bitcell import reference_devices
from asap7_sram.verify import drc, lvs

CELL = BITCELLS["111"]


def matches(ly, top, bitcell, rows, cols, dummies):
    return lvs.check(ly, top, *reference_devices(bitcell, rows, cols, dummies, dummies)).match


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


def test_ground_joined_only_by_the_substrate_fails_lvs():
    """Without dummy rows nothing but the M3 straps joins the ground rails in metal. Comparing with the
    substrate alone would not notice when they are cut."""
    ly = geom.new_layout()
    top = array.array(ly, CELL, 4, 4, 0)
    cuts = [(10, 460, 60, 500), (696, 460, 746, 500)]
    assert matches(*without(ly, top, "m3"), CELL, 4, 4, 0)
    assert not matches(*without(ly, top, "m3", *cuts), CELL, 4, 4, 0)
    ly, cut = without(ly, top, "m3", *cuts)
    ref = lvs.reference(cut.name, *reference_devices(CELL, 4, 4), bulk=True)
    assert lvs.compare(lvs.extract(ly, cut, bulk=True), ref).match


@needs_klayout
def test_missing_taps_fail_latchup_rule(small, tmp_path):
    bare = without(*small, "active", (0, 0, 100, 972), (872, 0, 972, 972))
    rules = {m.rule for m in drc.run(geom.write_gds(*bare, tmp_path / "bare.gds"))}
    assert rules == {"ACTIVE.LUP.1"}


@pytest.mark.parametrize("rows,cols", [(3, 2), (2, 3), (1000, 2)])
def test_impossible_sizes_are_rejected(rows, cols):
    with pytest.raises(ValueError):
        array.array(geom.new_layout(), CELL, rows, cols)
