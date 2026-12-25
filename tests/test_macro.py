"""The array with all its circuits: clean, matching, and every joint between two blocks is checked."""
import pytest
from conftest import needs_klayout, without

from asap7_sram import geom, macro
from asap7_sram.cells import BITCELLS
from asap7_sram.verify import drc, lvs

CELL, ROWS, COLS = BITCELLS["111"], 16, 8


@pytest.fixture(scope="module")
def built():
    ly = geom.new_layout()
    return ly, macro.datapath(ly, CELL, ROWS, COLS), macro.reference(CELL, ROWS, COLS)


sizes = pytest.mark.parametrize("rows,cols,masked", [(4, 4, False), (16, 8, False), (16, 8, True), (32, 8, False),
                                                     (64, 4, False), (128, 4, True)])


@needs_klayout
@sizes
def test_datapath_is_drc_clean(rows, cols, masked, tmp_path):
    ly = geom.new_layout()
    markers = drc.run(geom.write_gds(ly, macro.datapath(ly, CELL, rows, cols, masked), tmp_path / "x.gds"))
    assert not markers, drc.summary(markers)


@sizes
def test_datapath_matches(rows, cols, masked):
    ly = geom.new_layout()
    res = lvs.check(ly, macro.datapath(ly, CELL, rows, cols, masked), *macro.reference(CELL, rows, cols, masked))
    assert res.match, res.log[:20]


def test_write_mask_is_not_optional_for_lvs():
    ly = geom.new_layout()
    top = macro.datapath(ly, CELL, 4, 4, True)
    assert lvs.check(ly, top, *macro.reference(CELL, 4, 4, True)).match
    assert not lvs.check(ly, top, *macro.reference(CELL, 4, 4)).match


def test_undamaged_copy_matches(built):
    ly, top, ref = built
    assert lvs.check(*without(ly, top, "m1"), *ref).match


# Column blocks start at x = 1998 (precharge), 2322, 2808 (read mux), 3186 (sense amp), 3618 (write driver)
@pytest.mark.parametrize("layer,rect", [
    ("m1", (40, -280, 68, -260)),
    ("m2", (1990, 40, 2006, 68)),
    ("m2", (2314, 22, 2330, 50)),
    ("m2", (2800, 166, 2816, 194)),
    ("m2", (3178, 364, 3194, 392)),
    ("m4", (3300, 380, 3360, 412)),
    ("m4", (3300, 476, 3360, 508)),
    ("m2", (3700, 274, 3720, 302)),
    ("v1", (18, -1674, 36, -1098)),
], ids=["wordline to driver", "bitline to precharge", "precharge to write mux", "write mux to read mux",
        "read mux to sense amp", "write driver to write mux, WDL", "write driver to write mux, WDLB",
        "sense amp to output", "row 0 off its address line"])
def test_open_joint_fails_lvs(built, layer, rect):
    ly, top, ref = built
    assert not lvs.check(*without(ly, top, layer, rect), *ref).match


def test_swapped_address_lines_fail_lvs(built):
    ly, top, (devices, pins) = built
    swap = {"XA0": "XA1", "XA1": "XA0"}
    wrong = [type(m)(m.model, m.d, swap.get(m.g, m.g), m.s, m.nfin) for m in devices]
    assert not lvs.check(ly, top, wrong, pins).match


@pytest.mark.parametrize("rows,cols", [(12, 8), (256, 8), (2, 8), (16, 6), (16, 0)])
def test_impossible_sizes_are_rejected(rows, cols):
    with pytest.raises(ValueError):
        macro.datapath(geom.new_layout(), CELL, rows, cols)
