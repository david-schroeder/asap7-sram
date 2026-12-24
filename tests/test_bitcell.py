"""Every bitcell must be DRC clean inside a tile and match its netlist. The `broken` tests damage
the cell on purpose, to show that the checks would notice."""
import klayout.db as kdb
import pytest
from conftest import needs_klayout

from asap7_sram import array, geom, tech
from asap7_sram.cells import BITCELLS
from asap7_sram.cells.bitcell import reference_devices
from asap7_sram.cli import PENDING_RULES
from asap7_sram.verify import drc, lvs

ROWS, COLS = 6, 4


def build(bitcell, damage=None, rows=ROWS, cols=COLS):
    ly = geom.new_layout()
    cell = bitcell.build(ly)
    if damage:
        damage(ly, cell)
    return ly, array.tile(ly, bitcell, rows, cols)


def erase(layer, x, y):
    """Remove the shapes of `layer` that cover the point (x, y) nm."""
    def damage(ly, cell):
        shapes = cell.shapes(ly.layer(*tech.LAYERS[layer]))
        point = kdb.Point(geom.dbu(x), geom.dbu(y))
        hit = [s for s in shapes.each() if s.is_box() and s.box.contains(point)]
        assert hit, "nothing to erase"
        for s in hit:
            shapes.erase(s)
    return damage


def add(layer, *rect):
    def damage(ly, cell):
        cell.shapes(ly.layer(*tech.LAYERS[layer])).insert(kdb.Box(*map(geom.dbu, rect)))
    return damage


def interior_rules(ly, top, bitcell, tmp_path):
    markers = drc.run(geom.write_gds(ly, top, tmp_path / "tile.gds"))
    inner = drc.interior(markers, bitcell.WIDTH * ROWS, bitcell.HEIGHT * COLS, bitcell.WIDTH)
    return {m.rule for m in inner} - PENDING_RULES


def matches(ly, top, bitcell, rows=ROWS, cols=COLS):
    ref = lvs.reference(top.name, *reference_devices(bitcell, rows, cols))
    return lvs.compare(lvs.extract(ly, top, ("VDD", "VSS")), ref).match


@pytest.mark.parametrize("name", BITCELLS)
@needs_klayout
def test_drc_clean_inside_tile(name, tmp_path):
    ly, top = build(BITCELLS[name])
    assert interior_rules(ly, top, BITCELLS[name], tmp_path) == set()


@pytest.mark.parametrize("rows,cols", [(1, 1), (2, 2), (5, 3), (16, 8)])
@pytest.mark.parametrize("name", BITCELLS)
def test_lvs(name, rows, cols):
    ly, top = build(BITCELLS[name], rows=rows, cols=cols)
    assert matches(ly, top, BITCELLS[name], rows, cols)


@pytest.mark.parametrize("damage,rule", [
    (add("active", 0, 40.5, 108, 50), "ACTIVE.W.2"),
    (add("gcut", 54, 62.5, 108, 70), "LIG.GCUT.S.11"),
    (add("lisd", 12, 70, 20, 90), "LISD.S.2"),
    (add("lig", 86, 73, 90, 130), "LIG.LISD.S.6"),
    (add("m1", 9, 72, 30, 90), "M1.S.2"),
    (add("m1", -9, 36, 9, 46), "M1.S.4"),
    (add("m2", 0, 63, 108, 85), "M2.S.1"),
], ids=lambda v: v if isinstance(v, str) else "")
@needs_klayout
def test_broken_cell_fails_drc(damage, rule, tmp_path):
    ly, top = build(BITCELLS["111"], damage)
    assert rule in interior_rules(ly, top, BITCELLS["111"], tmp_path)


@pytest.mark.parametrize("damage", [
    erase("lig", 80, 81), erase("v0", 54, 0), erase("gcut", 81, 54), erase("sramvt", 54, 108),
    add("m1", 9, 100, 45, 110), add("lisd", 42, 90, 66, 125),
], ids=["no cross-couple", "no wordline contact", "gate not cut", "wrong threshold",
        "wordline shorted to VDD", "Q shorted to QB"])
def test_broken_cell_fails_lvs(damage):
    ly, top = build(BITCELLS["111"], damage)
    assert not matches(ly, top, BITCELLS["111"])


def test_off_grid_coordinates_are_rejected():
    with pytest.raises(ValueError):
        geom.dbu(0.1)
