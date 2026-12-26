"""Does the DRC deck notice what the design rule manual forbids?

Each case damages one copy of a small finished array and names the rules that must fire there. All
copies sit side by side in one layout, so a single DRC run covers them, plus one undamaged copy of each cell.
Coordinates are nm in the lower left bitcell; negative ones are in the end cells next to it.

CASES use the 6T cell. PORT_CASES use the 2R2W cell, for the rules that the 6T cell does not need: M4 and V3, the LVT
of the read stacks, and the spacings its contacts and pads are squeezed to.
"""
import klayout.db as kdb
import pytest
from conftest import needs_klayout

from asap7_sram import array, geom, tech
from asap7_sram.cells import Bitcell111, Bitcell2R2W
from asap7_sram.verify import drc


def add(layer, *rect):
    return layer, rect, True


def cut(layer, *rect):
    return layer, rect, False


CASES = {
    "WELL.S.1": [add("well", 0, 162, 216, 200)],
    "FIN.W.1": [add("fin", 0, 30.5, 108, 34)],
    "GATE.W.1": [add("gate", 37, -54, 40, 486)],
    "GATE.ACTIVE.EX.2": [cut("active", 58, 67.5, 62, 94.5)],
    "GATE.ACTIVE.S.4": [add("active", -100, 67.5, -95, 148.5)],
    "ACTIVE.W.1": [cut("active", 0, 13.5, 108, 20.5)],
    "ACTIVE.W.2": [add("active", 0, 40.5, 108, 50)],
    "ACTIVE.S.1": [add("active", 0, 40.5, 8, 60)],
    "ACTIVE.S.2A": [add("active", 62, 67.5, 80, 94.5)],
    "ACTIVE.AUX.1": [cut("nselect", 0, 0, 108, 54)],
    "SRAM.ACTIVE.WELL.S.5": [add("well", 0, 50, 216, 54)],
    "SRAM.ACTIVE.WELL.EN.2": [cut("well", 0, 54, 216, 60)],
    "SRAM.ACTIVE.AUX.2": [cut("sramdrc", -162, -54, -108, 486)],
    "SRAM.NSELECT.ACTIVE.EN.3-4": [cut("nselect", 0, 50, 108, 54)],
    "SRAM.PSELECT.ACTIVE.EN.3-4": [cut("pselect", 0, 54, 108, 60)],
    "SRAM.SRAMVT.ACTIVE.EN.3-4": [cut("sramvt", 0, 0, 108, 5)],
    "NSELECT.PSELECT.AUX.1": [add("nselect", 0, 54, 108, 60)],
    "VT.AUX.2": [add("lvt", 0, 0, 108, 216)],
    "GCUT.W.1": [cut("gcut", 54, 45.5, 108, 50)],
    "GCUT.ACTIVE.S.1": [add("gcut", 54, 42, 108, 45.5)],
    "GCUT.GATE.EX.1": [cut("gcut", 54, 45.5, 60, 62.5)],
    "GCUT.GATE.S.2": [add("gcut", 48, 45.5, 54, 62.5)],
    "GCUT.S.3": [add("gcut", 0, 110, 54, 127)],
    "SDT.W.1": [cut("sdt", 60, 23, 66, 40.5)],
    "SRAM.SDT.W.4": [cut("sdt", 42, 23, 66, 30)],
    "SRAM.SDT.ACTIVE.OV.3": [cut("active", 42, 13.5, 66, 30)],
    "SRAM.SDT.LISD.OV.4": [cut("lisd", 42, 13.5, 66, 30)],
    "SDT.GATE.AUX.1": [add("sdt", 66, 23, 75, 40.5)],
    "SDT.LISD.AUX.4": [cut("lisd", 60, 13.5, 66, 30)],
    "SDT.S.1": [add("sdt", 66, 23, 70, 40.5)],
    "SDT.GATE.S.2": [add("sdt", 66, 23, 70, 40.5)],
    "LISD.W.1": [cut("lisd", 60, 50, 66, 60)],
    "LISD.S.1": [add("lisd", 12, 13.5, 26, 60)],
    "LISD.S.2": [add("lisd", 12, 70, 20, 90)],
    "LISD.S.3": [add("lisd", 42, 94.5, 66, 97)],
    "LISD.A.1": [cut("lisd", -12, 13.5, 12, 20)],
    "LIG.W.1": [cut("lig", 58, 73, 86, 78)],
    "LIG.S.3": [add("lig", 58, 100, 86, 116)],
    "LIG.LISD.S.6": [add("lig", 86, 73, 90, 130)],
    "LIG.SDT.S.8": [add("lig", 86, 73, 90, 130)],
    "LIG.GCUT.S.11": [add("lig", 58, 64, 86, 73)],
    "LIG.LISD.A.2": [cut("lig", 58, 73, 62, 89)],
    "LIG.LISD.OV.1": [cut("lig", 58, 73, 62, 89)],
    "SRAM.LIG.GATE.A.4": [cut("lig", 80, 73, 86, 89)],
    "SRAM.LIG.GATE.OV.2": [cut("lig", 80, 73, 86, 89)],
    "V0.W.1": [cut("v0", -9, 18, 9, 22)],
    "V0.M1.EN.1": [cut("m1", -9, 151, 9, 178.5)],
    "V0.LISD.EN.2": [cut("lisd", -12, 13.5, -10, 40.5), cut("lisd", -12, 38, 12, 40.5)],
    "V0.LIG.A.1": [cut("lig", 45, -8, 50, 8)],
    "V0.AUX.1": [cut("lisd", -12, 13.5, 0, 40.5)],
    "M1.W.1": [cut("m1", 45, 100, 50, 110)],
    "M1.S.1": [add("m1", 9, 72, 30, 119)],
    "M1.S.2": [add("m1", 9, 72, 22, 90)],
    "M1.S.4": [add("m1", -9, 36, 9, 46)],
    "M1.A.1": [cut("m1", -117, 11, -99, 15)],
    "V1.S.1": [add("v1", -85, 99, -67, 117)],
    "V1.M1.EN.1": [cut("m1", -117, 9, -99, 15)],
    "V1.M2.EN.2": [cut("m2", -130, 99, -117, 117), cut("m2", -99, 99, -90, 117)],
    "V1.AUX.1": [cut("m2", -117, 99, -110, 117)],
    "V1.M2.AUX.2": [add("m2", -130, 117, -90, 121)],
    "M2.W.1": [cut("m2", 20, 45, 60, 50)],
    "M2.S.1": [add("m2", 0, 63, 108, 85)],
    "V2.M2.EN.1": [cut("m2", -34, 99, -20, 117)],
    "V2.M3.EN.2": [cut("m3", -72, 117, -36, 130), cut("m3", -72, 86, -36, 99)],
    "V2.AUX.1": [cut("m3", -72, 99, -60, 117)],
    "V2.M3.AUX.2": [add("m3", -36, 90, -30, 126)],
    "M3.W.1": [cut("m3", -72, 30, -50, 60)],
    "M3.S.1": [add("m3", -100, 40, -72, 120)],
}

# M4 over the lower left bitcell: R0BL at y 186 to 210, R1BL at 234 to 258, VDD at 42 to 66
PORT_CASES = {
    "SRAM.LVT.ACTIVE.EN.3-4": [cut("lvt", 0, 243, 216, 250)],
    "LIG.A.1": [cut("lig", 16, 145, 32, 153)],
    "LIG.LISD.S.7": [add("lig", 80, 174, 86, 177)],
    "LIG.GATE.S.9B": [add("lig", 108, 179.5, 118, 196.5)],
    "LIG.GATE.S.10": [add("lig", 125, 196, 140, 200)],
    "V0.S.1": [add("v0", 99, 240, 117, 258)],
    "V0.M1.AUX.3": [add("m1", 117, 220, 125, 260)],
    "M1.S.6": [add("m1", -9, 83, 9, 86)],
    "M2.S.2": [cut("m2", 22, 102.5, 24, 120.5)],
    "M2.A.1": [cut("m2", -20, 252, -13, 270), cut("m2", 13, 252, 20, 270)],
    "M3.S.4": [add("m3", -9, 280, 9, 288)],
    "V3.W.1": [cut("v3", -9, 186, -4, 210)],
    "V3.M3.EN.1": [cut("m3", -9, 212, 9, 216)],
    "V3.M4.EN.2": [cut("m4", 12, 186, 60, 210)],
    "V3.AUX.1": [cut("m4", 5, 186, 60, 210)],
    "V3.M4.AUX.2": [add("m4", -30, 210, 30, 218)],
    "M4.W.1": [cut("m4", 50, 186, 100, 190)],
    "M4.S.1": [add("m4", 100, 214, 160, 230)],
    "M4.S.2": [cut("m4", 50, 186, 70, 210)],
    "M4.AUX.1": [add("m4", 100, 100, 160, 124)],
    "M4.AUX.2": [add("m4", 100, 114, 160, 138), cut("m4", 90, 42, 170, 66)],
}
SETS = {"": (Bitcell111, CASES), "2r2w ": (Bitcell2R2W, PORT_CASES)}
ALL = {prefix + rule: (bitcell, changes) for prefix, (bitcell, cases) in SETS.items()
       for rule, changes in {"undamaged": [], **cases}.items()}


def damaged(ly, name, bitcell, changes):
    top = array.array(ly, bitcell, 2, 2, dummies=0)
    cell = ly.create_cell(name)
    cell.copy_tree(top)
    ly.prune_cell(top.cell_index(), -1)
    cell.flatten(-1, True)
    for layer, (x0, y0, x1, y1), adding in changes:
        shapes = cell.shapes(ly.layer(*tech.LAYERS[layer]))
        before = kdb.Region(shapes)
        dx, dy = bitcell.ROW_END, bitcell.COL_END
        box = kdb.Region(kdb.Box(*(geom.dbu(v) for v in (x0 + dx, y0 + dy, x1 + dx, y1 + dy))))
        after = before + box if adding else before - box
        after.merge()
        assert not (after ^ before).is_empty(), f"{name}: damage changes nothing"
        shapes.clear()
        shapes.insert(after)
    return cell


@pytest.fixture(scope="module")
def fired(tmp_path_factory):
    """Case name -> set of rules that fired on its copy."""
    ly = geom.new_layout()
    names, pitch, per_line = list(ALL), 2016, 8  # a multiple of 48, or M4 would leave its tracks
    cells = [damaged(ly, n, *case) for n, case in ALL.items()]
    top = ly.create_cell("deck_test")
    for i, cell in enumerate(cells):
        at = kdb.Vector(geom.dbu(pitch * (i % per_line)), geom.dbu(pitch * (i // per_line)))
        top.insert(kdb.CellInstArray(cell.cell_index(), kdb.Trans(at)))
    out = {n: set() for n in names}
    for m in drc.run(geom.write_gds(ly, top, tmp_path_factory.mktemp("deck") / "deck.gds")):
        site = int(m.bbox[1] // pitch) * per_line + int(m.bbox[0] // pitch)
        out[names[site]].add(m.rule)
    return out


@needs_klayout
@pytest.mark.parametrize("prefix", SETS)
def test_undamaged_copy_is_clean(fired, prefix):
    assert fired[prefix + "undamaged"] == set()


@needs_klayout
@pytest.mark.parametrize("name", [n for n in ALL if not n.endswith("undamaged")])
def test_deck_notices(fired, name):
    assert name.split()[-1] in fired[name]
