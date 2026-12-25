"""The write driver beyond the common contract: damage that the checks must notice, and how it abuts."""
import klayout.db as kdb
import pytest
from conftest import needs_klayout, without

from asap7_sram import geom, tech
from asap7_sram.cells import periphery
from asap7_sram.cells.sense_amp import SenseAmp
from asap7_sram.cells.write_driver import WriteDriver
from asap7_sram.verify import drc, lvs


def matches(ly, top, units=4):
    ref = lvs.reference(top.name, *periphery.reference_devices(WriteDriver, units), bulk=True)
    return lvs.compare(lvs.extract(ly, top, bulk=True), ref).match


@pytest.fixture
def one_bit():
    ly = geom.new_layout()
    return ly, WriteDriver.build(ly, 4)


def relabel(ly, cell, names):
    for metal in ("m2", "m3", "m4"):
        shapes = cell.shapes(ly.layer(tech.LAYERS[metal][0], tech.LABEL_DATATYPE))
        texts = [s.text.dup() for s in shapes.each(kdb.Shapes.STexts)]
        shapes.clear()
        for text in texts:
            text.string = names.get(text.string, text.string)
            shapes.insert(text)


def test_swapped_outputs_fail_lvs(one_bit):
    assert matches(*one_bit)
    relabel(*one_bit, {"WDL0": "WDLB0", "WDLB0": "WDL0"})
    assert not matches(*one_bit)


@pytest.mark.parametrize("layer,rects", [
    ("v3", [(180, 384, 234, 408)]),
    ("v2", [(144, 171, 162, 189)]),
    ("m2", [(170, 243, 200, 261)]),
    ("gcut", [(108, 423, 270, 441)]),
    ("active", [(364, -41, 392, 41), (364, 823, 392, 905)]),
    ("active", [(364, 283, 392, 365), (364, 499, 392, 581)]),
], ids=["WDL off M4", "first inverter off D", "DN open", "gates of both halves joined",
        "no substrate taps", "no well taps"])
def test_damage_fails_lvs(one_bit, layer, rects):
    assert matches(*without(*one_bit, layer))
    assert not matches(*without(*one_bit, layer, *rects))


@needs_klayout
def test_missing_taps_fail_latchup_rule(one_bit, tmp_path):
    for rects, expected in (((), set()), (((364, -41, 392, 905),), {"ACTIVE.LUP.1"})):
        # their contacts go too, because SDT may not lie outside ACTIVE
        bare = without(*without(*one_bit, "active", *rects), "sdt", *rects)
        gds = geom.write_gds(*bare, tmp_path / "taps.gds")
        assert {m.rule for m in drc.run(gds)} == expected


def abutted(units):
    """Sense amplifiers with the write drivers to their right, as in the macro: M4 runs back over the
    sense amplifiers, and their outputs run on over the write drivers."""
    ly = geom.new_layout()
    c = geom.Canvas(ly, "sense_and_write")
    edge = SenseAmp.DEPTH
    for block, x in ((SenseAmp, 0), (WriteDriver, edge)):
        cell = block.build(ly, units)
        c.cell.insert(kdb.CellInstArray(cell.cell_index(), kdb.Trans(kdb.Vector(geom.dbu(x), 0))))
        for metal in ("m1", "m2", "m3", "m4"):
            li = ly.layer(tech.LAYERS[metal][0], tech.LABEL_DATATYPE)
            for s in cell.shapes(li).each(kdb.Shapes.STexts):
                c.cell.shapes(li).insert(s.text.moved(geom.dbu(x), 0))
    for y0 in range(0, units * 216, periphery.BIT):
        for y in periphery.WRITE_TRACKS.values():
            c.rect("m4", 0, y0 + y - 12, edge + 200, y0 + y + 12)
        for y in SenseAmp.OUTPUTS.values():
            c.rect("m2", edge - 30, y0 + y - 9, edge + WriteDriver.DEPTH, y0 + y + 9)
    return ly, c.cell


@needs_klayout
def test_abuts_the_sense_amplifier(tmp_path):
    ly, top = abutted(8)
    markers = drc.run(geom.write_gds(ly, top, tmp_path / "abutted.gds"))
    assert not markers, drc.summary(markers)


def test_abutted_blocks_stay_separate_circuits():
    ly, top = abutted(8)
    (d0, p0), (d1, p1) = (periphery.reference_devices(b, 8) for b in (SenseAmp, WriteDriver))
    ref = lvs.reference(top.name, d0 + d1, dict.fromkeys(p0 + p1), bulk=True)
    res = lvs.compare(lvs.extract(ly, top, bulk=True), ref)
    assert res.match, res.log[:20]


def test_partial_bits_are_rejected():
    with pytest.raises(ValueError):
        WriteDriver.build(geom.new_layout(), 6)
