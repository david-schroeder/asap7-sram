"""The sense amplifier beyond the common contract: symmetry, and damage that the checks must notice."""
import klayout.db as kdb
import pytest
from conftest import needs_klayout, without

from asap7_sram import geom, tech
from asap7_sram.cells import periphery
from asap7_sram.cells.sense_amp import SenseAmp
from asap7_sram.verify import drc, lvs

BIT = periphery.BIT


def matches(ly, top, units=4):
    ref = lvs.reference(top.name, *periphery.reference_devices(SenseAmp, units), bulk=True)
    return lvs.compare(lvs.extract(ly, top, bulk=True), ref).match


@pytest.fixture
def one_bit():
    ly = geom.new_layout()
    return ly, SenseAmp.build(ly, 4)


def asymmetry(ly, top, layer, height=BIT):
    """Shapes of a layer that have no mirror image about the middle of `height`."""
    shapes = kdb.Region(top.begin_shapes_rec(ly.layer(*tech.LAYERS[layer]))).merged()
    return shapes - shapes.transformed(kdb.Trans(0, True, 0, geom.dbu(height)))


@pytest.mark.parametrize("layer", tech.LAYERS)
def test_halves_are_mirror_images(one_bit, layer):
    ly, top = one_bit
    expected = kdb.Region()
    if layer == "v2":  # each half drives the other, so the lines between them connect the other way round
        for net, y in SenseAmp._CROSSING:
            x = SenseAmp._LINES[net]
            expected.insert(kdb.Box(*map(geom.dbu, (x - 9, y - 9, x + 9, y + 9))))
    assert (asymmetry(ly, top, layer) ^ expected).is_empty()


@pytest.mark.parametrize("layer", [n for n in tech.LAYERS if n != "v2"])
def test_halves_see_the_same_neighbouring_bits(layer):
    ly = geom.new_layout()
    assert asymmetry(ly, SenseAmp.build(ly, 12), layer, 3 * BIT).is_empty()


def test_symmetry_check_notices_a_difference(one_bit):
    ly, top = without(*one_bit, "m1", (153, 76, 171, 80))
    assert not asymmetry(ly, top, "m1").is_empty()


@pytest.mark.parametrize("layer,rects", [
    ("v2", [(99, 279, 117, 297)]),
    ("v1", [(153, 351, 171, 369), (153, 495, 171, 513)]),
    ("v2", [(135, 153, 153, 171)]),
    ("gcut", [(108, 369, 162, 387), (108, 477, 162, 495)]),
    ("lig", [(54, -8, 92, 8), (54, 856, 92, 872)]),
    ("active", [(310, -41, 340, 41), (310, 823, 340, 905)]),
    ("active", [(310, 283, 340, 365), (310, 499, 340, 581)]),
], ids=["RDL half not on its line", "equaliser off RDL", "tail halves apart", "halves' gates joined",
        "SAE gate open", "no substrate taps", "no well taps"])
def test_damage_fails_lvs(one_bit, layer, rects):
    assert matches(*without(*one_bit, layer))
    assert not matches(*without(*one_bit, layer, *rects))


@pytest.mark.parametrize("net", SenseAmp.WIDE)
def test_control_lines_join_the_halves(one_bit, net):
    """The gates run through the whole block too, so they are cut in the middle first."""
    x = SenseAmp.M3[net][0]
    cut = without(*one_bit, "gate", (70, 478, 92, 490), (178, 478, 200, 490))
    assert matches(*without(*cut, "v2"))
    assert not matches(*without(*cut, "v2", (x - 18, BIT - 45, x + 18, BIT + 45)))


@needs_klayout
def test_missing_taps_fail_latchup_rule(one_bit, tmp_path):
    for rects, expected in (((), set()), (((310, -41, 340, 905),), {"ACTIVE.LUP.1"})):
        # their contacts go too, because SDT may not lie outside ACTIVE
        bare = without(*without(*one_bit, "active", *rects), "sdt", *rects)
        gds = geom.write_gds(*bare, tmp_path / "taps.gds")
        assert {m.rule for m in drc.run(gds)} == expected


def test_outputs_reach_the_right_edge(one_bit):
    ly, top = one_bit
    labels = top.shapes(ly.layer(tech.LAYERS["m2"][0], tech.LABEL_DATATYPE))
    labels.clear()
    for net, y in SenseAmp.OUTPUTS.items():
        at = kdb.Vector(geom.dbu(SenseAmp.DEPTH - 17), geom.dbu(y))
        labels.insert(kdb.Text(f"{net}0", kdb.Trans(at)))
    assert matches(ly, top)


def test_partial_bits_are_rejected():
    with pytest.raises(ValueError):
        SenseAmp.build(geom.new_layout(), 6)
