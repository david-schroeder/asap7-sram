"""Wordline driver checks beyond the contract in test_blocks.py: the decoder, damage, and the fit under a
real array."""
import klayout.db as kdb
import pytest
from conftest import needs_klayout, without

from asap7_sram import array, geom, tech
from asap7_sram.cells import BITCELLS, periphery
from asap7_sram.cells.bitcell import reference_devices
from asap7_sram.cells.wl_driver import LongWlDriver, WlDriver
from asap7_sram.macro_layout.floorplan import M4_STRAPS
from asap7_sram.verify import drc, lvs
from asap7_sram.views import M4_WIDE_SPACE


def decoder(a, b, order=lambda row: row, driver=WlDriver):
    """The block as wired by predecode=(a, b), for its reference netlist. Row i gets the address of row
    order(i)."""
    class Decoder(driver):
        @classmethod
        def nets(cls, i):
            return {**driver.nets(order(i), (a, b)), "WL": f"WL{i}"}
    return Decoder


def matches(ly, top, block, units, bulk=True):
    ref = lvs.reference(top.name, *periphery.reference_devices(block, units), bulk=bulk)
    return lvs.compare(lvs.extract(ly, top, bulk=bulk), ref).match


def rules(ly, top, path):
    return {m.rule for m in drc.run(geom.write_gds(ly, top, path / "x.gds"))}


@pytest.mark.parametrize("a,b", [(8, 2), (8, 8)])
@needs_klayout
def test_decoder_is_clean_and_matches(a, b, tmp_path):
    ly = geom.new_layout()
    top = WlDriver.build(ly, a * b, (a, b))
    assert rules(ly, top, tmp_path) == set()
    assert matches(ly, top, decoder(a, b), a * b)
    assert not matches(ly, top, decoder(a, b, lambda row: {0: 1, 1: 0}.get(row, row)), a * b)


@pytest.mark.parametrize("driver,units,predecode", [
    (WlDriver, 6, None), (WlDriver, 0, None), (WlDriver, 8, (8, 2)), (WlDriver, 128, (16, 8)),
    (WlDriver, 128, (8, 16)), (LongWlDriver, 128, (16, 8)), (LongWlDriver, 256, (8, 32))])
def test_impossible_sizes_are_rejected(driver, units, predecode):
    with pytest.raises(ValueError):
        driver.build(geom.new_layout(), units, predecode)


# --- the driver for 128 rows, with XA on M4. 64 rows of it have the same tracks and are faster to check

def placed(built, y):
    """The block's top edge at height y, as M4 has to be on its grid."""
    ly, cell = built
    top = ly.create_cell(f"at_{y}".replace("-", "m"))
    top.insert(kdb.CellInstArray(cell.cell_index(), kdb.Trans(0, geom.dbu(y - LongWlDriver.DEPTH))))
    return ly, top


@pytest.fixture(scope="module")
def long():
    ly = geom.new_layout()
    return ly, LongWlDriver.build(ly, 64, (8, 8))


@needs_klayout
@pytest.mark.parametrize("b", [8, 16])
def test_long_decoder_is_clean_and_matches(b, tmp_path):
    ly = geom.new_layout()
    top = LongWlDriver.build(ly, 8 * b, (8, b))
    assert rules(*placed((ly, top), -270), tmp_path) == set()
    assert matches(ly, top, decoder(8, b, driver=LongWlDriver), 8 * b)
    assert not matches(ly, top, decoder(8, b, lambda row: {0: 1, 1: 0}.get(row, row), LongWlDriver), 8 * b)


@needs_klayout
def test_long_decoder_off_the_m4_grid_fails_drc(long, tmp_path):
    assert rules(*placed(long, -270 - 12), tmp_path) >= {"M4.AUX.1"}


@pytest.mark.parametrize("layer,rect", [
    ("v1", (18, 414, 36, 432)), ("v2", (18, 414, 36, 432)), ("m3", (18, 350, 36, 390)), ("v3", (18, 315, 36, 339)),
    ("m4", (3000, 363, 3050, 387)),
], ids=["stub to M2", "M2 to M3", "way up", "M3 to M4", "line"])
def test_open_way_to_m4_fails_lvs(long, layer, rect):
    block = decoder(8, 8, driver=LongWlDriver)
    assert matches(*without(*long, layer), block, 64)
    assert not matches(*without(*long, layer, rect), block, 64)


def test_m4_lines_keep_clear_of_the_supply():
    """macro_layout draws its supply lines, 120 wide and 864 apart, across the whole data path."""
    origin = -270 - LongWlDriver.DEPTH + LongWlDriver.LOWER
    for y in LongWlDriver.XA_TRACKS:
        for low in M4_STRAPS.values():
            above = (origin + y - low) % 864  # from the lower edge of the supply line below to this line's centre
            assert 120 + M4_WIDE_SPACE <= above - 12 and above + 12 <= 864 - M4_WIDE_SPACE


@pytest.fixture
def small():
    ly = geom.new_layout()
    return ly, WlDriver.build(ly, 4)


RIGHT = 4 * 108


def taps(*spans):
    """The tap columns on both ends, over the given y ranges."""
    return [(x, y0, x + 28, y1) for x in (-230, RIGHT + 202) for y0, y1 in spans]


@pytest.mark.parametrize("layer,rects", [
    ("v0", [(-9, 639, 9, 657)]),
    ("v0", [(45, 855, 63, 873)]),
    ("lig", [(16, 540, 38, 568)]),
    ("lig", [(60, 941, 65, 963)]),
    ("m1", [(45, 1150, 63, 1200)]),
    ("gcut", [(0, 910, 54, 927)]),
    ("v1", [(99, 600, 117, 660)]),
    ("active", taps((800, 1160))),
    ("active", taps((570, 780), (1190, 1370))),
], ids=["pull-down output open", "pull-up output open", "XA contact missing", "half the inverter gates open",
        "wordline open between pull-up and pull-down", "XA gate shorted to the inverter gate",
        "NAND2 ground missing", "no well taps", "no substrate taps"])
def test_broken_driver_fails_lvs(small, layer, rects):
    assert matches(*without(*small, layer), WlDriver, 4)
    assert not matches(*without(*small, layer, *rects), WlDriver, 4)


@pytest.mark.parametrize("rects", [
    [(-260, 600, -200, 760), (RIGHT + 200, 600, RIGHT + 260, 760)],
    [(-260, 1230, -200, 1330), (RIGHT + 200, 1230, RIGHT + 260, 1330)],
], ids=["NAND2 ground", "inverter ground"])
def test_supply_rails_are_joined_by_metal(small, rects):
    """With taps in the netlist, rails without a strap still look joined through the substrate."""
    assert matches(*without(*small, "v2"), WlDriver, 4, bulk=False)
    assert not matches(*without(*small, "v2", *rects), WlDriver, 4, bulk=False)


DRC_DAMAGE = {
    "ACTIVE.LUP.1": ("active", taps((0, 1404))),
    "ACTIVE.WELL.EN.1": ("well", [(-270, 796.5, RIGHT + 270, 806)]),
    "GCUT.W.1": ("gcut", [(-270, 910, RIGHT + 270, 913)]),
    "V0.M1.EN.1": ("m1", [(-14, 639, -9, 657), (-9, 639, 9, 643)]),
    "V1.M1.EN.1": ("m1", [(99, 611, 117, 616)]),
}


@needs_klayout
def test_broken_driver_fails_drc(small, tmp_path):
    """One DRC run over an undamaged copy and one copy per rule, too far apart to share taps."""
    pitch = 100_000
    ly = geom.new_layout()
    top = ly.create_cell("damaged_drivers")
    for i, (layer, rects) in enumerate([("m1", []), *DRC_DAMAGE.values()]):
        damaged = without(*small, layer, *rects)  # keeps the layout alive while it is copied
        cell = ly.create_cell(f"copy_{i}")
        cell.copy_tree(damaged[1])
        top.insert(kdb.CellInstArray(cell.cell_index(), kdb.Trans(geom.dbu(pitch * i), 0)))
    fired = [set() for _ in range(len(DRC_DAMAGE) + 1)]
    for m in drc.run(geom.write_gds(ly, top, tmp_path / "damaged.gds")):
        fired[round(m.bbox[0] / pitch)].add(m.rule)
    assert fired[0] == set()
    for rule, got in zip(DRC_DAMAGE, fired[1:]):
        assert rule in got, f"{rule} not among {got}"


def under_array(bulk=True, rows=16, cols=4):
    """Driver block below an array, with the wordlines named where they leave the array at the top. The
    wordlines carry no label where the two meet."""
    cell = BITCELLS["111"]
    ly = geom.new_layout()
    bits, driver = array.array(ly, cell, rows, cols), WlDriver.build(ly, rows)
    top = ly.create_cell("driven_array")
    x0 = cell.ROW_END + cell.WIDTH  # the array's first real row, after its end cells and a dummy row
    y1 = bits.dbbox(ly.layer(*tech.LAYERS["boundary"])).top * 1000
    top.insert(kdb.CellInstArray(bits.cell_index(), kdb.Trans()))
    top.insert(kdb.CellInstArray(driver.cell_index(), kdb.Trans(geom.dbu(x0), geom.dbu(-WlDriver.DEPTH))))
    for source, dx, dy in ((bits, 0, 0), (driver, x0, -WlDriver.DEPTH)):
        for metal in ("m1", "m2", "m3"):
            li = ly.layer(tech.LAYERS[metal][0], tech.LABEL_DATATYPE)
            for s in source.shapes(li).each(kdb.Shapes.STexts):
                if not s.text_string.startswith("WL"):
                    top.shapes(li).insert(s.text.moved(geom.dbu(dx), geom.dbu(dy)))
    m1 = ly.layer(tech.LAYERS["m1"][0], tech.LABEL_DATATYPE)
    for r in range(rows):
        at = kdb.Vector(geom.dbu(x0 + 108 * r + 54), geom.dbu(y1 - 10))
        top.shapes(m1).insert(kdb.Text(f"WL{r}", kdb.Trans(at)))

    driver_devices, driver_pins = periphery.reference_devices(WlDriver, rows)
    devices, pins = reference_devices(cell, rows, cols, 1, 1)
    ref = lvs.reference(top.name, devices + driver_devices, dict.fromkeys(pins + driver_pins), bulk=bulk)
    return ly, top, ref, x0


@needs_klayout
def test_driver_under_an_array_is_clean(tmp_path):
    ly, top, *_ = under_array()
    assert rules(ly, top, tmp_path) == set()


def test_each_driver_reaches_its_row():
    ly, top, ref, x0 = under_array()

    def ok(*rects):
        return lvs.compare(lvs.extract(*without(ly, top, "m1", *rects), bulk=True), ref).match

    assert ok()
    assert not ok((x0 + 40, -30, x0 + 68, 30))  # WL0 cut where the blocks meet


@pytest.mark.parametrize("net,x", [("VDD", 108), ("VSS", 36)])
def test_supplies_of_block_and_array_meet(net, x):
    """Metal only, without the path through wells and substrate."""
    ly, top, ref, _ = under_array(bulk=False)
    width = top.dbbox().right * 1000

    def ok(*rects):
        return lvs.compare(lvs.extract(*without(ly, top, "m3", *rects)), ref).match

    assert ok()
    # both straps of the net cut where the blocks meet
    assert not ok((x - 20, -30, x + 20, 30), (width - x - 20, -30, width - x + 20, 30))
