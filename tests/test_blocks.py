"""Every block around the array must keep the contract in cells/periphery.py."""
import importlib.util

import klayout.db as kdb
import pytest
from conftest import needs_klayout

from asap7_sram import geom, tech
from asap7_sram.cells import BLOCKS, load_block, periphery
from asap7_sram.verify import drc, lvs

DRAWN = [n for n, (mod, _) in BLOCKS.items() if importlib.util.find_spec(f"asap7_sram.cells.{mod}")]
pytestmark = pytest.mark.parametrize("units", [8, 16])


@pytest.fixture(params=DRAWN)
def block(request):
    return load_block(request.param)


@needs_klayout
def test_drc_clean(block, units, tmp_path):
    ly = geom.new_layout()
    markers = drc.run(geom.write_gds(ly, block.build(ly, units), tmp_path / "block.gds"))
    assert not markers, drc.summary(markers)


def test_lvs_matches(block, units):
    ly = geom.new_layout()
    top = block.build(ly, units)
    ref = lvs.reference(top.name, *periphery.reference_devices(block, units), bulk=True)
    res = lvs.compare(lvs.extract(ly, top, bulk=True), ref)
    assert res.match, res.log[:20]


def test_edge_pins_are_where_the_neighbour_expects_them(block, units):
    """Labels a copy at the agreed positions only, so the block's own labels cannot hide a mix-up."""
    ly = geom.new_layout()
    top = block.build(ly, units)
    devices, pins = periphery.reference_devices(block, units)
    ours = periphery.edge_pins(block, units)
    agreed = {net for *_, net in ours}
    for m in ("m1", "m2", "m3", "m4"):
        shapes = top.shapes(ly.layer(tech.LAYERS[m][0], tech.LABEL_DATATYPE))
        for s in [s for s in shapes.each(kdb.Shapes.STexts)]:
            if s.text_string in agreed:
                shapes.erase(s)
    for metal, x, y, net in ours:
        top.shapes(ly.layer(tech.LAYERS[metal][0], tech.LABEL_DATATYPE)).insert(
            kdb.Text(net, kdb.Trans(kdb.Vector(geom.dbu(x), geom.dbu(y)))))
    res = lvs.compare(lvs.extract(ly, top, bulk=True), lvs.reference(top.name, devices, pins, bulk=True))
    assert res.match, res.log[:20]


def test_outline(block, units):
    ly = geom.new_layout()
    top = block.build(ly, units)
    box = top.dbbox(ly.layer(*tech.LAYERS["boundary"])) * 1000
    along = (box.left, box.right) if block.SIDE == "row" else (box.bottom, box.top)
    away = (box.bottom, box.top) if block.SIDE == "row" else (box.left, box.right)
    pitch = 108 if block.SIDE == "row" else 216
    assert away == pytest.approx((0, block.DEPTH))
    assert -periphery.END <= along[0] + 1e-6 and along[1] - 1e-6 <= units * pitch + periphery.END
    assert not top.shapes(ly.layer(*tech.LAYERS["sramdrc"])).size()
