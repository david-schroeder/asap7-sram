import klayout.db as kdb
import pytest

from asap7_sram import config, geom, tech
from asap7_sram.sim import models
from asap7_sram.verify import lvs

needs_klayout = pytest.mark.skipif(config.find_tool("klayout") is None, reason="klayout binary not found")
needs_pdk = pytest.mark.skipif(not config.STDCELL.exists(), reason="ASAP7 files not found, set ASAP7_ROOT")
needs_sim = pytest.mark.skipif(not models.available(), reason="run `asram fetch-models` first")


def without(ly, top, layer, *rects):
    """Flat copy of `top` with `layer` removed inside the given rectangles (nm, coordinates of `top`)."""
    copy, cell = lvs.flat_copy(ly, top)
    shapes = cell.shapes(copy.layer(*tech.LAYERS[layer]))
    before = kdb.Region(shapes)
    after = before - kdb.Region([kdb.Box(*map(geom.dbu, r)) for r in rects])
    assert not rects or not (before ^ after).is_empty(), "nothing removed"
    shapes.clear()
    shapes.insert(after)
    return copy, cell
