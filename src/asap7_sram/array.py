"""Bitcell arrays. Rows step along x and columns along y (see tech.py for why)."""
import klayout.db as kdb

from . import tech
from .cells import Bitcell
from .geom import dbu


def tile(layout: kdb.Layout, bitcell: type[Bitcell], rows: int, cols: int) -> kdb.Cell:
    """Bare rows x cols core. It has no edge, dummy or well-tap cells yet, so its outline
    is not DRC clean; judge it by its interior (see verify.drc.interior)."""
    cell = layout.cell(bitcell.NAME) or bitcell.build(layout)
    top = layout.create_cell(f"{bitcell.NAME}_tile_{rows}x{cols}")
    for r in range(rows):
        for c in range(cols):
            fx, fy = r % 2, c % 2
            origin = kdb.Vector(dbu(bitcell.WIDTH * (r + fx)), dbu(bitcell.HEIGHT * (c + fy)))
            # klayout mirrors about the x axis first, then rotates
            trans = kdb.Trans(2 if fx else 0, fx != fy, origin)
            top.insert(kdb.CellInstArray(cell.cell_index(), trans))
    _label(layout, top, bitcell, rows, cols)
    return top


def _label(layout, top, bitcell, rows, cols) -> None:
    def put(metal, x, y, text):
        li = layout.layer(tech.LAYERS[metal][0], tech.LABEL_DATATYPE)
        top.shapes(li).insert(kdb.Text(text, kdb.Trans(kdb.Vector(dbu(x), dbu(y)))))

    for r in range(rows):
        put("m1", bitcell.WIDTH * (r + 0.5), bitcell.HEIGHT / 2, f"WL{r}")
    for c in range(cols):
        for net, ys in bitcell.RAILS.items():
            for y in ys:
                y = bitcell.HEIGHT - y if c % 2 else y
                name = net if net in ("VDD", "VSS") else f"{net}{c}"
                put("m2", bitcell.WIDTH / 2, bitcell.HEIGHT * c + y, name)
