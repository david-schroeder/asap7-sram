"""Bitcell arrays. Rows step along x and columns along y (see tech.py for why)."""
import klayout.db as kdb

from . import tech
from .cells import Bitcell
from .geom import dbu

# ACTIVE.LUP.1 allows 30 um from a transistor to a tap, and rows only have taps at their two ends.
_MAX_TAP_DISTANCE = 30000


def _place(top: kdb.Cell, cell: kdb.Cell, x: float, y: float, flip_x: bool, flip_y: bool) -> None:
    """Put the cell's origin at (x, y) nm, mirrored as asked."""
    # klayout mirrors about the x axis first, then rotates
    trans = kdb.Trans(2 if flip_x else 0, flip_x != flip_y, kdb.Vector(dbu(x), dbu(y)))
    top.insert(kdb.CellInstArray(cell.cell_index(), trans))


def _core(layout, top, bitcell, rows, cols, x0=0.0, y0=0.0) -> None:
    cell = layout.cell(bitcell.NAME) or bitcell.build(layout)
    for r in range(rows):
        for c in range(cols):
            _place(top, cell, x0 + bitcell.WIDTH * (r + r % 2), y0 + bitcell.HEIGHT * (c + c % 2),
                   bool(r % 2), bool(c % 2))


def _label(layout, top, metal, x, y, text) -> None:
    li = layout.layer(tech.LAYERS[metal][0], tech.LABEL_DATATYPE)
    top.shapes(li).insert(kdb.Text(text, kdb.Trans(kdb.Vector(dbu(x), dbu(y)))))


def _rail_y(bitcell, col, y) -> float:
    return bitcell.HEIGHT * col + (bitcell.HEIGHT - y if col % 2 else y)


def tile(layout: kdb.Layout, bitcell: type[Bitcell], rows: int, cols: int) -> kdb.Cell:
    """Bare rows x cols core, for checking a bitcell on its own. Its outline is not DRC clean by
    design; judge it by its interior (see verify.drc.interior). `array` builds the real thing."""
    top = layout.create_cell(f"{bitcell.NAME}_tile_{rows}x{cols}")
    _core(layout, top, bitcell, rows, cols)
    for r in range(rows):
        _label(layout, top, "m1", bitcell.WIDTH * (r + 0.5), bitcell.HEIGHT / 2, f"WL{r}")
    for c in range(cols):
        for net, ys in bitcell.RAILS.items():
            for y in ys:
                name = net if net in ("VDD", "VSS") else f"{net}{c}"
                _label(layout, top, "m2", bitcell.WIDTH / 2, _rail_y(bitcell, c, y), name)
    return top


def array(layout: kdb.Layout, bitcell: type[Bitcell], rows: int, cols: int, dummies: int = 1) -> kdb.Cell:
    """Finished array of rows x cols cells, with `dummies` unused rows and columns on every side and
    end cells around them. The lower left corner of its outline is at (0, 0). BL and BLB reach the
    left and right edges on M2, wordlines the bottom and top edges on M1."""
    all_rows, all_cols = rows + 2 * dummies, cols + 2 * dummies
    if rows < 2 or cols < 2 or rows % 2 or cols % 2:
        raise ValueError("rows and cols must be even: the ends are mirror images")
    if all_rows * bitcell.WIDTH / 2 + bitcell.ROW_END > _MAX_TAP_DISTANCE:
        raise ValueError(f"{rows} rows put the middle of the array too far from the well taps")

    top = layout.create_cell(f"{bitcell.NAME}_array_{rows}x{cols}")
    x0, y0 = bitcell.ROW_END, bitcell.COL_END
    x1, y1 = x0 + bitcell.WIDTH * all_rows, y0 + bitcell.HEIGHT * all_cols
    _core(layout, top, bitcell, all_rows, all_cols, x0, y0)

    row_end = {tie: bitcell.row_end(layout, tie) for tie in ((False, True) if dummies else (False,))}
    col_end = {tie: bitcell.col_end(layout, tie) for tie in ((False, True) if dummies else (False,))}
    corner = bitcell.corner(layout)

    def is_dummy(i, count):
        return not dummies <= i < count - dummies

    for c in range(all_cols):
        y = y0 + bitcell.HEIGHT * (c + c % 2)
        for x, flip in ((x0, False), (x1, True)):
            _place(top, row_end[is_dummy(c, all_cols)], x, y, flip, bool(c % 2))
    for r in range(all_rows):
        x = x0 + bitcell.WIDTH * (r + r % 2)
        for y, flip in ((y0, False), (y1, True)):
            _place(top, col_end[is_dummy(r, all_rows)], x, y, bool(r % 2), flip)
    for x, flip_x in ((x0, False), (x1, True)):
        for y, flip_y in ((y0, False), (y1, True)):
            _place(top, corner, x, y, flip_x, flip_y)

    for r in range(rows):
        _label(layout, top, "m1", x0 + bitcell.WIDTH * (r + dummies + 0.5), 20, f"WL{r}")
    for c in range(cols):
        for net in ("BL", "BLB"):  # named as if column 0 were not mirrored, like the blocks next to it
            y = y0 + bitcell.HEIGHT * dummies + _rail_y(bitcell, c, bitcell.RAILS[net][0])
            _label(layout, top, "m2", 10, y, f"{net}{c}")
    for net, x in bitcell.STRAPS.items():
        for xs in (x0 + x, x1 - x):
            _label(layout, top, "m3", xs, y0, net)
    return top
