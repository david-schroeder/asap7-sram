"""Bitcell arrays. Rows step along x and columns along y (see tech.py for why)."""
import math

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


def _line_x(bitcell, row, x) -> float:
    return bitcell.WIDTH * row + (bitcell.WIDTH - x if row % 2 else x)


def m4_tracks(bitcell: type[Bitcell], col: int, y0: float = 0) -> dict[str, float]:
    """What the M4 tracks over a column are for, as net: y of the wire's centre. The array's first column starts at y0,
    and y counts from the bottom of the top cell, because M4 keeps to one grid for the whole chip.

    One track for each bitline in LANDINGS, one for VDD if the cell has it on M3, and one per read port for a line that
    crosses the array and collects the outputs of several short bitlines (R0GL for port R0). The array draws all but
    those last ones and leaves their tracks empty."""
    low = y0 + bitcell.HEIGHT * col
    first = math.ceil((low - 12) / 48)
    tracks = [y for y in (48 * k + 12 for k in range(first, first + 20)) if y < low + bitcell.HEIGHT]
    use = {}

    def take(net, a, b):
        fitting = [y for y in tracks if a <= y <= b and y not in use.values()]
        if not fitting:
            raise ValueError(f"no M4 track for {net} over column {col}")
        use[net] = fitting[0]

    for net, (_, a, b) in bitcell.LANDINGS.items():
        ends = sorted((_rail_y(bitcell, col, a), _rail_y(bitcell, col, b)))
        take(net, y0 + ends[0], y0 + ends[1])
    if bitcell.VDD_M3 is not None:
        take("VDD", low + 17, low + bitcell.HEIGHT - 17)  # the via needs 5 nm of M3 beyond the wire
    for port in bitcell.TYPE.read_ports:
        if port.kind == "r":
            take(f"{port.name}GL", low, low + bitcell.HEIGHT)
    return use


def _draw_m4(layout, top, bitcell, rows, cols, x0, y0, x_from, x_to) -> list[dict[str, float]]:
    """The bitlines and VDD on M4 from x_from to x_to, joined to every cell. Returns the tracks of each column."""
    m4, v3 = (layout.layer(*tech.LAYERS[name]) for name in ("m4", "v3"))
    used = []
    for c in range(cols):
        tracks = m4_tracks(bitcell, c, y0)
        used.append(tracks)
        for net, y in tracks.items():
            if net in bitcell.LANDINGS:
                x = bitcell.LANDINGS[net][0]
            elif net == "VDD":
                x = bitcell.VDD_M3
            else:
                continue
            top.shapes(m4).insert(_box(x_from, y - 12, x_to, y + 12))
            for at in sorted({x0 + _line_x(bitcell, r, x) for r in range(rows)}):
                top.shapes(v3).insert(_box(at - 9, y - 12, at + 9, y + 12))
    return used


def _box(x0, y0, x1, y1) -> kdb.Box:
    return kdb.Box(dbu(x0), dbu(y0), dbu(x1), dbu(y1))


def tile(layout: kdb.Layout, bitcell: type[Bitcell], rows: int, cols: int) -> kdb.Cell:
    """Bare rows x cols core, for checking a bitcell on its own. Its outline is not DRC clean by
    design; judge it by its interior (see verify.drc.interior). `array` builds the real thing."""
    top = layout.create_cell(f"{bitcell.NAME}_tile_{rows}x{cols}")
    _core(layout, top, bitcell, rows, cols)
    for c, tracks in enumerate(_draw_m4(layout, top, bitcell, rows, cols, 0, 0, -20, bitcell.WIDTH * rows + 20)):
        for net in bitcell.LANDINGS:
            _label(layout, top, "m4", bitcell.WIDTH / 2, tracks[net], f"{net}{c}")
        if "VDD" in tracks:
            _label(layout, top, "m4", bitcell.WIDTH / 2, tracks["VDD"], "VDD")
    for r in range(rows):
        for wl, (metal, x) in bitcell.WORDLINES.items():
            _label(layout, top, metal, _line_x(bitcell, r, x), bitcell.HEIGHT / 2, f"{wl}{r}")
    for c in range(cols):
        for net, ys in bitcell.RAILS.items():
            for y in ys:
                name = net if net in ("VDD", "VSS") else f"{net}{c}"
                _label(layout, top, "m2", bitcell.WIDTH / 2, _rail_y(bitcell, c, y), name)
    return top


def array(layout: kdb.Layout, bitcell: type[Bitcell], rows: int, cols: int, dummies: int = 1) -> kdb.Cell:
    """Finished array of rows x cols cells, with `dummies` unused rows and columns on every side and
    end cells around them. The lower left corner of its outline is at (0, 0). Bitlines reach the
    left and right edges, wordlines the bottom and top edges."""
    all_rows, all_cols = rows + 2 * dummies, cols + 2 * dummies
    if rows < 2 or cols < 2 or rows % 2 or cols % 2:
        raise ValueError("rows and cols must be even: the ends are mirror images")
    if all_rows * bitcell.WIDTH / 2 + bitcell.ROW_END > _MAX_TAP_DISTANCE:
        raise ValueError(f"{rows} rows put the middle of the array too far from the well taps")

    top = layout.create_cell(f"{bitcell.NAME}_array_{rows}x{cols}")
    x0, y0 = bitcell.ROW_END, bitcell.COL_END
    x1, y1 = x0 + bitcell.WIDTH * all_rows, y0 + bitcell.HEIGHT * all_cols
    _core(layout, top, bitcell, all_rows, all_cols, x0, y0)

    tracks = _draw_m4(layout, top, bitcell, all_rows, all_cols, x0, y0, 0, x1 + x0)
    for c, used in enumerate(tracks):  # to the straps at both ends: VDD, and VSS for unused read bitlines
        dummy = not dummies <= c < all_cols - dummies
        for net in [n for n in used if n == "VDD" or (dummy and n in bitcell.LANDINGS)]:
            strap = bitcell.STRAPS["VDD" if net == "VDD" else "VSS"]
            for x in (x0 + strap, x1 - strap):
                via = _box(x - 18, used[net] - 12, x + 18, used[net] + 12)
                top.shapes(layout.layer(*tech.LAYERS["v3"])).insert(via)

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
        for wl, (metal, x) in bitcell.WORDLINES.items():
            _label(layout, top, metal, x0 + _line_x(bitcell, r + dummies, x), 20, f"{wl}{r}")
    for c in range(cols):
        for net in bitcell.TYPE.bls:
            if net in bitcell.LANDINGS:
                _label(layout, top, "m4", 10, tracks[c + dummies][net], f"{net}{c}")
                continue
            if bitcell.SWAPS:  # named as if column 0 were not mirrored, like the blocks next to it
                y = bitcell.HEIGHT * dummies + _rail_y(bitcell, c, bitcell.RAILS[net][0])
            else:
                y = _rail_y(bitcell, c + dummies, bitcell.RAILS[net][0])
            _label(layout, top, "m2", 10, y0 + y, f"{net}{c}")
    for net, x in bitcell.STRAPS.items():
        for xs in (x0 + x, x1 - x):
            _label(layout, top, "m3", xs, y0, net)
    return top
