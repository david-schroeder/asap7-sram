"""Several equal and independent memories in one macro. Place and route keeps a halo free around every macro, and
this way a group of small ones has only one around all of them.

    +--------+--------+
    | copy 2 | copy 3 |    Every copy is a finished macro as it is, with its own control logic and all of its pins,
    +--------+--------+    also that for clk. Neighbours are mirrored and share nothing but the supplies. Copy 0 is at
    | copy 0 | copy 1 |    the lower left, and its pins are called c0_clk, c0_addr_in[0] and so on.
    +--------+--------+

A shared pin for clk would need wide wires between the copies, and would reach them at different times. With a pin for
each, the clock tree balances the copies as it does with separate macros, and the timing of one copy counts for all.

The copies are mirrored so that most pins are at the left and right edge of the block. Those further in can only be
reached from above, on M5. Pins can be 96 nm apart there, too close for two wires on the same M5 track, and two M5
stripes of the power grid can lie right over them. So these pins are longer, and have tracks to choose from. Where the
M4 of the copy ends before, the block adds some, up to 0.03 fF.

This works with everything that has a cell, an outline, pins and arrays like an `Assembly`. Between two rows there is
a gap below 0.5 um, for fins and M4 to stay on their grids.
"""
import math
import warnings
from dataclasses import dataclass, replace

import klayout.db as kdb

from .. import tech, views
from ..cells import Bitcell
from ..geom import Canvas, dbu
from ..views import M4_LENGTH, M4_OFFSET, M4_SPACE, M4_TRACK
from . import MacroLayout, assembly, description, fill
from .assembly import GAP, Assembly, Placed, Turned
from .floorplan import Rect, Seat
from .stdcells import SUPPLIES

MOST = 16
# nm of M4 that a pin further in has, if there is room. The pads of vias on it are 46 long. They have to be on the M5
# tracks, and two stripes of the power grid with their spacing block 480 of these. So wherever the stripes are, a pin
# of this length keeps one track, and two if another pin is too near in y for both to be on the same one
INNER_PIN = 720
ONE_TRACK, TWO_TRACKS = 480 + 46 + M4_TRACK, 480 + 46 + 2 * M4_TRACK
M4_END = 40  # from the end of a wire to the next one on its track, also on M5
LEAST_GAP = 2 * tech.FIN_PITCH  # between two rows, for a piece of gate that is long enough


@dataclass(frozen=True)
class Copy(Turned):
    prefix: str  # of its nets and pins in the block
    x: float  # where its corner (0, 0) is
    y: float
    left: bool  # mirrored left and right
    lower: bool  # upside down
    row: int
    x0: float  # its left edge

    def net(self, name: str) -> str:
        return name if name in SUPPLIES else self.prefix + name


@dataclass(frozen=True)
class Copies:
    """The same attributes as MacroLayout has, as far as they make sense here."""
    cell: kdb.Cell
    one: MacroLayout | Assembly
    columns: int
    rows: int
    width: float
    height: float
    copies: tuple[Copy, ...]
    pins: dict[str, tuple[Rect, ...]]  # M4 shapes of every pin of the block

    @property
    def fill(self) -> float:
        return self.one.fill

    def wires(self) -> dict[str, dict[str, float]]:
        """um of each metal per net of one copy. They are the same in all of them."""
        return self.one.wires()


@dataclass(frozen=True)
class _Side:
    """What a finished macro has at its lower or upper edge, where a mirrored copy can go on."""
    end: float  # y up to which it has fins and gates
    straps: tuple[Rect, ...]  # supply lines on M3 that end there
    empty: kdb.Region  # without fins and gates before that


def arrange(count: int, width: float, height: float) -> tuple[int, int]:
    """Columns and rows for so many copies of that size, as close to a square as possible."""
    shapes = [(columns, count // columns) for columns in range(1, count + 1) if count % columns == 0]
    return min(shapes, key=lambda s: abs(math.log(s[0] * width / (s[1] * height))))


def check(count: int, shape: tuple[int, int] | None = None) -> None:
    """Raise ValueError for a block that does not exist."""
    if not 2 <= count <= MOST:
        raise ValueError(f"a macro can have 2 to {MOST} copies, and not {count}")
    if shape and (min(shape) < 1 or shape[0] * shape[1] != count):
        raise ValueError(f"{shape[0]} x {shape[1]} is no arrangement of {count} copies")


def name(one: str, columns: int, rows: int) -> str:
    return f"{one}_c{columns}x{rows}"


def build(layout: kdb.Layout, one: MacroLayout | Assembly, count: int, shape: tuple[int, int] | None = None) -> Copies:
    """A block of `count` copies of a macro in the same layout, in (columns, rows) or as `arrange` says."""
    check(count, shape)
    columns, rows = shape or arrange(count, one.width, one.height)
    copies = _place(one, columns, rows)
    c = Canvas(layout, name(one.cell.name, columns, rows))
    pins: dict[str, tuple[Rect, ...]] = {}
    for copy in copies:
        c.cell.insert(kdb.CellInstArray(one.cell.cell_index(), copy.trans()))
        _copy_labels(c, one.cell, copy)
    width, height = (max(copy.rect((0, 0, one.width, one.height))[k] for copy in copies) for k in (2, 3))
    longer = _longer(layout, one)
    for copy in copies:
        for net, rects in longer.items():
            out = [copy.rect(r) for r in one.pins[net]]
            pins[copy.net(net)] = tuple(a if a[0] == 0 or a[2] == width else copy.rect(b) for a, b in zip(out, rects))
            for rect in pins[copy.net(net)]:
                c.rect("m4", *rect)
    hidden = _hidden([(n, r) for n, rects in pins.items() for r in rects if r[0] > 0 and r[2] < width])
    if hidden:
        warnings.warn(f"{c.cell.name}: some pins between two copies are too short, because other wires are near. If "
                      f"the M5 stripes of a power grid lie over them, a router does not reach {', '.join(hidden)}")
    for net in SUPPLIES:
        straps = sorted({copy.rect(r)[1::2] for copy in copies for r in one.pins[net]})
        pins[net] = tuple((0, y0, width, y1) for y0, y1 in straps)
        for rect in pins[net]:
            c.rect("m4", *rect)
    _join(c, one, copies, width)
    c.rect("boundary", 0, 0, width, height)
    return Copies(c.cell, one, columns, rows, width, height, tuple(copies), pins)


def reference(built: Copies, bitcell: type[Bitcell]) -> tuple[list, list[str]]:
    """Intended netlist of the block as (devices, pins), for LVS."""
    own, names = assembly.reference(built.one, bitcell)
    devices = [replace(m, d=c.net(m.d), g=c.net(m.g), s=c.net(m.s)) for c in built.copies for m in own]
    return devices, list(dict.fromkeys(c.net(n) for c in built.copies for n in names))


def describe(built: Copies, one: views.Macro | None = None) -> views.Macro:
    """What the views need to know, from the description of a single copy. Only the name, the outline and the pins are
    those of the block."""
    inner = {x for copy in built.copies for x in (copy.x0, copy.x0 + built.one.width)} - {0, built.width}
    m = replace(one or description(built.one), name=built.cell.name, width=built.width, height=built.height,
                copies=len(built.copies), inner=tuple(sorted(inner)))
    return replace(m, pins=tuple(views.Pin(n, built.pins[n]) for n in m.pin_names()))


def summary(built: Copies) -> str:
    return f"{len(built.copies)} copies in {built.columns} columns and {built.rows} rows, each of " \
           f"{built.one.width / 1000:.3f} x {built.one.height / 1000:.3f} um: {assembly.summary(built.one)}"


def _place(one: MacroLayout | Assembly, columns: int, rows: int) -> list[Copy]:
    """All copies, row by row from the lower left. Rows meet with their upper edges first, then with the lower ones."""
    signals = [r for net, rects in one.pins.items() if net not in SUPPLIES for r in rects]
    lefts, fin, bottom, out = sum(x0 == 0 for x0, *_ in signals), _fin(one), 0.0, []
    for row in range(rows):
        lower, y = row % 2 == 1, bottom + one.height * (row % 2)
        # where fins and M4 of the first row are, there have to be those of this one
        while (y - 2 * fin * lower) % tech.FIN_PITCH or (y - 2 * M4_OFFSET * lower) % M4_TRACK:
            y += 1
        for column in range(columns):
            left, x0 = columns > 1 and column % 2 == (0 if 2 * lefts < len(signals) else 1), (one.width + GAP) * column
            out.append(Copy(f"c{len(out)}_", x0 + one.width * left, y, left, lower, row, x0))
        bottom = y + one.height * (not lower) + LEAST_GAP
    return out


def _longer(layout: kdb.Layout, one: MacroLayout | Assembly) -> dict[str, tuple[Rect, ...]]:
    """The signal pins with a length of INNER_PIN, or as far as the next wire on the track allows."""
    m4, out = kdb.Region(one.cell.begin_shapes_rec(layout.layer(*tech.LAYERS["m4"]))).merged(), {}
    for net, rects in one.pins.items():
        for x0, y0, x1, y1 in rects if net not in SUPPLIES else ():
            left = x0 == 0
            reach = kdb.Region(kdb.Box(*map(dbu, (x0, y0, x0 + INNER_PIN + M4_END, y1) if left
                                            else (x1 - INNER_PIN - M4_END, y0, x1, y1))))
            near = m4 & reach.sized(0, dbu(M4_SPACE) - 1, 2)
            others = near - near.interacting(kdb.Region(kdb.Box(*map(dbu, (x0, y0, x1, y1)))))
            if left:
                end = min((b.bbox().left * layout.dbu * 1000 for b in others.each()), default=INNER_PIN + M4_END)
                rect = x0, y0, max(x1, math.floor(end - M4_END)), y1
            else:
                end = max((b.bbox().right * layout.dbu * 1000 for b in others.each()), default=x1 - INNER_PIN - M4_END)
                rect = min(x0, math.ceil(end + M4_END)), y0, x1, y1
            out[net] = *out.get(net, ()), rect
    return out


def _hidden(inner: list[tuple[str, Rect]]) -> list[str]:
    """The pins that are too short for a free M5 track at every position of the power grid."""
    out = []
    for net, (x0, y0, x1, _) in inner:
        near = any(0 < abs(y0 - r[1]) < M4_LENGTH + M4_END and r[0] < x1 and x0 < r[2] for _, r in inner)
        if x1 - x0 < (TWO_TRACKS if near else ONE_TRACK):
            out.append(net)
    return out


def _arrays(one: MacroLayout | Assembly) -> tuple[Placed, ...]:
    return one.arrays if isinstance(one, Assembly) else (Placed(one, "", Seat.EDGE, 0, 0, False, False, ()),)


def _fin(one: MacroLayout | Assembly) -> float:
    """y of the middle of one of its fins."""
    a = _arrays(one)[-1]
    return a.rect((0, a.block.plan.origin[1], 0, 0))[1]


def _side(one: MacroLayout | Assembly, upper: bool) -> _Side:
    arrays = _arrays(one)
    ends, straps, empty = set(), [], kdb.Region()
    for a in (a for a in arrays if a.row == (max(b.row for b in arrays) if upper else 0)):
        plan, top = a.block.plan, upper != a.lower  # whether it is the upper edge of the array itself
        end = plan.height + tech.FIN_W / 2 if top else plan.cell_rows[0].y
        ends.add(a.rect((0, end, 0, end))[1])
        lowest = min(s.y0 for s in plan.straps)
        straps += [a.rect((s.x - s.width / 2, lowest, s.x + s.width / 2, s.y1)) for s in plan.straps
                   if s.y0 == lowest and (not top or s.y1 == plan.height)]
        if top:
            empty += assembly.open_top(a.block).transformed(a.trans())
    end, = ends
    return _Side(end, tuple(straps), empty)


def _copy_labels(c: Canvas, cell: kdb.Cell, copy: Copy) -> None:
    """LVS reads the labels of the top cell only."""
    for metal in ("m1", "m2", "m3", "m4"):
        texts = cell.shapes(c.layout.layer(tech.LAYERS[metal][0], tech.LABEL_DATATYPE))
        for s in list(texts.each(kdb.Shapes.STexts)):
            x, y = s.text_pos.x / dbu(1), s.text_pos.y / dbu(1)
            c.label(metal, *copy.rect((x, y, x, y))[:2], copy.net(s.text_string))


def _join(c: Canvas, one: MacroLayout | Assembly, copies: list[Copy], width: float) -> None:
    """Supplies on M3 from row to row, and fins and gates in all gaps."""
    sides, gaps = {upper: _side(one, upper) for upper in (False, True)}, kdb.Region()

    def end(copy: Copy, upper: bool) -> float:
        y = sides[upper != copy.lower].end
        return copy.rect((0, y, 0, y))[1]

    def empty(copy: Copy, upper: bool) -> kdb.Region:
        return sides[upper != copy.lower].empty.transformed(copy.trans())

    def wider(region: kdb.Region) -> kdb.Region:
        """Over the gap to the next copy, and over the whole fin on the edge of the array."""
        return region.sized(dbu(GAP), dbu(tech.FIN_W / 2), 2)

    def box(*rect: float) -> kdb.Region:
        return kdb.Region(kdb.Box(*map(dbu, rect)))

    for copy in copies:
        beside = next((b for b in copies if b.row == copy.row and b.x0 > copy.x0), None)
        if beside:
            gaps += box(copy.x0 + one.width, end(copy, False), beside.x0, end(copy, True))
            # At the edge of the block, fins would be too short where neither of the two has any
            for upper in [u for u, row in ((False, 0), (True, copies[-1].row)) if copy.row == row]:
                gaps -= wider(empty(copy, upper)) & wider(empty(beside, upper))
    for copy in copies:
        above = next((b for b in copies if b.row == copy.row + 1 and b.x == copy.x), None)
        if above:
            for rect in sides[not copy.lower].straps:
                x0, y0, x1, _ = copy.rect(rect)
                c.rect("m3", x0, y0, x1, above.rect(rect)[3])
            # half a fin further, because the one on the edge of an array counts for both
            gaps += box(0, end(copy, True) - tech.FIN_W / 2, width, end(above, False) + tech.FIN_W / 2)
            gaps += empty(copy, True) + empty(above, False)
    fill(c, gaps.merged(), _fin(one))
