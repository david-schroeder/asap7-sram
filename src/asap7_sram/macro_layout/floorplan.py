"""Where everything in a macro goes, before any standard cell is placed.

    +----------+---------------+--------+
    |          |               |        |
    |  array   | column blocks |  cell  |
    |          |               |  rows  |
    |          +---------------+        |
    |          |      gap      |        |
    +----------+---------------+        |
    | wordline |                        |
    | drivers  |       cell rows        |
    +----------+                        |
    |            cell rows              |
    +-----------------------------------+

All cell rows are on one grid of 270 nm from the bottom to the top. The fins of the cells continue those of the
array blocks, which puts the edges of the rows between two fins, while the blocks' edges are on one. The row
below the wordline drivers has VSS at its top, as the drivers have at their lower edge. Every row starts with a
TAPCELL.

Coordinates are nm, with the lower left corner of the macro at (0, 0). The data path sits at a multiple of
48 nm, which keeps its M4 on the tracks.
"""
import math
from collections.abc import Iterator
from dataclasses import dataclass, replace
from enum import Enum

import klayout.db as kdb

from .. import tech
from ..banks import Bank
from ..cells import Bitcell, load_block
from ..cells.periphery import BIT
from ..cells.sense_amp import END_CELL
from ..circuits import MUX
from ..geom import dbu
from ..macro import column_blocks
from ..views import M4_TRACK, M4_WIDE_SPACE, PDN_PITCH, PDN_STRIPE

ROW = 270  # height of a standard cell
CPP = tech.CPP
TAP = 2 * CPP  # width of TAPCELL
STRIP = 20 * CPP  # room beside the taps in the rows next to the column blocks, enough for one flip-flop
WIDE_STRIP = 28 * CPP  # the same in a bank with a mask bit for every bit, which has the most cells per bit
MARGIN = 9  # from the outline to the lowest M1, half its spacing rule
SEAM = 1.5 * tech.FIN_PITCH  # from the wordline drivers to the cells. Half a fin pitch is too close for M1.
GAP = 150  # least height between the column blocks and the cells, for wires to their control lines

M3_STRAP = 36  # wide, as in the array
PAST_RAIL = 14  # that a strap on M3 goes on past the middle of the last rail
M4_STRAP = 120
M4_STRAPS = {"VSS": 96, "VDD": 624}  # lower edges, repeated with the pitch of a bit
# M4 tracks within a bit on which the lines of one array cross another. They keep clear of the supplies and of each
# other's neighbouring tracks. The one for the mask is next to a write line, which only switches after the clock edge
CROSSING = {"wd_in": 300, "rd_out": 828, "w_mask_in": 540}
LINES = {"line0": 828, "line1": 540, "line2": 444}  # the same for the lines between banks, where no rd_out crosses
BANKED = {"w_mask_in": 12}  # and for the mask there, on the track next to line0

Rect = tuple[float, float, float, float]


class Seat(Enum):
    """Where an array sits in a macro of several. Its bits leave at its right edge, and all other inputs come from
    below on M3."""
    EDGE = "at the edge of the macro"
    CROSSED = "at the edge of the macro, with the bits of another array crossing it"
    INNER = "next to a crossed array"


@dataclass(frozen=True)
class CellRow:
    x0: float
    x1: float
    y: float
    flipped: bool  # upside down, with VSS at the top

    def rails(self) -> tuple[tuple[str, float], tuple[str, float]]:
        """Both supplies with the y of their M1 rails."""
        lower, upper = ("VDD", "VSS") if self.flipped else ("VSS", "VDD")
        return (lower, self.y), (upper, self.y + ROW)


@dataclass(frozen=True)
class Strap:
    """Vertical supply line on M3."""
    net: str
    x: float
    width: float
    y0: float
    y1: float
    drawn: float  # the data path already has it from here up


@dataclass(frozen=True)
class Floorplan:
    rows: int
    cols: int
    width: float
    height: float
    origin: tuple[float, float]  # of the data path
    corner: float  # x, right edge of the array and the wordline drivers
    right: float  # x, right edge of the column blocks
    below: float  # y, lower edge of the longest column block
    drivers: float  # y, lower edge of the wordline drivers
    cell_rows: tuple[CellRow, ...]
    straps: tuple[Strap, ...]
    crossings: tuple[Rect, ...] = ()  # M4 that belongs to another array
    banked: bool = False

    def blocks(self) -> list[Rect]:
        """What the data path covers."""
        return [(0, self.drivers, self.corner, self.height), (self.corner, self.below, self.right, self.height)]

    def gap(self) -> Rect:
        """Between the column blocks and the cell rows below them."""
        return self.corner, max(r.y + ROW for r in self.cell_rows if r.x0 < self.right), self.right, self.below

    def seam(self) -> Rect:
        """Between the wordline drivers and the cell rows below them."""
        return 0, self.drivers - SEAM, self.corner, self.drivers

    def m4_straps(self) -> Iterator[tuple[str, Rect]]:
        """Supply lines across the macro, between the write lines over the column blocks."""
        first = self.origin[1] % BIT - BIT
        for k in range(math.ceil((self.height - first) / BIT)):
            for net, y in M4_STRAPS.items():
                y += first + BIT * k
                if 0 <= y and y + M4_STRAP <= self.height:
                    yield net, (0, y, self.width, y + M4_STRAP)

    def m4_tracks(self, y0: float, y1: float) -> list[float]:
        """Centres of the M4 tracks between y0 and y1 that are far enough from every supply line."""
        straps = [r for _, r in self.m4_straps()]
        lower = [M4_TRACK * k for k in range(math.ceil(y0 / M4_TRACK), math.floor(y1 / M4_TRACK))]
        half = M4_TRACK / 2
        free = [y + half / 2 for y in lower
                if all(y + half + M4_WIDE_SPACE <= a or y >= b + M4_WIDE_SPACE for _, a, _, b in straps)]
        return [y for y in free if all(abs(y - (a + b) / 2) > M4_TRACK for _, a, _, b in self.crossings)]

    def crossing(self, signal: str, bit: int) -> Rect:
        """The line on which `signal` of this bit crosses an array."""
        y = self.origin[1] + BIT * bit + {**CROSSING, **LINES, **(BANKED if self.banked else {})}[signal]
        return 0, y - M4_TRACK / 4, self.width, y + M4_TRACK / 4


def make(bitcell: type[Bitcell], datapath: kdb.Cell, rows: int, cols: int, bottom_rows: int,
         seat: Seat | None = None, mask: int | tuple[int, ...] | None = None, bank: Bank | None = None) -> Floorplan:
    """Floorplan with `bottom_rows` cell rows below the wordline drivers. `mask` is that of logic.py."""
    layer = datapath.layout().layer(*tech.LAYERS["boundary"])
    outline = kdb.Region(datapath.begin_shapes_rec(layer)).merged()
    box, nm = outline.bbox(), dbu(1)
    corner = bitcell.WIDTH * (rows + 1) + bitcell.ROW_END
    beside = kdb.Region(kdb.Box(dbu(corner), box.bottom, box.right, box.top))

    # First in the frame of the data path, where its lower edge is at box.bottom
    dx = -box.left / nm
    dy = M4_TRACK * math.ceil((MARGIN + 9 + ROW * bottom_rows + SEAM - box.bottom / nm) / M4_TRACK)
    corner, right = dx + corner, dx + box.right / nm
    drivers, below = dy + box.bottom / nm, dy + (outline & beside).bbox().bottom / nm
    first = drivers - SEAM - ROW * bottom_rows
    # wide enough for the power grid of OpenROAD-flow-scripts to find every supply, see views.check
    strip = CPP * math.ceil(max(TAP + (WIDE_STRIP if bank and mask == 1 else STRIP),
                                PDN_PITCH + PDN_STRIPE - right) / CPP)
    width, height = right + strip, dy + box.top / nm

    cell_rows = []
    for k in range(math.floor((height - PAST_RAIL - first) / ROW)):
        y = first + ROW * k
        x0 = 0 if k < bottom_rows else corner if y + ROW + GAP <= below else right
        cell_rows.append(CellRow(x0, width, y, (bottom_rows - k) % 2 == 1))

    # The array's lines and one pair of the write driver's go on down to the lowest cell row
    straps, lowest, highest = [], first - PAST_RAIL, cell_rows[-1].y + ROW + PAST_RAIL
    for net, x in bitcell.STRAPS.items():
        straps += [Strap(net, x, M3_STRAP, lowest, height, drivers)
                   for x in (dx - bitcell.WIDTH + x, corner - bitcell.ROW_END - x)]
    x, y0, y1 = corner, dy - END_CELL, dy + bitcell.HEIGHT * cols + END_CELL
    blocks = column_blocks(mask is not None)
    for name in blocks:
        for net, xs in getattr(load_block(name), "M3", {}).items():
            for i, a in enumerate(xs if net in M4_STRAPS else ()):
                extended = name == blocks[-1] and i == 0
                straps.append(Strap(net, x + a, 18, lowest if extended else y0, y1, y0))
        x += load_block(name).DEPTH
    for net, a in (("VDD", 90), ("VSS", 36)):
        straps.append(Strap(net, width - a, M3_STRAP, lowest, highest, highest))
    plan = Floorplan(rows, cols, width, height, (dx, dy), corner, right, below, drivers, tuple(cell_rows),
                     tuple(straps), banked=bool(bank))
    signals = bank.passing() if bank else CROSSING if seat is Seat.CROSSED else ()
    return replace(plan, crossings=tuple(plan.crossing(s, i) for i in range(cols // MUX) for s in signals
                                         if s != "w_mask_in" or mask == 1))
