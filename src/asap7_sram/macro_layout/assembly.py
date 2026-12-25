"""A macro of several arrays. Each has its own part of every word and its own control logic, so they share nothing
but the inputs and the supplies, and the wordlines stay short.

    +-------+-------+-------+-------+
    | cells | array | array | cells |    The arrays meet in the middle, and the bits leave at the left and the
    |       |       |       |       |    right edge. With 8 arrays there are two more columns of them further in,
    +-------+-------+-------+-------+    whose bits cross the outer arrays on M4.
    |            channel            |
    +-------+-------+-------+-------+    All other inputs come in at the left edge. In the channel each has a line
    | cells | array | array | cells |    on M4 over all arrays, and M3 lines from there up and down into them. The
    |       |       |       |       |    line for clk is wide. Two arrays have only the upper half.
    +-------+-------+-------+-------+

The inputs are not buffered. A buffer for clk would add its delay to every read, and to the hold time of wd_in.

Coordinates are nm. Blocks can only be mirrored or turned by 180 degrees, because gates have to stay vertical. The
channel is as high as it needs to be for the fins and the M4 of both halves to be on the same grids.
"""
import math
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path

import klayout.db as kdb

from .. import tech
from ..cells import Bitcell
from ..circuits import MUX
from ..control import Timing
from ..geom import Canvas, dbu
from ..views import M4_TRACK, M4_WIDE, M4_WIDE_SPACE, M4_WIDTH
from . import MacroLayout, build as build_array, fill, reference as array_reference
from .floorplan import CPP, CROSSING, Rect, Seat
from .logic import CLOCKS, PIN_LENGTH
from .openroad import TRACK
from .stdcells import SUPPLIES

MOST_COLUMNS = 72  # of one array. More make the wordline too slow
ABREAST = {1: 1, 2: 2, 4: 2, 8: 4}  # how many arrays are side by side, by their number
CLK_WIDTH = {2: 120, 4: 120, 8: 312}  # least width of the line for clk
GAP = CPP  # between arrays side by side, whose bitlines and other wires end at the edge
_PAST = 20  # M4 past the middle of an M3 that ends it
_END = 5  # M3 past a via
CLK_JOINTS = 3  # M3 lines, 36 nm wide, from the pin for clk to its line


@dataclass(frozen=True)
class Placed:
    """One of the arrays."""
    block: MacroLayout
    prefix: str  # of its nets in the macro
    seat: Seat
    x: float  # where its corner (0, 0) is
    y: float
    left: bool  # mirrored, with its bits at the left
    lower: bool  # upside down, with its inputs at the top
    bits: tuple[int | None, ...]  # which bit of the macro each of its bits is, None for a spare one

    def trans(self) -> kdb.Trans:
        # klayout mirrors about the x axis first, then rotates
        return kdb.Trans(2 if self.left else 0, self.left != self.lower, kdb.Vector(dbu(self.x), dbu(self.y)))

    def rect(self, r: Rect) -> Rect:
        """A rectangle of the block in the macro."""
        x0, y0, x1, y1 = r
        x0, x1 = (self.x - x1, self.x - x0) if self.left else (self.x + x0, self.x + x1)
        y0, y1 = (self.y - y1, self.y - y0) if self.lower else (self.y + y0, self.y + y1)
        return x0, y0, x1, y1

    def net(self, name: str) -> str:
        """Name in the macro of one of the block's nets."""
        signal, _, index = name.rstrip("]").partition("[")
        if signal in CROSSING:
            bit = self.bits[int(index)]
            return f"{signal}[{bit}]" if bit is not None else "VSS" if signal == "wd_in" else self.prefix + name
        shared = signal in ("addr_in", "we_in", "ce_in", *CLOCKS, *SUPPLIES)
        return CLOCKS.get(name, name) if shared else self.prefix + name


@dataclass(frozen=True)
class Assembly:
    """The same attributes as MacroLayout has, as far as they make sense here."""
    cell: kdb.Cell
    words: int
    bits: int
    width: float
    height: float
    arrays: tuple[Placed, ...]
    pins: dict[str, tuple[Rect, ...]]  # M4 shapes of every pin of the macro
    shared: dict[str, dict[str, float]]  # um of each metal between the arrays or across one, by net

    @property
    def fill(self) -> float:
        return sum(a.block.fill for a in self.arrays) / len(self.arrays)

    def wires(self) -> dict[str, dict[str, float]]:
        """um of each metal per net. What a net has inside an array is listed with the array's prefix."""
        inside = {a.prefix + net: length for a in self.arrays for net, length in a.block.wires().items()}
        return {**self.shared, **inside}

    def to_clk(self, a: Placed) -> float:
        """um from the pin for clk to where an array takes it over."""
        (_, y, _, _), (x0, y0, x1, y1) = self.pins["clk"][0], a.rect(a.block.pins["clk"][0])
        return ((x0 + x1) / 2 + min(abs(y0 - y), abs(y1 - y))) / 1000

    def length(self, pin: str) -> float:
        """um from a bit's pin to its cells, all metals together."""
        a, i = next((a, i) for a in self.arrays for i, bit in enumerate(a.bits) if f"[{bit}]" in pin)
        return a.block.length(pin.split("[")[0] + f"[{i}]") + sum(self.shared.get(pin, {}).values())


def split(words: int, bits: int) -> int:
    """How many arrays a macro needs."""
    for count in ABREAST:
        if MUX * -(-bits // count) <= MOST_COLUMNS:
            return count
    raise ValueError(f"{bits} bits are more than {max(ABREAST)} arrays of {MOST_COLUMNS} columns have")


def build(layout: kdb.Layout, bitcell: type[Bitcell], words: int, bits: int, timing: Timing = Timing(),
          folder: Path | None = None, lvt: bool = False, count: int | None = None) -> MacroLayout | Assembly:
    """A macro of any size, out of `count` arrays. If these have more bits than asked for, some leave out their
    farthest one."""
    if folder is None:
        with tempfile.TemporaryDirectory() as tmp:
            return build(layout, bitcell, words, bits, timing, Path(tmp), lvt, count)
    if words % MUX or bits < 1:
        raise ValueError(f"no macro has {words} words of {bits} bits")
    count = count or split(words, bits)
    rows, cols = words // MUX, MUX * -(-bits // count)
    name = f"asram_{words}x{bits}"
    if count == 1:
        return build_array(layout, bitcell, rows, cols, timing, name, folder, lvt)

    seats = (Seat.EDGE,) if ABREAST[count] == 2 else (Seat.CROSSED, Seat.INNER)
    blocks: dict[Seat, MacroLayout] = {}
    while len(blocks) < len(seats) or len({b.bottom_rows for b in blocks.values()}) > 1:  # all have to be as tall
        least = max((b.bottom_rows for b in blocks.values()), default=1)
        seat = next(s for s in seats if s not in blocks or blocks[s].bottom_rows < least)
        if seat in blocks:
            layout.delete_cell(blocks[seat].cell.cell_index())
        blocks[seat] = build_array(layout, bitcell, rows, cols, timing, f"{name}_{seat.name.lower()}",
                                   folder / seat.name.lower(), lvt, seat, least)
    return _assemble(layout, name, words, bits, count, blocks)


def reference(built: MacroLayout | Assembly, bitcell: type[Bitcell]) -> tuple[list, list[str]]:
    """Intended netlist of the macro as (devices, pins), for LVS."""
    if isinstance(built, MacroLayout):
        return array_reference(built, bitcell)
    devices, pins = [], {}
    for a in built.arrays:
        own, names = array_reference(a.block, bitcell)
        devices += [replace(m, d=a.net(m.d), g=a.net(m.g), s=a.net(m.s)) for m in own]
        pins |= dict.fromkeys(map(a.net, names))
    return devices, list(pins)


def summary(built: MacroLayout | Assembly) -> str:
    """The wires that matter most, on one line."""
    rd, wd = (max(built.length(f"{signal}[{i}]") for i in range(built.bits)) for signal in ("rd_out", "wd_in"))
    bits = f"longest wires to a bit: {rd:.1f} um for rd_out, {wd:.1f} um for wd_in"
    if isinstance(built, MacroLayout):
        return f"one array of {built.plan.rows} x {built.plan.cols}, {bits}"
    plan, away = built.arrays[0].block.plan, [built.to_clk(a) for a in built.arrays]
    return f"{len(built.arrays)} arrays of {plan.rows} x {plan.cols}, {min(away):.1f} to {max(away):.1f} um from the " \
           f"pin for clk, {bits}"


@dataclass(frozen=True)
class _Channel:
    """The wires between the two halves of a macro, or below its only one."""
    lower: float  # y of the lower arrays' corner (0, 0), or 0 without them
    upper: float  # y of the upper arrays'
    lines: dict[str, tuple[float, float]]  # y0, y1 of every input's M4
    clk_pin: tuple[float, float]  # y0, y1

    @classmethod
    def make(cls, block: MacroLayout, halves: int, clk_width: float) -> "_Channel":
        y = lower = 0.0
        if halves == 2:
            # turned upside down, a track is half a pitch higher
            lower = M4_TRACK * math.ceil((block.height - M4_WIDTH) / M4_TRACK) + M4_WIDTH
            y = lower + M4_WIDTH  # up to here and on to M4_WIDE_SPACE there may be supply lines
        lines = {}
        for net in sorted((n for n in block.pins if n.startswith(("addr_in", "we_in", "ce_in"))), reverse=True):
            y += 2 * M4_TRACK if lines else M4_TRACK  # no pins on neighbouring tracks, see logic.macro_pins
            lines[net] = y, y + M4_WIDTH
        clk = y + M4_WIDTH + M4_WIDE_SPACE

        def end(width: float) -> float:
            """Where the arrays can start, past the pin for clk."""
            return clk + width + M4_WIDTH + 2 * M4_WIDE_SPACE

        upper = end(clk_width)
        while halves == 2 and (upper - lower + 2 * block.plan.origin[1]) % tech.FIN_PITCH:
            upper += M4_TRACK
        width = max(w for w in M4_WIDE if end(w) <= upper)
        pin = clk + width + M4_WIDE_SPACE
        return cls(lower, upper, {**lines, "clk": (clk, clk + width)}, (pin, pin + M4_WIDTH))


def _assemble(layout: kdb.Layout, name: str, words: int, bits: int, count: int,
              blocks: dict[Seat, MacroLayout]) -> Assembly:
    block, abreast = next(iter(blocks.values())), ABREAST[count]
    channel = _Channel.make(block, count // abreast, CLK_WIDTH[count])
    width, height = (block.width + GAP) * abreast - GAP, channel.upper + block.height
    arrays = _place(blocks, count, bits, channel)
    c = Canvas(layout, name)
    for a in arrays:
        c.cell.insert(kdb.CellInstArray(a.block.cell.cell_index(), a.trans()))
        _copy_labels(c, a)
    pins, shared = _wire_bits(c, arrays, width)
    more = _wire_inputs(c, arrays, channel)
    pins |= more[0]
    for net, ((x0, y0, x1, y1),) in pins.items():
        c.label("m4", (x0 + x1) / 2, (y0 + y1) / 2, net)
    for net in SUPPLIES:
        straps = {a.rect(r)[1::2] for a in arrays for r in a.block.pins[net]}
        pins[net] = tuple((0, y0, width, y1) for y0, y1 in sorted(straps))
        for rect in pins[net]:
            c.rect("m4", *rect)
    _fill_gaps(c, arrays, channel, width)
    c.rect("boundary", 0, 0, width, height)
    return Assembly(c.cell, words, bits, width, height, tuple(arrays), pins, {**shared, **more[1]})


def _copy_labels(c: Canvas, a: Placed) -> None:
    """LVS reads the labels of the top cell only. Of the macro's own signals just the pins get one, because a net with
    a label at both ends could be open in between."""
    for metal in ("m1", "m2", "m3", "m4"):
        texts = a.block.cell.shapes(c.layout.layer(tech.LAYERS[metal][0], tech.LABEL_DATATYPE))
        for s in texts.each(kdb.Shapes.STexts):
            net, x, y = a.net(s.text_string), s.text_pos.x / dbu(1), s.text_pos.y / dbu(1)
            if s.text_string in SUPPLIES or net.startswith(a.prefix):
                c.label(metal, *a.rect((x, y, x, y))[:2], net)


def _place(blocks: dict[Seat, MacroLayout], count: int, bits: int, channel: _Channel) -> list[Placed]:
    """All arrays, from the lower left. Bits count up along the left edge of the macro, then along the right one."""
    abreast, out = ABREAST[count], []
    for k in range(count):
        half, column = divmod(k, abreast)
        seat = Seat.EDGE if Seat.EDGE in blocks else Seat.CROSSED if column in (0, abreast - 1) else Seat.INNER
        left, lower = column < abreast / 2, bool(channel.lower) and half == 0
        x = (blocks[seat].width + GAP) * column + blocks[seat].width * left
        out.append(Placed(blocks[seat], f"a{k}_", seat, x, channel.lower if lower else channel.upper, left, lower, ()))
    each = out[0].block.bits
    spare = count * each - bits  # at most one per array
    at = {(k, i): (not a.left, a.rect(a.block.pins[f"rd_out[{i}]"][0])[1])
          for k, a in enumerate(out) for i in range(each - (k >= count - spare))}
    number = {b: n for n, b in enumerate(sorted(at, key=at.get))}
    return [replace(a, bits=tuple(number.get((k, i)) for i in range(each))) for k, a in enumerate(out)]


Pins = dict[str, tuple[Rect, ...]]
Lengths = dict[str, dict[str, float]]


def _wire_bits(c: Canvas, arrays: list[Placed], width: float) -> tuple[Pins, Lengths]:
    """Every bit to the edge of the macro. The input of a spare one is tied to VSS."""
    pins, shared = {}, {}
    for a in arrays:
        for i, bit in enumerate(a.bits):
            for signal in CROSSING:
                net, pin = a.net(f"{signal}[{i}]"), a.block.pins[f"{signal}[{i}]"][0]
                if net == "VSS":  # the strap at the edge of the array runs under its pins
                    strap = max((s for s in a.block.plan.straps if s.net == "VSS"), key=lambda s: s.x)
                    c.rect("v3", *a.rect((strap.x - strap.width / 2, pin[1], strap.x + strap.width / 2, pin[3])))
                if bit is None:
                    continue
                _, y0, _, y1 = a.rect(pin)
                pins[net] = ((0, y0, PIN_LENGTH, y1) if a.left else (width - PIN_LENGTH, y0, width, y1),)
                if a.seat is Seat.INNER:
                    across = a.block.width + GAP
                    c.rect("m4", *((0, y0, across, y1) if a.left else (width - across, y0, width, y1)))
                    shared[net] = {"m4": across / 1000}
    return pins, shared


def _wire_inputs(c: Canvas, arrays: list[Placed], channel: _Channel) -> tuple[Pins, Lengths]:
    """One line on M4 per input, with M3 from there to every array. Opposite arrays have their pins at the same x."""
    drops: dict[str, set[float]] = {}  # middle of each M3, by net
    for a in arrays:
        for name in a.block.pins:
            if name in CLOCKS or name in channel.lines:
                x0, _, x1, _ = a.rect(a.block.pins[name][0])
                drops.setdefault(a.net(name), set()).add((x0 + x1) / 2)
    pins, shared = {}, {}
    for net, xs in drops.items():
        y0, y1 = channel.lines[net]
        bottom = channel.lower or y0 - _END
        for x in xs:
            c.rect("m3", x - 9, bottom, x + 9, channel.upper)
            c.rect("v3", x - 9, y0, x + 9, y1)
        shared[net] = {"m3": len(xs) * (channel.upper - bottom) / 1000, "m4": max(xs) / 1000}
        start = 0.0
        if net == "clk":
            # M4 cannot change its width, so the pin is a wire of its own, and short M3 lines join the two
            taken = [*(x for all_x in drops.values() for x in all_x),
                     *(a.rect((s.x, 0, s.x, 0))[0] for a in arrays for s in a.block.plan.straps)]
            joints = [x for x in range(4 * TRACK, 40 * TRACK, 2 * TRACK)
                      if all(abs(x - t) >= 1.5 * TRACK for t in taken)][:CLK_JOINTS]
            top0, top1 = channel.clk_pin
            for x in joints:
                c.rect("m3", x - TRACK / 2, y0 - _END, x + TRACK / 2, top1 + _END)
                for a, b in ((y0, y1), (top0, top1)):
                    c.rect("v3", x - TRACK / 2, a, x + TRACK / 2, b)
            start = joints[0] - 2 * _PAST
            c.rect("m4", 0, top0, joints[-1] + 2 * _PAST, top1)
        c.rect("m4", start, y0, max(xs) + _PAST, y1)
        y0, y1 = channel.clk_pin if net == "clk" else (y0, y1)
        pins[net] = ((0, y0, PIN_LENGTH, y1),)
    return pins, shared


def _fill_gaps(c: Canvas, arrays: list[Placed], channel: _Channel, width: float) -> None:
    """Fins and gates between the arrays, and the supplies of both halves through the channel."""
    first = arrays[0].block
    plan, edge = first.plan, first.plan.cell_rows[0].y
    top = first.height + tech.FIN_W / 2  # the edge of an array is on a fin
    gaps = [a.rect((-GAP, edge, 0, top)) for a in arrays]
    if channel.lower:
        gaps.append((0, channel.lower - edge, width, channel.upper + edge))
        lowest = min(s.y0 for s in plan.straps)
        for a in (a for a in arrays if a.lower):
            for s in (s for s in a.block.plan.straps if s.y0 == lowest):
                x0, y0, x1, _ = a.rect((s.x - s.width / 2, 0, s.x + s.width / 2, lowest))
                c.rect("m3", x0, y0, x1, channel.upper + lowest)
    fill(c, kdb.Region([kdb.Box(*map(dbu, r)) for r in gaps]), channel.upper + plan.origin[1])
