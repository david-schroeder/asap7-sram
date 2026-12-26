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

A write mask with a bit for every bit of data leaves with these. Mask bits that several bits share come in at the left
edge like the other inputs, because two arrays can need the same one. Every array has a register of its own for them.

The inputs are not buffered. A buffer for clk would add its delay to every read, and to the hold time of wd_in.

More words than one array has go into 2 or 4 banks, see banks.py. A bank is one column of one or two arrays:

    +-------+-------+-------+-------+
    | array | cells | array | cells |    Nothing is mirrored left and right. All inputs come in at the left edge, wd_in
    |       |       |       |       |    and masks of a single bit on M4 lines across all banks. rd_out leaves at the
    +-------+-------+-------+-------+    right edge. A bank farther to the left gets clk earlier, but its data have a
    |            channel            |    longer way. These lines run on M4 as well, one per bank and bit, and end in the
    +-------+-------+-------+-------+    last bank.
    | array | cells | array | cells |    With 4 banks the inputs that pick the bank have two M4 lines side by side in
    |       |       |       |       |    the channel, because a gate more has to be through before clk rises.
    +-------+-------+-------+-------+

Coordinates are nm. Blocks can only be mirrored or turned by 180 degrees, because gates have to stay vertical. The
channel is as high as it needs to be for the fins and the M4 of both halves to be on the same grids.
"""
import math
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path

import klayout.db as kdb

from .. import banks, tech
from ..banks import Bank
from ..cells import Bitcell
from ..circuits import MUX
from ..control import Timing
from ..control import timing as default_timing
from ..geom import Canvas, dbu
from ..views import M4_TRACK, M4_WIDE, M4_WIDE_SPACE, M4_WIDTH, name as macro_name
from . import MacroLayout, build as build_array, fill, reference as array_reference
from .floorplan import CPP, CROSSING, LINES, Rect, Seat
from .logic import CLOCKS, PIN_LENGTH
from .openroad import TRACK
from .stdcells import SUPPLIES

MOST_COLUMNS = 72  # of one array. More make the wordline too slow
MOST_ROWS = 64, 128  # of one array: before a macro gets banks, and at all
ABREAST = {1: 1, 2: 2, 4: 2, 8: 4}  # how many arrays are side by side, by their number
CLK_WIDTH = {2: 120, 4: 120, 8: 312}  # least width of the line for clk
GAP = CPP  # between arrays side by side, whose bitlines and other wires end at the edge
_PAST = 20  # M4 past the middle of an M3 that ends it
_END = 5  # M3 past a via
CLK_JOINTS = 3  # M3 lines, 36 nm wide, from the pin for clk to its line, and between two lines of one input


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
    mask: int | None = None  # how many bits of the macro share a mask bit
    bank: Bank | None = None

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
        if signal == "w_mask_in":
            bit = self.bits[int(index) * self.block.mask]
            if bit is None:  # it does not matter for a spare one, but nothing may float
                return "VSS" if self.mask == 1 else "w_mask_in[0]"
            return f"w_mask_in[{bit // self.mask}]"
        if signal in CROSSING:
            bit = self.bits[int(index)]
            return f"{signal}[{bit}]" if bit is not None else "VSS" if signal == "wd_in" else self.prefix + name
        if signal in LINES:  # also those of spare bits, whose gates in the last bank must not float
            return f"{'lower' if self.lower else 'upper'}_{name}"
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
    mask: int | None = None  # how many bits share a bit of the write mask, or None without one

    @property
    def banks(self) -> int:
        return self.arrays[0].bank.count if self.arrays[0].bank else 1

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
        """um from a bit's pin to its cells, all metals together. With banks, those of the last one."""
        signal = pin.split("[")[0]
        a, i = next((a, i) for a in reversed(self.arrays) for i, bit in enumerate(a.bits) if f"{signal}[{bit}]" == pin)
        return a.block.length(f"{signal}[{i}]") + sum(self.shared.get(pin, {}).values())

    def line_length(self) -> float:
        """um of the longest line between banks, from the first bank to the last, all metals together."""
        um = {net: sum(length.values()) for net, length in self.shared.items() if "_line0" in net}
        for a in self.arrays:
            for name in (n for n in a.block.pins if n.startswith("line0")):
                um[a.net(name)] += a.block.length(name)
        return max(um.values())


def split(words: int, bits: int) -> tuple[int, int]:
    """How many banks a macro needs, and how many arrays each of them has. Banks are faster than taller arrays, which
    are only for what does not fit into banks otherwise."""
    for rows in MOST_ROWS:
        number = 1
        while words > MUX * rows * number:
            number *= 2
        if number > banks.MOST:
            continue
        for count in ABREAST if number == 1 else (1, 2):  # a bank is one column of arrays
            if MUX * -(-bits // count) <= MOST_COLUMNS:
                return number, count
    raise ValueError(f"there is no way to split {words} words of {bits} bits over arrays of up to {MOST_ROWS[-1]} rows "
                     f"and {MOST_COLUMNS} columns")


def build(layout: kdb.Layout, bitcell: type[Bitcell], words: int, bits: int, timing: Timing | None = None,
          folder: Path | None = None, lvt: bool = True, count: int | None = None, number: int = 1,
          mask: int | None = None) -> MacroLayout | Assembly:
    """A macro of any size, out of `number` banks of `count` arrays, or without a count as `split` says. If the arrays
    have more bits than asked for, some leave out their farthest one, or all that share the farthest mask bit. `mask`
    is how many bits share one, or None without a mask. `timing` is by default what the size of the arrays needs."""
    if folder is None:
        with tempfile.TemporaryDirectory() as tmp:
            return build(layout, bitcell, words, bits, timing, Path(tmp), lvt, count, number, mask)
    if count is None:
        number, count = split(words, bits)
    if words % (MUX * number) or bits < 1:
        raise ValueError(f"no macro has {words} words of {bits} bits")
    least = each = -(-bits // count)
    if mask and mask <= each:
        each = mask * -(-each // mask)
    if mask and (bits % mask or each % mask and (mask % each or bits != count * each) or each == 1 < mask
                 or each > least and MUX * each > MOST_COLUMNS):
        raise ValueError(f"{bits} bits in {count} arrays cannot share mask bits by {mask}")
    rows, cols = words // MUX // number, MUX * each
    timing = timing or default_timing(rows, cols)
    name = macro_name(words, bits, mask, lvt)
    if number > 1:
        if number not in (2, 4) or count > 2:
            raise ValueError(f"there is no floorplan for {number} banks of {count} arrays")
        kinds = {f"bank{k}": (Seat.EDGE, Bank(k, number)) for k in range(number)}
    elif count == 1:
        return build_array(layout, bitcell, rows, cols, timing, name, folder, lvt, mask=mask)
    else:
        kinds = {s.name.lower(): (s, None)
                 for s in ((Seat.EDGE,) if ABREAST[count] == 2 else (Seat.CROSSED, Seat.INNER))}

    blocks: dict[str, MacroLayout] = {}
    while len(blocks) < len(kinds) or len({b.bottom_rows for b in blocks.values()}) > 1:  # all have to be as tall
        least = max((b.bottom_rows for b in blocks.values()), default=1)
        kind = next(k for k in kinds if k not in blocks or blocks[k].bottom_rows < least)
        if kind in blocks:
            layout.delete_cell(blocks[kind].cell.cell_index())
        seat, bank = kinds[kind]
        blocks[kind] = build_array(layout, bitcell, rows, cols, timing, f"{name}_{kind}", folder / kind, lvt, seat,
                                   least, mask and min(mask, each), bank)
    return _assemble(layout, name, words, bits, blocks, kinds, count, number, mask)


def reference(built: MacroLayout | Assembly, bitcell: type[Bitcell]) -> tuple[list, list[str]]:
    """Intended netlist of the macro as (devices, pins), for LVS."""
    if isinstance(built, MacroLayout):
        return array_reference(built, bitcell)
    devices, pins = [], {}
    for a in built.arrays:
        own, names = array_reference(a.block, bitcell)
        devices += [replace(m, d=a.net(m.d), g=a.net(m.g), s=a.net(m.s)) for m in own]
        pins |= dict.fromkeys(n for n in map(a.net, names) if n in built.pins or n.startswith(a.prefix))
    return devices, list(pins)


def summary(built: MacroLayout | Assembly) -> str:
    """The wires that matter most, on one line."""
    rd, wd = (max(built.length(f"{signal}[{i}]") for i in range(built.bits)) for signal in ("rd_out", "wd_in"))
    bits = f"longest wires to a bit: {rd:.1f} um for rd_out, {wd:.1f} um for wd_in"
    if isinstance(built, MacroLayout):
        return f"one array of {built.plan.rows} x {built.plan.cols}, {bits}"
    plan, away = built.arrays[0].block.plan, [built.to_clk(a) for a in built.arrays]
    lines = f", {built.line_length():.1f} um for the lines between banks" if built.banks > 1 else ""
    of = f"{built.banks} banks of {len(built.arrays) // built.banks}" if built.banks > 1 else f"{len(built.arrays)}"
    return f"{of} arrays of {plan.rows} x {plan.cols}, {min(away):.1f} to {max(away):.1f} um from the " \
           f"pin for clk, {bits}{lines}"


@dataclass(frozen=True)
class _Channel:
    """The wires between the two halves of a macro, or below its only one."""
    lower: float  # y of the lower arrays' corner (0, 0), or 0 without them
    upper: float  # y of the upper arrays'
    lines: dict[str, tuple[float, float]]  # y0, y1 of every input's M4, see _wires
    clk_pin: tuple[float, float]  # y0, y1

    @classmethod
    def make(cls, block: MacroLayout, halves: int, clk_width: float, number: int = 1,
             masks: tuple[list[str], ...] = ()) -> "_Channel":
        """`masks` are the shared mask bits: those of the lower arrays only, of both halves, and of the upper ones
        only. In this order the M3 lines of two that go to the same x in opposite arrays do not meet."""
        y = lower = 0.0
        if halves == 2:
            # turned upside down, a track is half a pitch higher
            lower = M4_TRACK * math.ceil((block.height - M4_WIDTH) / M4_TRACK) + M4_WIDTH
            y = lower + M4_WIDTH  # up to here and on to M4_WIDE_SPACE there may be supply lines
        lines, inputs = {}, [n for n in block.pins if n.startswith(("addr_in", "we_in", "ce_in"))]
        first_upper = len(inputs) - 2 - (number.bit_length() - 1)
        picking = ("ce_in", *(f"addr_in[{i}]" for i in range(first_upper, len(inputs) - 2))) if number > 2 else ()
        lower_only, both, upper_only = masks or ([], [], [])
        for net in (*lower_only, *both, *sorted(inputs, reverse=True), *upper_only):
            y += 2 * M4_TRACK if lines else M4_TRACK  # no pins on neighbouring tracks, see logic.macro_pins
            bottom = y
            if net in picking:
                y += M4_TRACK
            lines[net] = bottom, y + M4_WIDTH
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


def _wires(line: tuple[float, float]) -> list[tuple[float, float]]:
    """The M4 of an input: one wire, or two on neighbouring tracks."""
    y0, y1 = line
    return [(y0, y0 + M4_WIDTH), (y1 - M4_WIDTH, y1)] if y1 - y0 == M4_TRACK + M4_WIDTH else [line]


def _assemble(layout: kdb.Layout, name: str, words: int, bits: int, blocks: dict[str, MacroLayout],
              kinds: dict[str, tuple[Seat, Bank | None]], count: int, number: int, mask: int | None) -> Assembly:
    halves = count if number > 1 else count // ABREAST[count]
    sizes = next(iter(blocks.values())), halves, CLK_WIDTH[number * count], number
    channel = _Channel.make(*sizes)
    arrays = _place(blocks, kinds, count, number, bits, channel, mask)
    if mask and mask > 1:
        lower, upper = ({a.net(n) for a in arrays if a.lower == half for n in a.block.pins if n.startswith("w_mask")}
                        for half in (True, False))
        channel = _Channel.make(*sizes, tuple(map(sorted, (lower - upper, lower & upper, upper - lower))))
        arrays = _place(blocks, kinds, count, number, bits, channel, mask)
    width = max(a.rect((0, 0, a.block.width, 0))[2] for a in arrays)
    height = channel.upper + arrays[0].block.height
    c = Canvas(layout, name)
    for a in arrays:
        c.cell.insert(kdb.CellInstArray(a.block.cell.cell_index(), a.trans()))
        _copy_labels(c, a)
    pins, shared = (_wire_banks if arrays[0].bank else _wire_bits)(c, arrays, width)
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
    return Assembly(c.cell, words, bits, width, height, tuple(arrays), pins, {**shared, **more[1]}, mask)


def _copy_labels(c: Canvas, a: Placed) -> None:
    """LVS reads the labels of the top cell only. Of the macro's own signals just the pins get one, because a net with
    a label at both ends could be open in between."""
    for metal in ("m1", "m2", "m3", "m4"):
        texts = a.block.cell.shapes(c.layout.layer(tech.LAYERS[metal][0], tech.LABEL_DATATYPE))
        for s in texts.each(kdb.Shapes.STexts):
            net, x, y = a.net(s.text_string), s.text_pos.x / dbu(1), s.text_pos.y / dbu(1)
            if s.text_string in SUPPLIES or net.startswith(a.prefix):
                c.label(metal, *a.rect((x, y, x, y))[:2], net)


def _place(blocks: dict[str, MacroLayout], kinds: dict[str, tuple[Seat, Bank | None]], count: int, number: int,
           bits: int, channel: _Channel, mask: int | None) -> list[Placed]:
    """All arrays, from the lower left. Bits count up along the left edge of the macro, then along the right one."""
    if number > 1:
        columns = list(kinds)
    else:
        columns = ["edge"] * 2 if ABREAST[count] == 2 else ["crossed", "inner", "inner", "crossed"]
    out, shares = [], []  # an array's share of every word, by number. All banks have the same ones
    for k in range(count * number):
        half, column = divmod(k, len(columns))
        block, (seat, bank) = blocks[columns[column]], kinds[columns[column]]
        left, lower = not bank and column < len(columns) / 2, bool(channel.lower) and half == 0
        x = (block.width + GAP) * column + block.width * left
        out.append(Placed(block, f"a{k}_", seat, x, channel.lower if lower else channel.upper, left, lower, (), mask,
                          bank))
        shares.append(half if bank else k)
    each, together = out[0].block.bits, out[0].block.mask or 1
    spare = (count * each - bits) // together  # at most one per share, or one mask bit's
    signal = "wd_in" if number > 1 else "rd_out"
    at = {(share, i): (not a.left, a.rect(a.block.pins[f"{signal}[{i}]"][0])[1])
          for share, a in zip(shares, out) for i in range(each - together * (share >= count - spare))}
    order = {b: n for n, b in enumerate(sorted(at, key=at.get))}
    return [replace(a, bits=tuple(order.get((share, i)) for i in range(each))) for share, a in zip(shares, out)]


Pins = dict[str, tuple[Rect, ...]]
Lengths = dict[str, dict[str, float]]


def _wire_bits(c: Canvas, arrays: list[Placed], width: float) -> tuple[Pins, Lengths]:
    """Every bit to the edge of the macro. The input of a spare one is tied to VSS."""
    pins, shared = {}, {}
    for a in arrays:
        for i, bit in enumerate(a.bits):
            for signal in CROSSING:
                if signal == "w_mask_in" and a.mask != 1:
                    continue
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


def _wire_banks(c: Canvas, arrays: list[Placed], width: float) -> tuple[Pins, Lengths]:
    """wd_in and the mask of every bit from the left edge to all banks, the lines from each bank to the last one, and
    rd_out from there. In each array these have pins on the same tracks."""
    pins, shared, reach = {}, {}, {}
    inputs = ("wd_in", "w_mask_in") if arrays[0].mask == 1 else ("wd_in",)
    for a in arrays:
        for name in (n for n in a.block.pins if n.partition("[")[0] in (*inputs, "rd_out", *LINES)):
            net, (x0, y0, x1, y1) = a.net(name), a.rect(a.block.pins[name][0])
            if net == "VSS":
                right = a.x + a.block.width
                c.rect("m4", x0, y0, right, y1)
                strap = max((s for s in a.block.plan.straps if s.net == "VSS"), key=lambda s: s.x)
                c.rect("v3", a.x + strap.x - strap.width / 2, y0, a.x + strap.x + strap.width / 2, y1)
            elif name.startswith("rd_out"):
                if not net.startswith(a.prefix):
                    pins[net] = ((width - PIN_LENGTH, y0, width, y1),)
            else:
                left = 0 if net.startswith(inputs) else min(x0, reach.get(net, (x0,))[0])
                reach[net] = left, y0, max(x1, reach.get(net, (0, 0, x1))[2]), y1
    for net, (x0, y0, x1, y1) in reach.items():
        c.rect("m4", x0, y0, x1, y1)
        shared[net] = {"m4": (x1 - x0) / 1000}
        if net.startswith(inputs):
            pins[net] = ((0, y0, PIN_LENGTH, y1),)
    return pins, shared


def _wire_inputs(c: Canvas, arrays: list[Placed], channel: _Channel) -> tuple[Pins, Lengths]:
    """One line on M4 per input, with M3 from there to every array. Opposite arrays have their pins at the same x."""
    drops: dict[str, dict[float, set[bool]]] = {}  # by net, middle of each M3 and in which halves, lower or not
    for a in arrays:
        for name in a.block.pins:
            net = a.net(name)
            if name in CLOCKS or net in channel.lines:
                x0, _, x1, _ = a.rect(a.block.pins[name][0])
                drops.setdefault(net, {}).setdefault((x0 + x1) / 2, set()).add(a.lower)
    pins, shared = {}, {}
    for net, xs in drops.items():
        y0, y1 = channel.lines[net]
        wires, length = _wires((y0, y1)), 0
        for x, halves in xs.items():
            bottom = channel.lower if True in halves else y0 - _END
            top = channel.upper if False in halves else y1 + _END
            c.rect("m3", x - 9, bottom, x + 9, top)
            for a, b in wires:
                c.rect("v3", x - 9, a, x + 9, b)
            length += top - bottom
        shared[net] = {"m3": length / 1000, "m4": len(wires) * max(xs) / 1000}
        start = 0.0
        # M3 near the pin that is not in the way of anything
        taken = [*(x for all_x in drops.values() for x in all_x),
                 *(a.rect((s.x, 0, s.x, 0))[0] for a in arrays for s in a.block.plan.straps)]
        joints = [x for x in range(4 * TRACK, 40 * TRACK, 2 * TRACK)
                  if all(abs(x - t) >= 1.5 * TRACK for t in taken)][:CLK_JOINTS]
        if len(wires) == 2:
            for x in joints:
                c.rect("m3", x - TRACK / 2, y0 - _END, x + TRACK / 2, y1 + _END)
                for a, b in wires:
                    c.rect("v3", x - TRACK / 2, a, x + TRACK / 2, b)
        if net == "clk":
            # M4 cannot change its width, so the pin is a wire of its own, and short M3 lines join the two
            top0, top1 = channel.clk_pin
            for x in joints:
                c.rect("m3", x - TRACK / 2, y0 - _END, x + TRACK / 2, top1 + _END)
                for a, b in ((y0, y1), (top0, top1)):
                    c.rect("v3", x - TRACK / 2, a, x + TRACK / 2, b)
            start = min(joints[0], *xs) - 2 * _PAST
            c.rect("m4", 0, top0, joints[-1] + 2 * _PAST, top1)
        for a, b in wires:
            c.rect("m4", start, a, max(xs) + _PAST, b)
        y0, y1 = channel.clk_pin if net == "clk" else wires[0]
        pins[net] = ((0, y0, PIN_LENGTH, y1),)
    return pins, shared


def _fill_gaps(c: Canvas, arrays: list[Placed], channel: _Channel, width: float) -> None:
    """Fins and gates between the arrays, and the supplies of both halves through the channel."""
    first = arrays[0].block
    plan, edge = first.plan, first.plan.cell_rows[0].y
    top = first.height + tech.FIN_W / 2  # the edge of an array is on a fin
    gaps = [a.rect((-GAP, edge, 0, top)) for a in arrays if a.x > 0]
    if channel.lower:
        gaps.append((0, channel.lower - edge, width, channel.upper + edge))
        lowest = min(s.y0 for s in plan.straps)
        for a in (a for a in arrays if a.lower):
            for s in (s for s in a.block.plan.straps if s.y0 == lowest):
                x0, y0, x1, _ = a.rect((s.x - s.width / 2, 0, s.x + s.width / 2, lowest))
                c.rect("m3", x0, y0, x1, channel.upper + lowest)
    fill(c, kdb.Region([kdb.Box(*map(dbu, r)) for r in gaps]), channel.upper + plan.origin[1])
