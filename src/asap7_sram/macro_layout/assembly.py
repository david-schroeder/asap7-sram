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
edge like the other inputs, because several arrays can need the same one. Every array has a register of its own for
them, and all arrays divide their bits among these in the same way, see `share`.

The inputs are not buffered. A buffer for clk would add its delay to every read, and to the hold time of wd_in.

More words than one array has go into 2 or 4 banks, see banks.py. A bank is one column of one to four arrays:

    +-------+-------+-------+-------+
    | array | cells | array | cells |    Nothing is mirrored left and right. All inputs come in at the left edge, wd_in
    |       |       |       |       |    and masks of a single bit on M4 lines across all banks. rd_out leaves at the
    +-------+-------+-------+-------+    right edge. A bank farther to the left gets clk earlier, but its data have a
    |            channel            |    longer way. These lines run on M4 as well, one per bank and bit, and end in the
    +-------+-------+-------+-------+    last bank.
    | array | cells | array | cells |    With 4 banks the inputs that pick the bank have two M4 lines side by side in
    |       |       |       |       |    the channel, because a gate more has to be through before clk rises.
    +-------+-------+-------+-------+

What does not fit into two rows of arrays gets a second channel above, with one or two rows more:

    +---+-------------------------------+
    |   |  arrays                       |    M3 lines at the left edge, the trunk, join the inputs of both channels.
    | t |------- second channel --------|    They are wide, because M3 of 18 nm has a high resistance, and the one for
    | r |  arrays                       |    clk is the widest. With four rows the pins of these inputs are half way
    | u +-------------------------------+    between the channels, so that clk gets to both at the same time. With three
    | n |  arrays                       |    rows they are at the first channel, which has more arrays.
    | k |------- first channel ---------|
    |   |  arrays                       |    Bits still leave at the edges, across the trunk on M4. More arrays side by
    +---+-------------------------------+    side would not do: M4 has no room for the bits of three arrays across a
                                             fourth, and clk would take up to 32 ps to the last one instead of 12.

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
from .logic import CLOCKS, PIN_LENGTH, Mask
from .openroad import TRACK
from .stdcells import SUPPLIES

MOST_COLUMNS = 72  # of one array. More make the wordline too slow, and the timing in control.py ends there
MOST_ROWS = 64, 128  # of one array: before a macro gets banks, and at all
LEAST_WORDS = 16  # the decoder needs 4 rows
MOST_HIGH = 2, 4  # rows of arrays: with one channel, and at all
ABREAST = {1: 1, 2: 2, 4: 2, 8: 4, 12: 4, 16: 4}  # how many arrays are side by side, by their number without banks
CLK_WIDTH = {2: 120, 4: 120, 6: 312, 8: 312, 12: 312, 16: 312}  # least width of the line for clk, by all arrays
GAP = CPP  # between arrays side by side, whose bitlines and other wires end at the edge
_PAST = 20  # M4 past the middle of an M3 that ends it
_PAST_WIDE = 11  # and past the edge of a via
_END = 5  # M3 past a via
CLK_JOINTS = 3  # M3 lines, 36 nm wide, from the pin for clk to its line, and between two lines of one input
# The M3 lines that join two channels: their width, that for clk, and the space between them. M3 of 18 nm has 13 times
# the resistance of 72 nm
TRUNK, CLK_TRUNK, TRUNK_SPACE = 72, 432, 36


class Turned:
    """What has its corner (0, 0) at x and y, maybe mirrored left and right, `left`, and upside down, `lower`."""

    def trans(self) -> kdb.Trans:
        # klayout mirrors about the x axis first, then rotates
        return kdb.Trans(2 if self.left else 0, self.left != self.lower, kdb.Vector(dbu(self.x), dbu(self.y)))

    def rect(self, r: Rect) -> Rect:
        """Where a rectangle of it is."""
        x0, y0, x1, y1 = r
        x0, x1 = (self.x - x1, self.x - x0) if self.left else (self.x + x0, self.x + x1)
        y0, y1 = (self.y - y1, self.y - y0) if self.lower else (self.y + y0, self.y + y1)
        return x0, y0, x1, y1


@dataclass(frozen=True)
class Placed(Turned):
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
    row: int = 0  # of the arrays, from the bottom of the macro. Rows 0 and 1 share a channel, and so do 2 and 3
    masks: tuple[int, ...] = ()  # which mask bit of the macro each of its shared mask registers has

    def net(self, name: str) -> str:
        """Name in the macro of one of the block's nets."""
        signal, _, index = name.rstrip("]").partition("[")
        if signal == "w_mask_in" and self.mask != 1:
            return f"w_mask_in[{self.masks[int(index)]}]"
        if signal in CROSSING:
            bit = self.bits[int(index)]
            return f"{signal}[{bit}]" if bit is not None else self.prefix + name if signal == "rd_out" else "VSS"
        if signal in LINES:  # also those of spare bits, whose gates in the last bank must not float
            return f"{'lower' if self.lower else 'upper'}{'' if self.row < 2 else 2}_{name}"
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
    clk_lines: tuple[float, ...] = ()  # y of the line for clk in every channel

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
        pin, line = self.pins["clk"][0][1], self.clk_lines[a.row // 2]
        x0, y0, x1, y1 = a.rect(a.block.pins["clk"][0])
        return ((x0 + x1) / 2 + abs(pin - line) + min(abs(y0 - line), abs(y1 - line))) / 1000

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


def share(groups: int, together: int, count: int) -> list[tuple[int, int]]:
    """How to divide groups of `together` bits, which have one mask bit each, over `count` equal arrays: for every mask
    register of an array the bits it gets, and how many arrays share a group there.

    Each array gets as many whole groups as go evenly. Those left over are shared by 2 arrays each, then by 3 or 4 and
    so on, or the last ones stay whole and some arrays have a spare group. Of all these ways the one with the fewest
    bits per array counts, then the one with the fewest registers. For example 6 groups of 11 bits in 4 arrays are one
    whole group and half of another in each, or 17 bits."""
    ways, done, left = [], [], groups
    for arrays in (n for n in range(1, count + 1) if count % n == 0):
        part, places = (-(-together // arrays), arrays), count // arrays
        ways.append(done + [part] * -(-left // places))
        done = done + [part] * (left // places)
        left %= places
    return min(ways, key=lambda way: (sum(part for part, _ in way), len(way)))


def _check(words: int, bits: int, mask: int | None) -> None:
    """Raise ValueError for what no macro of any size can have."""
    if words < LEAST_WORDS or words & (words - 1) or bits < 1:
        raise ValueError(f"no macro has {words} words of {bits} bits. The number of words has to be a power of two, "
                         f"and at least {LEAST_WORDS}")
    if mask is not None and (mask < 1 or bits % mask):
        raise ValueError(f"{bits} bits cannot share mask bits by {mask}")


def split(words: int, bits: int, mask: int | None = None) -> tuple[int, int]:
    """How many banks a macro needs, and how many arrays each of them has. Banks are faster than taller arrays, which
    are only for what does not fit into banks otherwise. A second channel is only for what does not fit without."""
    _check(words, bits, mask)
    for high in MOST_HIGH:
        for rows in MOST_ROWS:
            number = 1
            while words > MUX * rows * number:
                number *= 2
            if number > banks.MOST:
                continue
            for count in (n for n in ABREAST if n // ABREAST[n] <= high) if number == 1 else range(1, high + 1):
                if MUX * sum(part for part, _ in share(bits // (mask or 1), mask or 1, count)) <= MOST_COLUMNS:
                    return number, count
    (_, rows), (*_, most), each = MOST_ROWS, ABREAST, MOST_COLUMNS // MUX
    masked = f" with a mask bit for every {mask}" if mask else ""
    raise ValueError(f"no macro has {words} words of {bits} bits{masked}. "
                     f"Up to {MUX * rows} words can have {most * each} bits, and up to {MUX * rows * banks.MOST} words "
                     f"{MOST_HIGH[-1] * each}, or a few less with some write masks")


def build(layout: kdb.Layout, bitcell: type[Bitcell], words: int, bits: int, timing: Timing | None = None,
          folder: Path | None = None, lvt: bool = True, count: int | None = None, number: int = 1,
          mask: int | None = None) -> MacroLayout | Assembly:
    """A macro of any size, out of `number` banks of `count` arrays, or without a count as `split` says. If the arrays
    have more bits than asked for, some leave out a few. `mask` is how many bits share a bit of the write mask, or None
    without one. `timing` is by default what the size of the arrays needs."""
    if folder is None:
        with tempfile.TemporaryDirectory() as tmp:
            return build(layout, bitcell, words, bits, timing, Path(tmp), lvt, count, number, mask)
    _check(words, bits, mask)
    if count is None:
        number, count = split(words, bits, mask)
    if count not in (range(1, MOST_HIGH[-1] + 1) if number in (2, 4) else ABREAST if number == 1 else ()):
        raise ValueError(f"there is no floorplan for {number} banks of {count} arrays")
    pattern = share(bits // (mask or 1), mask or 1, count)
    each = sum(part for part, _ in pattern)
    rows, cols = words // MUX // number, MUX * each
    timing = timing or default_timing(rows, cols)
    name = macro_name(words, bits, mask, lvt)
    if number > 1:
        kinds = {f"bank{k}": (Seat.EDGE, Bank(k, number)) for k in range(number)}
    elif count == 1:
        return build_array(layout, bitcell, rows, cols, timing, name, folder, lvt, mask=mask)
    else:
        kinds = {s.name.lower(): (s, None)
                 for s in ((Seat.EDGE,) if ABREAST[count] == 2 else (Seat.CROSSED, Seat.INNER))}

    registers: Mask = mask
    if mask and mask > 1:
        registers = tuple(part for part, _ in pattern)
        if len({*registers}) == 1 < registers[0]:
            registers = registers[0]
    blocks: dict[str, MacroLayout] = {}
    while len(blocks) < len(kinds) or len({b.bottom_rows for b in blocks.values()}) > 1:  # all have to be as tall
        least = max((b.bottom_rows for b in blocks.values()), default=1)
        kind = next(k for k in kinds if k not in blocks or blocks[k].bottom_rows < least)
        if kind in blocks:
            layout.delete_cell(blocks[kind].cell.cell_index())
        seat, bank = kinds[kind]
        blocks[kind] = build_array(layout, bitcell, rows, cols, timing, f"{name}_{kind}", folder / kind, lvt, seat,
                                   least, registers, bank)
    return _assemble(layout, name, words, bits, blocks, kinds, count, number, mask, pattern)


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
    """The wires between two rows of arrays, or below a single one."""
    lower: float | None  # y of the lower arrays' corner (0, 0), if there are any
    upper: float  # y of the upper arrays'
    lines: dict[str, tuple[float, float]]  # y0, y1 of every input's M4, see _wires
    clk_pin: tuple[float, float]  # y0, y1

    @classmethod
    def make(cls, block: MacroLayout, halves: int, clk_width: float, number: int = 1,
             masks: tuple[list[str], ...] = ()) -> "_Channel":
        """`masks` are the shared mask bits: those of the lower arrays only, of both halves, and of the upper ones
        only. In this order the M3 lines of two that go to the same x in opposite arrays do not meet."""
        y, lower = 0.0, None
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

    def up(self, dy: float) -> "_Channel":
        """The same farther up."""
        (a, b), lines = self.clk_pin, {net: (y0 + dy, y1 + dy) for net, (y0, y1) in self.lines.items()}
        return _Channel(None if self.lower is None else self.lower + dy, self.upper + dy, lines, (a + dy, b + dy))


@dataclass(frozen=True)
class _Stack:
    """All channels, and the lines at the left edge that join two of them."""
    channels: tuple[_Channel, ...]
    trunk: dict[str, tuple[float, float]]  # x0, x1 of the M3 of every input that both channels have
    pins: dict[str, tuple[float, float]]  # y0, y1 of the M4 on which these inputs come in
    left: float  # x where the arrays start

    @classmethod
    def make(cls, block: MacroLayout, high: int, clk_width: float, number: int, masks: list[set[str]]) -> "_Stack":
        """`masks` are the shared mask bits that each of the `high` rows of arrays needs."""
        channels = []
        for row in range(0, high, 2):
            lower, upper = masks[row:row + 2] if row + 1 < high else (set(), masks[row])
            order = tuple(map(sorted, (lower - upper, lower & upper, upper - lower)))
            channels.append(_Channel.make(block, min(high - row, 2), clk_width, number, order))
        if len(channels) == 1:
            return cls(tuple(channels), {}, {}, 0.0)
        first, second = channels
        # Inputs that have two lines are the most urgent ones, and come right after clk
        nets = sorted((n for n in first.lines if n in second.lines),
                      key=lambda n: (n != "clk", len(_wires(first.lines[n])) == 1))
        trunk, x = {}, TRUNK_SPACE
        for net in nets:
            trunk[net] = x, x + (CLK_TRUNK if net == "clk" else TRUNK)
            x = trunk[net][1] + TRUNK_SPACE
        top = first.upper + block.height
        if second.lower is None:  # the first channel has more arrays, so the pins are there
            pins = {net: first.clk_pin if net == "clk" else _wires(first.lines[net])[0] for net in nets}
            end = top + M4_WIDE_SPACE - M4_TRACK
        else:  # half way between both, with as much space to the supplies as in a channel
            y = M4_TRACK * math.ceil((top + M4_WIDE_SPACE) / M4_TRACK)
            pins = {net: (y + 2 * M4_TRACK * i, y + 2 * M4_TRACK * i + M4_WIDTH) for i, net in enumerate(nets)}
            end = pins[nets[-1]][1] + M4_WIDE_SPACE
        dy = M4_TRACK * math.ceil(end / M4_TRACK)
        while (second.upper + dy - first.upper) % tech.FIN_PITCH:
            dy += M4_TRACK
        return cls((first, second.up(dy)), trunk, pins, CPP * math.ceil(x / CPP))


def _wires(line: tuple[float, float]) -> list[tuple[float, float]]:
    """The M4 of an input: one wire, or two on neighbouring tracks."""
    y0, y1 = line
    return [(y0, y0 + M4_WIDTH), (y1 - M4_WIDTH, y1)] if y1 - y0 == M4_TRACK + M4_WIDTH else [line]


def _assemble(layout: kdb.Layout, name: str, words: int, bits: int, blocks: dict[str, MacroLayout],
              kinds: dict[str, tuple[Seat, Bank | None]], count: int, number: int, mask: int | None,
              pattern: list[tuple[int, int]]) -> Assembly:
    high = count if number > 1 else count // ABREAST[count]

    def arrange(masks: list[set[str]]) -> tuple[_Stack, list[Placed]]:
        stack = _Stack.make(next(iter(blocks.values())), high, CLK_WIDTH[number * count], number, masks)
        return stack, _number(_place(blocks, kinds, high, stack, mask), pattern, bits, mask)

    stack, arrays = arrange([set()] * high)
    if mask and mask > 1:
        stack, arrays = arrange([{f"w_mask_in[{m}]" for a in arrays if a.row == row for m in a.masks}
                                 for row in range(high)])
    width = max(a.rect((0, 0, a.block.width, 0))[2] for a in arrays)
    height = stack.channels[-1].upper + arrays[0].block.height
    c = Canvas(layout, name)
    for a in arrays:
        c.cell.insert(kdb.CellInstArray(a.block.cell.cell_index(), a.trans()))
        _copy_labels(c, a)
    pins, shared = (_wire_banks if arrays[0].bank else _wire_bits)(c, arrays, width)
    more = _wire_inputs(c, arrays, stack)
    pins |= more[0]
    for net, ((x0, y0, x1, y1),) in pins.items():
        c.label("m4", (x0 + x1) / 2, (y0 + y1) / 2, net)
    for net in SUPPLIES:
        straps = {a.rect(r)[1::2] for a in arrays for r in a.block.pins[net]}
        pins[net] = tuple((0, y0, width, y1) for y0, y1 in sorted(straps))
        for rect in pins[net]:
            c.rect("m4", *rect)
    _join_supplies(c, arrays)
    _fill_gaps(c, arrays, stack, width)
    c.rect("boundary", 0, 0, width, height)
    clk = tuple(channel.lines["clk"][0] for channel in stack.channels) if stack.trunk else (pins["clk"][0][1],)
    return Assembly(c.cell, words, bits, width, height, tuple(arrays), pins, {**shared, **more[1]}, mask, clk)


def _copy_labels(c: Canvas, a: Placed) -> None:
    """LVS reads the labels of the top cell only. Of the macro's own signals just the pins get one, because a net with
    a label at both ends could be open in between."""
    for metal in ("m1", "m2", "m3", "m4"):
        texts = a.block.cell.shapes(c.layout.layer(tech.LAYERS[metal][0], tech.LABEL_DATATYPE))
        for s in texts.each(kdb.Shapes.STexts):
            net, x, y = a.net(s.text_string), s.text_pos.x / dbu(1), s.text_pos.y / dbu(1)
            if s.text_string in SUPPLIES or net.startswith(a.prefix):
                c.label(metal, *a.rect((x, y, x, y))[:2], net)


def _place(blocks: dict[str, MacroLayout], kinds: dict[str, tuple[Seat, Bank | None]], high: int, stack: _Stack,
           mask: int | None) -> list[Placed]:
    """All arrays, row by row from the lower left, without their bits."""
    if next(iter(kinds.values()))[1]:
        columns = list(kinds)
    else:
        columns = ["edge"] * 2 if "edge" in kinds else ["crossed", "inner", "inner", "crossed"]
    out = []
    for row in range(high):
        channel, lower = stack.channels[row // 2], row % 2 == 0 and row + 1 < high
        for column, kind in enumerate(columns):
            block, (seat, bank) = blocks[kind], kinds[kind]
            left = not bank and column < len(columns) / 2
            x = stack.left + (block.width + GAP) * column + block.width * left
            y = channel.lower if lower else channel.upper
            out.append(Placed(block, f"a{len(out)}_", seat, x, y, left, lower, (), mask, bank, row))
    return out


def _number(arrays: list[Placed], pattern: list[tuple[int, int]], bits: int, mask: int | None) -> list[Placed]:
    """The arrays with the bits of the macro that they have. `pattern` comes from `share`. Groups of bits with the same
    mask bit, or single bits, count up along the left edge of the macro, then along the right one."""
    first = [a for a in arrays if not a.bank or a.bank.index == 0]  # all banks have the same ones
    signal, together = "wd_in" if first[0].bank else "rd_out", mask or 1

    def at(place: tuple[int, int]) -> tuple[bool, float]:
        a = first[place[0]]
        return not a.left, a.rect(a.block.pins[f"{signal}[{place[1]}]"][0])[1]

    # Arrays that share a group are neighbours, so few channels need its mask bit
    along, places, register_of, start = sorted(range(len(first)), key=lambda k: at((k, 0))), [], {}, 0
    for register, (part, sharing) in enumerate(pattern):
        order = along if sharing > 1 else range(len(first))
        for k in range(0, len(first), sharing):
            register_of |= {(j, register): len(places) for j in order[k:k + sharing]}
            places.append(sorted(((j, i) for j in order[k:k + sharing] for i in range(start, start + part)), key=at))
        start += part
    used = places[:bits // together]
    number = {k: n for n, k in enumerate(sorted(range(len(used)), key=lambda k: at(used[k][0])))}
    bit = {place: number[k] * together + i for k, group in enumerate(used) for i, place in enumerate(group[:together])}
    # A register without any bits gets the mask bit of the one before, because nothing may float
    masks = {key: number[min(k, len(used) - 1)] for key, k in register_of.items()} if together > 1 else {}
    out = []
    for k, a in enumerate(arrays):
        k = a.row if a.bank else k
        out.append(replace(a, bits=tuple(bit.get((k, i)) for i in range(start)),
                           masks=tuple(masks[k, r] for r in range(len(pattern)) if masks)))
    return out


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
                x0, y0, x1, y1 = a.rect(pin)
                pins[net] = ((0, y0, PIN_LENGTH, y1) if a.left else (width - PIN_LENGTH, y0, width, y1),)
                if across := x0 if a.left else width - x1:  # another array, or the trunk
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


def _wire_inputs(c: Canvas, arrays: list[Placed], stack: _Stack) -> tuple[Pins, Lengths]:
    """One line on M4 per input in every channel, with M3 from there to every array. Opposite arrays have their pins at
    the same x. With two channels M3 at the left edge joins the lines of the same input."""
    pins, shared = {}, {}
    for k, channel in enumerate(stack.channels):
        drops: dict[str, dict[float, set[bool]]] = {}  # by net, middle of each M3 and in which halves, lower or not
        for a in (a for a in arrays if a.row // 2 == k):
            for name in a.block.pins:
                net = a.net(name)
                if name in CLOCKS or net in channel.lines:
                    x0, _, x1, _ = a.rect(a.block.pins[name][0])
                    drops.setdefault(net, {}).setdefault((x0 + x1) / 2, set()).add(a.lower)
        # M3 near the pins that is not in the way of anything
        taken = [*(x for xs in drops.values() for x in xs),
                 *(a.rect((s.x, 0, s.x, 0))[0] for a in arrays for s in a.block.plan.straps)]
        joints = [x for x in range(4 * TRACK, 40 * TRACK, 2 * TRACK)
                  if all(abs(x - t) >= 1.5 * TRACK for t in taken)][:CLK_JOINTS]
        for net, xs in drops.items():
            y0, y1 = channel.lines[net]
            wires, length, start = _wires((y0, y1)), 0, 0.0
            for x, halves in xs.items():
                bottom = channel.lower if True in halves else y0 - _END
                top = channel.upper if False in halves else y1 + _END
                c.rect("m3", x - 9, bottom, x + 9, top)
                for a, b in wires:
                    c.rect("v3", x - 9, a, x + 9, b)
                length += top - bottom
            if net in stack.trunk:
                start = stack.trunk[net][0] - _PAST_WIDE
            elif net == "clk":
                # M4 cannot change its width, so the pin is a wire of its own, and short M3 lines join the two
                _join(c, joints, [(y0, y1), channel.clk_pin])
                start = min(joints[0], *xs) - 2 * _PAST
                c.rect("m4", 0, channel.clk_pin[0], joints[-1] + 2 * _PAST, channel.clk_pin[1])
            elif len(wires) == 2:
                _join(c, joints, wires)
            for a, b in wires:
                c.rect("m4", start, a, max(xs) + _PAST, b)
            if net not in stack.trunk:
                y0, y1 = channel.clk_pin if net == "clk" else wires[0]
                pins[net] = ((0, y0, PIN_LENGTH, y1),)
            um = shared.setdefault(net, {"m3": 0, "m4": 0})
            um["m3"] += length / 1000
            um["m4"] += len(wires) * (max(xs) - start) / 1000

    for net, (x0, x1) in stack.trunk.items():
        pin = stack.pins[net]
        wires = sorted({pin, *(w for channel in stack.channels for w in _wires(channel.lines[net]))})
        c.rect("m3", x0, wires[0][0] - _END, x1, wires[-1][1] + _END)
        for y0, y1 in wires:
            for x in range(x0, x1, 2 * TRACK):
                c.rect("v3", x, y0, x + TRACK, y1)
        c.rect("m4", 0, pin[0], x1 + _PAST_WIDE, pin[1])
        pins[net] = ((0, pin[0], PIN_LENGTH, pin[1]),)
        shared[net]["m3"] += (wires[-1][1] - wires[0][0]) / 1000
        shared[net]["m4"] += x1 / 1000
    return pins, shared


def _join(c: Canvas, joints: list[int], wires: list[tuple[float, float]]) -> None:
    """M3 at every x of `joints` between two wires on M4, given as (y0, y1)."""
    for x in joints:
        c.rect("m3", x - TRACK / 2, wires[0][0] - _END, x + TRACK / 2, wires[-1][1] + _END)
        for y0, y1 in wires:
            c.rect("v3", x - TRACK / 2, y0, x + TRACK / 2, y1)


def _join_supplies(c: Canvas, arrays: list[Placed]) -> None:
    """The M3 straps of every array go on to those of the array above it."""
    for a in arrays:
        above = next((b for b in arrays if b.row == a.row + 1 and b.x == a.x), None)
        plan = a.block.plan
        lowest = min(s.y0 for s in plan.straps)
        for s in plan.straps if above else ():
            if s.y0 == lowest and (a.lower or s.y1 == plan.height):
                span = s.x - s.width / 2, lowest, s.x + s.width / 2, plan.height
                x0, _, x1, y0 = a.rect(span)
                c.rect("m3", x0, y0, x1, above.rect(span)[1])


def open_top(block: MacroLayout) -> kdb.Region:
    """Where an array has neither fins nor gates below its upper edge."""
    drawn = kdb.RecursiveShapeIterator(block.cell.layout(), block.cell,
                                       block.cell.layout().layer(*tech.LAYERS["boundary"]))
    drawn.min_depth = 1  # without the outline of the array itself
    top = kdb.Box(0, dbu(block.plan.cell_rows[-1].y), dbu(block.width), dbu(block.height))
    return kdb.Region(top) - kdb.Region(drawn)


def _fill_gaps(c: Canvas, arrays: list[Placed], stack: _Stack, width: float) -> None:
    """Fins and gates in the channels, between two of them, and beside the arrays."""
    first = arrays[0].block
    edge, top = first.plan.cell_rows[0].y, first.height + tech.FIN_W / 2  # the edge of an array is on a fin

    def region(rects) -> kdb.Region:
        return kdb.Region([kdb.Box(*map(dbu, r)) for r in rects])

    drawn = [a.rect((0, edge, a.block.width, top)) for a in arrays]
    gaps = region((0, y0, width, y1) for _, y0, _, y1 in drawn) - region(drawn)
    gaps += region((0, ch.lower - edge, width, ch.upper + edge) for ch in stack.channels if ch.lower is not None)
    if len(stack.channels) > 1:
        below, above = stack.channels
        gaps += region([(0, below.upper + first.height, width,
                         above.upper + edge if above.lower is None else above.lower - first.height)])
        # The cells and the column blocks end a little below the upper edge of an array
        empty = {a.block.cell.cell_index(): open_top(a.block) for a in arrays}
        for a in (a for a in arrays if a.row == 1 or a.row == 2 and a.lower):
            gaps += empty[a.block.cell.cell_index()].transformed(a.trans())
    fill(c, gaps.merged(), stack.channels[-1].upper + first.plan.origin[1])
