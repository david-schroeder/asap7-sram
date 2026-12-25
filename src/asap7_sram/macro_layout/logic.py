"""The standard cells of a macro as one netlist, and their places next to the data path."""
import itertools
import math
import re
from collections.abc import Iterator
from dataclasses import dataclass, replace

import klayout.db as kdb

from .. import banks, tech
from ..banks import Bank
from ..cells import load_block
from ..circuits import MUX
from ..control import Netlist, Timing, bit_slice, control, mask_slice
from ..geom import dbu
from ..macro import COLUMN_BLOCKS
from ..pex.wires import HOOKED
from ..verify.lvs import Mos
from ..views import M4_TRACK
from . import stdcells
from .floorplan import BIT, CPP, LINES, ROW, TAP, Floorplan, Rect, Seat
from .openroad import M3_OFFSET, TRACK, Net, Site, Wire

PIN_LENGTH = 84  # nm of M4 at the edge of the macro
# nm from the end of a line in the last bank to the edge. rd_out may have the same track, and needs M4 as far as to the
# left of the two supply straps there, where it can go down
END = 240
PIN_BELOW = 60  # nm of M3 at the lower edge of an array that is part of a larger macro
CLOCKS = {"clk": "clk", "clk_bits": "clk"}  # pins of such an array. The bit slices get a way of their own for clk
CONTACT = 45  # nm that the data path's lines are continued into the cell rows
# Lines over all columns that a read waits for, by the row that their drivers get, from the top. The placer would put
# these up to 8 um away, where there is room, and that much of 18 nm wide wire costs more than the gates before it.
URGENT = ("PCHB", "SAE", "SPCB"), ("YB0", "YB1", "YB2", "YB3")
# Of these, the lines in HOOKED go on down to the driver on their wide M3. This is the block it is in and its middle
# there. PCHB has 60 fF, and through a single via and 18 nm wide wires it would be off 20 ps later.
STRAPS = {"PCHB": ("precharge", 99), "SAE": ("sense_amp", 27)}
HOOK_VIAS = 6  # V1 on each of the two bars of the driver's output
# How many bits share a bit of the write mask, or in a larger macro how many bits each mask register of an array has.
# None is no mask. With 1 every bit has a register beside its other one, but (1,) is a shared mask bit of which this
# array has one bit of data
Mask = int | tuple[int, ...] | None
STAGGER = 100  # nm between the ends of M4 lines on neighbouring tracks, more than the 48 of the router's rule
LANDING = 40  # nm from the cell rows to the control lines' ends. M1 needs 25 from rail to line and 5 past a via.


@dataclass(frozen=True)
class Part:
    """One copy of a netlist of standard cells."""
    prefix: str  # of its cells and internal nets
    netlist: Netlist
    names: dict[str, str]  # its pins that have another name in the macro

    def net(self, name: str) -> str:
        if name in self.netlist.pins or name in stdcells.SUPPLIES:
            return self.names.get(name, name)
        return self.prefix + name

    def cells(self) -> dict[str, str]:
        return {self.prefix + g.name: g.cell for g in self.netlist.gates}

    def thresholds(self) -> dict[str, str]:
        return {self.prefix + g.name: g.vt for g in self.netlist.gates}

    def ends(self) -> Iterator[tuple[str, str, str]]:
        """(net, cell instance, pin) for every pin of every cell."""
        for g in self.netlist.gates:
            for pin, net in g.nets.items():
                yield self.net(net), self.prefix + g.name, pin.upper()

    def devices(self) -> list[Mos]:
        """All transistors with the nets of the macro."""
        return [Mos(m.model, self.net(m.d), self.net(m.g), self.net(m.s), m.nfin) for m in self.netlist.devices()]


def shared_masks(mask: Mask, bits: int) -> list[tuple[int, int]]:
    """(first bit, number of bits) of every mask register that has more to do than for one bit of data."""
    if not mask or mask == 1:
        return []
    sizes = mask if isinstance(mask, tuple) else (mask,) * (bits // mask)
    return list(zip(itertools.accumulate(sizes, initial=0), sizes))


def parts(rows: int, bits: int, timing: Timing = Timing(), lvt: bool = True, mask: Mask = None,
          bank: Bank | None = None) -> list[Part]:
    """The control logic, then the bit slices, then the registers for shared mask bits. The names are those of the data
    path and of the macro's pins."""
    n = (banks.control_logic(rows, bank, timing, lvt, MUX * bits) if bank else
         control(rows, timing, lvt, MUX * bits))
    one = banks.bit_slice(bank, lvt, mask == 1) if bank else bit_slice(lvt, mask == 1)
    names = {"ce": "ce_in", "we": "we_in"}
    names |= {p: f"addr_in[{p[4:]}]" for p in n.pins if re.fullmatch(r"addr\d+", p)}
    outside = {"wd": "wd_in", "rd": "rd_out", "mask": "w_mask_in"}
    return [Part("ctl_", n, names),
            *(Part(f"bit{i}_", one, {**{p: f"{s}[{i}]" for p, s in outside.items()},
                                     **{p: f"{p}{i}" for p in ("D", "RDL", "RDLB", "WM")},
                                     **{p: f"{p}[{i}]" for p in one.pins if p.startswith("line")}})
              for i in range(bits)),
            *(Part(f"mask{i}_", mask_slice(size), {"mask": f"w_mask_in[{i}]", "WM": f"WM{first}"})
              for i, (first, size) in enumerate(shared_masks(mask, bits)))]


def line_net(line: str, mask: Mask) -> str:
    """The net that a line of the data path belongs to. Bits that share a mask bit have one for all their WM."""
    if mask and line.startswith("WM"):
        bit = int(line[2:])
        if isinstance(mask, tuple):
            return f"WM{max(first for first, _ in shared_masks(mask, sum(mask)) if first <= bit)}"
        return f"WM{bit // mask * mask}"
    return line


def pin_names(all_parts: list[Part]) -> list[str]:
    """Signal pins of the macro. FakeRAM's names, but from the lower end of the macro up. An array of a bank also has
    the lines between the banks."""
    control, *others = all_parts
    n = sum(p.startswith("addr") for p in control.netlist.pins)
    return [*(f"addr_in[{i}]" for i in range(n)), "we_in", "ce_in", "clk",
            *(p.net(pin) for p in others for pin in ("wd", "rd", "mask", *LINES) if pin in p.netlist.pins)]


def _beside(all_parts: list[Part], seat: Seat | None) -> list[str]:
    """The pins at the right edge next to their cells, and all others on lines that cross an array. In a larger macro
    shared mask bits come from below, as two arrays can have bits with the same one."""
    shared = seat and any(p.netlist.name == "mask_slice" for p in all_parts)
    signals = ("wd_in", "rd_out", *LINES, *(() if shared else ("w_mask_in",)))
    return [n for n in pin_names(all_parts) if n.startswith(signals)]


def connect(all_parts: list[Part], seat: Seat | None = None) -> dict[str, Net]:
    nets: dict[str, Net] = {}
    for part in all_parts:
        for net, cell, pin in part.ends():
            if seat and net == "clk" and part is not all_parts[0]:
                net = "clk_bits"
            nets.setdefault(net, Net()).ends.append((cell, pin))
    return nets


def lines(datapath: kdb.Cell, plan: Floorplan, nets: dict[str, Net],
          mask: Mask = None) -> dict[str, tuple[str, Rect]]:
    """How far the lines that leave the data path are continued, as metal and rectangle. The control lines go on
    down into the gap below the column blocks, the address and sense lines to the right into the cell rows. Those in
    HOOKED are not among them."""
    ly, nm, out = datapath.layout(), dbu(1), {}
    dx, dy = plan.origin
    for metal in ("m1", "m2", "m3", "m4"):  # with 128 rows XA is on M4
        shapes = kdb.Region(datapath.begin_shapes_rec(ly.layer(*tech.LAYERS[metal]))).merged()
        for s in datapath.shapes(ly.layer(tech.LAYERS[metal][0], tech.LABEL_DATATYPE)).each(kdb.Shapes.STexts):
            if line_net(s.text_string, mask) not in nets or s.text_string in HOOKED:
                continue
            at = kdb.Region(kdb.Box(s.text_pos.x - 1, s.text_pos.y - 1, s.text_pos.x + 1, s.text_pos.y + 1))
            box = shapes.interacting(at).bbox()
            x0, y0 = box.left / nm + dx, box.bottom / nm + dy
            x1, y1 = box.right / nm + dx, box.top / nm + dy
            if metal in ("m2", "m4"):
                edge = plan.corner if x1 <= plan.corner else plan.right
                # The router takes this end for a real one, and those on neighbouring tracks for too close
                inside = STAGGER * (round(y0 / M4_TRACK) % 2) if metal == "m4" else 0
                out[s.text_string] = metal, (x1 - inside, y0, edge + CONTACT, y1)
            else:
                out[s.text_string] = metal, (x0, plan.gap()[1] + LANDING, x1, y0)
    return out


def _spread(points: list[tuple[float, float]]) -> float:
    xs, ys = zip(*points)
    return max(xs) - min(xs) + max(ys) - min(ys)


def _point(plan: Floorplan, cell: str, pin: str, site: Site) -> tuple[float, float]:
    c, row = stdcells.cell(cell), plan.cell_rows[site.row]
    x, y = c.point(pin)
    return site.x + (c.width - x if site.mirrored else x), row.y + (ROW - y if row.flipped else y)


def place_bits(plan: Floorplan, all_parts: list[Part], nets: dict[str, Net]) -> dict[str, Site]:
    """Every bit slice in neighbouring rows next to its sense lines, with the shortest wires. Mask registers get rows
    that the bits have left. In a bank these are enough for one or two, and the others get no place here, so that they
    come below with the control logic."""
    free = {k for k, r in enumerate(plan.cell_rows) if r.x0 == plan.right}
    sites: dict[str, Site] = {}
    for part in all_parts[1:]:
        bit = _place_bit(plan, part, nets, free)
        free -= {s.row for s in bit.values()}
        sites |= bit
    return sites


def _place_bit(plan: Floorplan, part: Part, nets: dict[str, Net], free: set[int]) -> dict[str, Site]:
    """Empty for a mask register without room."""
    cells = part.cells()
    width = {n: stdcells.cell(c).width for n, c in cells.items()}
    room = plan.width - plan.right - TAP
    lines: list[list[str]] = []  # cells of each row, the widest first
    for n in sorted(cells, key=lambda n: (-width[n], n)):
        line = next((line for line in lines if sum(width[m] for m in line) + width[n] <= room), None)
        if line is None:
            lines.append(line := [])
        line.append(n)
    if max(map(len, lines)) > 6:
        raise ValueError("too many cells in one row of a bit slice to try all orders")

    ends: dict[str, list[tuple[str, str]]] = {}
    for net, cell, pin in part.ends():
        ends.setdefault(net, []).append((cell, pin))
    # The clock and the macro's pins can be reached from anywhere
    known = {n: [(r[0], (r[1] + r[3]) / 2) for _, r in nets[n].pins(n).values()] for n in ends if nets[n].pin}
    middle = sum(y for points in known.values() for _, y in points) / sum(map(len, known.values()))

    def cost(sites: dict[str, Site]) -> float:
        return sum(_spread(known.get(net, []) + [_point(plan, cells[c], p, sites[c]) for c, p in e if c in sites])
                   for net, e in ends.items() if net in known or any(c in sites for c, _ in e))

    def far(first: int, count: int = 1) -> float:
        return abs(plan.cell_rows[first].y + ROW * count / 2 - middle)

    if part.netlist.name == "mask_slice":  # wherever the bits have left a row
        if len(free) < len(lines):
            return {}
        choices = [sorted(sorted(free, key=far)[:len(lines)])]
    else:
        choices = [range(k, k + len(lines)) for k in sorted(free) if far(k, len(lines)) <= BIT / 4]
    best: tuple[float, dict[str, Site]] | None = None
    for rows in choices:
        if not free.issuperset(rows):
            continue
        for order in itertools.permutations(lines):
            sites: dict[str, Site] = {}
            for k, line in zip(rows, order):
                options = []
                for sequence in itertools.permutations(line):
                    x, option = plan.right + TAP, dict(sites)
                    for n in sequence:
                        option[n] = Site(k, x, False)
                        x += width[n]
                    for n in sequence:
                        option[n] = min((option[n], replace(option[n], mirrored=True)),
                                        key=lambda s: cost({**option, n: s}))
                    options.append((cost(option), option))
                sites = min(options, key=lambda o: o[0])[1]
            if best is None or cost(sites) < best[0]:
                best = cost(sites), sites
    if best is None:
        raise ValueError(f"no room for the cells of {part.prefix.strip('_')} next to its sense lines")
    return best[1]


def _strap(plan: Floorplan, net: str) -> tuple[float, float]:
    """x of both edges of the M3 line that a HOOKED net has in the data path."""
    (block, x), width = STRAPS[net], HOOKED[net]
    x += plan.corner + sum(load_block(b).DEPTH for b in itertools.takewhile(lambda b: b != block, COLUMN_BLOCKS))
    return x - width / 2, x + width / 2


def _bars(plan: Floorplan, cell: str, site: Site) -> tuple[float, float, list[float]]:
    """The two bars of M1 at the output of a large driver: x of both ends of what vias may cover, and y of the
    middles."""
    c, row = stdcells.cell(cell), plan.cell_rows[site.row]
    bars = [r for r in c.pins["Y"][1] if r[2] - r[0] > r[3] - r[1]]
    x0, x1 = max(r[0] for r in bars), min(r[2] for r in bars)
    if site.mirrored:
        x0, x1 = c.width - x1, c.width - x0
    y0, y1 = min(r[1] for r in bars), max(r[3] for r in bars)
    return site.x + x0, site.x + x1, [row.y + y0 + 9, row.y + y1 - 9]


def place_drivers(plan: Floorplan, all_parts: list[Part], nets: dict[str, Net]) -> dict[str, Site]:
    """The drivers of the URGENT lines in the rows right below these."""
    top = max(k for k, r in enumerate(plan.cell_rows) if r.x0 == plan.corner)
    control, sites = all_parts[0], {}
    for row, lines in zip(range(top, 0, -1), URGENT):
        wanted, free = [], plan.corner + TAP
        for g in control.netlist.gates:
            if (net := g.nets.get("Y")) in lines:
                x0, x1 = _strap(plan, net) if net in HOOKED else nets[net].pin[1][::2]
                wanted.append(((x0 + x1) / 2 - stdcells.cell(g.cell).point("Y")[0], control.prefix + g.name, g.cell))
        for x, name, kind in sorted(wanted):
            x = max(free, plan.corner + CPP * round((x - plan.corner) / CPP))
            # the first one is right of its line, so its output has to be on the left
            sites[name], free = Site(row, x, x == plan.corner + TAP), x + stdcells.cell(kind).width
        if free > plan.width:
            raise ValueError("no room for the drivers of the column circuits below them")
    return sites


def hook_up(datapath: kdb.Cell, plan: Floorplan, all_parts: list[Part], sites: dict[str, Site]) -> dict[str, Wire]:
    """The wires of the HOOKED nets: M3 from the data path down over the driver, and M2 across to its output."""
    ly, nm, out = datapath.layout(), dbu(1), {}
    m3 = kdb.Region(datapath.begin_shapes_rec(ly.layer(*tech.LAYERS["m3"]))).merged()
    for net in HOOKED:
        name, kind = next((all_parts[0].prefix + g.name, g.cell) for g in all_parts[0].netlist.gates
                          if g.nets.get("Y") == net)
        x0, x1 = _strap(plan, net)
        at = [dbu(v - o) for v, o in zip((x0, plan.origin[1], x1, plan.origin[1] + 1), 2 * plan.origin)]
        end = m3.interacting(kdb.Region(kdb.Box(*at))).bbox().bottom / nm + plan.origin[1]
        left, right, ys = _bars(plan, kind, sites[name])
        middle = (x0 + x1) / 2
        vias = sorted((left + 9 + TRACK * k for k in range(math.floor((right - left - 18) / TRACK) + 1)),
                      key=lambda x: abs(x - middle))[:HOOK_VIAS]
        wire = out[net] = Wire([("m3", (x0, ys[0] - 14, x1, end))], {"m3": end - sum(ys) / 2})
        for y in ys:
            wire.shapes += [("m2", (min(x0, min(vias) - 9) - 5, y - 9, max(x1, max(vias) + 9) + 5, y + 9)),
                            ("v2", (x0, y - 9, x1, y + 9)), *(("v1", (x - 9, y - 9, x + 9, y + 9)) for x in vias)]
        wire.length["m2"] = abs(sum(vias) / len(vias) - middle)
    return out


def pins_below(plan: Floorplan, all_parts: list[Part], nets: dict[str, Net],
               sites: dict[str, Site]) -> dict[str, tuple[str, Rect]]:
    """Pins of an array in a larger macro, on M3 at the lower edge and as near to their cells as possible."""
    cells = {k: v for part in all_parts for k, v in part.cells().items()}
    tracks = [x for x in range(M3_OFFSET, math.floor(plan.width), TRACK)
              if all(abs(x - s.x) > s.width / 2 + TRACK for s in plan.straps)]
    beside = _beside(all_parts, Seat.EDGE)
    names = [n for n in pin_names(all_parts) if n not in CLOCKS and n not in beside]
    control = all_parts[0]
    starts = {control.prefix + g.name for g in control.netlist.gates if "set_n" in g.nets.values()}
    out = {}
    for name in [*CLOCKS, *names]:  # the clock first, so that it gets the best place
        # Of the control logic's clocks, the one that starts an access counts
        ends = [e for e in nets[name].ends if e[0] in starts] or nets[name].ends
        middle = sum(_point(plan, cells[c], pin, sites[c])[0] for c, pin in ends) / len(ends)
        x = min(tracks, key=lambda t: abs(t - middle))
        tracks = [t for t in tracks if abs(t - x) > TRACK]
        out[name] = "m3", (x - 9, 0, x + 9, PIN_BELOW)
    return out


def macro_pins(plan: Floorplan, all_parts: list[Part], nets: dict[str, Net], sites: dict[str, Site],
               seat: Seat | None = None, bank: Bank | None = None) -> dict[str, tuple[str, Rect]]:
    """Pins on M4 at the right edge: those of the bits next to their cells, or where they cross the next array. In a
    macro of one array the others are spread out below. In a bank, what comes from the left has its pins on the piece
    of the crossing line beside the column blocks."""
    beside = _beside(all_parts, seat)
    cells = {k: v for part in all_parts for k, v in part.cells().items()}
    tracks = plan.m4_tracks(M4_TRACK, plan.height - M4_TRACK)  # a via on the outermost would leave the macro
    if bank:  # wd_in and the mask of a spare bit are tied to VSS at the edge
        ties = [sum(plan.crossing(s, i)[1::2]) / 2 for s in ("wd_in", "w_mask_in") for i in range(plan.cols // MUX)
                if f"{s}[{i}]" in beside]
        tracks = [t for t in tracks if all(abs(t - y) > M4_TRACK for y in ties)]
    out = {}

    def add(name: str, y: float) -> None:
        # Not on neighbouring tracks: the corners of the two ends would be too close, unless the wires that come
        # in from outside end exactly there too
        tracks[:] = [t for t in tracks if abs(t - y) > M4_TRACK]
        out[name] = "m4", (plan.width - PIN_LENGTH, y - 12, plan.width, y + 12)

    for name in beside:
        signal, bit = name.rstrip("]").split("[")
        if seat is Seat.INNER or bank and signal != "rd_out":
            _, y0, x1, y1 = plan.crossing(signal, int(bit))
            from_left = bank and signal != f"line{bank.index}"
            x0 = plan.right + TAP if from_left else x1 - PIN_LENGTH
            x1 -= END * bool(from_left and bank.last) + STAGGER * bool(bank and signal == "w_mask_in")  # next to line0
            out[name] = "m4", (x0, y0, x1, y1)
            continue
        cell, pin = nets[name].ends[0]
        _, y = _point(plan, cells[cell], pin, sites[cell])
        add(name, min(tracks, key=lambda t: abs(t - y)))
    if seat:
        return out
    lowest, below = min(plan.cell_rows[s.row].y for s in sites.values()), []
    others = [n for n in pin_names(all_parts) if n not in beside]
    for t in tracks:
        if t < lowest - M4_TRACK / 2 and (not below or t - below[-1] > M4_TRACK):
            below.append(t)
    if len(below) < len(others):
        raise ValueError("no room for all pins at the right edge")
    for i, name in enumerate(others):
        add(name, below[int((i + 0.5) * len(below) / len(others))])
    return out
