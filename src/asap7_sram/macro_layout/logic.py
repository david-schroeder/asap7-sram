"""The standard cells of a macro as one netlist, and their places next to the data path."""
import re
from collections.abc import Iterator
from dataclasses import dataclass, replace
from itertools import permutations

import klayout.db as kdb

from .. import tech
from ..control import Netlist, Timing, bit_slice, control
from ..geom import dbu
from ..verify.lvs import Mos
from ..views import M4_TRACK
from . import stdcells
from .floorplan import BIT, ROW, TAP, Floorplan, Rect
from .openroad import Net, Site

# These cells break SDT.ACTIVE.AUX.2, see tests/test_pdk_baseline.py. The replacements are the next larger
# buffers that do not: 9 and 15 fins at the output instead of 6 and 12.
CLEAN = {"BUFx2": "BUFx3", "BUFx4f": "BUFx5"}
# In the layout of these cells the netlist's stack of transistors is upside down, see INPUT_ORDER_DIFFERS there.
# All their inputs do the same, so the logic is right, but LVS needs the order as drawn.
REVERSED_INPUTS = {"AND4x1": "ABCD"}

PIN_LENGTH = 84  # nm of M4 at the edge of the macro
CONTACT = 45  # nm that the data path's lines are continued into the cell rows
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

    def ends(self) -> Iterator[tuple[str, str, str]]:
        """(net, cell instance, pin) for every pin of every cell."""
        for g in self.netlist.gates:
            for pin, net in g.nets.items():
                yield self.net(net), self.prefix + g.name, pin.upper()

    def devices(self) -> list[Mos]:
        """All transistors as they are connected in the layout."""
        gates = []
        for g in self.netlist.gates:
            inputs = REVERSED_INPUTS.get(g.cell, "")
            gates.append(replace(g, nets={**g.nets, **{a: g.nets[b] for a, b in zip(inputs, reversed(inputs))}}))
        return [Mos(m.model, self.net(m.d), self.net(m.g), self.net(m.s), m.nfin)
                for m in replace(self.netlist, gates=gates).devices()]


def parts(rows: int, bits: int, timing: Timing = Timing()) -> list[Part]:
    """The control logic, then the bit slices. The names are those of the data path and of the macro's pins."""
    def clean(n: Netlist) -> Netlist:
        n.gates = [replace(g, cell=CLEAN.get(g.cell, g.cell)) for g in n.gates]
        return n

    n = clean(control(rows, timing))
    names = {"ce": "ce_in", "we": "we_in"}
    names |= {p: f"addr_in[{p[4:]}]" for p in n.pins if re.fullmatch(r"addr\d+", p)}
    return [Part("ctl_", n, names),
            *(Part(f"bit{i}_", clean(bit_slice()), {"wd": f"wd_in[{i}]", "rd": f"rd_out[{i}]",
                                                    **{p: f"{p}{i}" for p in ("D", "RDL", "RDLB")}})
              for i in range(bits))]


def pin_names(all_parts: list[Part]) -> list[str]:
    """Signal pins of the macro. FakeRAM's names, but from the lower end of the macro up."""
    n = sum(p.startswith("addr") for p in all_parts[0].netlist.pins)
    return [*(f"addr_in[{i}]" for i in range(n)), "we_in", "ce_in", "clk",
            *(f"{s}[{i}]" for i in range(len(all_parts) - 1) for s in ("wd_in", "rd_out"))]


def connect(all_parts: list[Part]) -> dict[str, Net]:
    nets: dict[str, Net] = {}
    for part in all_parts:
        for net, cell, pin in part.ends():
            nets.setdefault(net, Net()).ends.append((cell, pin))
    return nets


def lines(datapath: kdb.Cell, plan: Floorplan, nets: dict[str, Net]) -> dict[str, tuple[str, Rect]]:
    """How far the lines that leave the data path are continued, as metal and rectangle. The control lines go on
    down into the gap below the column blocks, the address and sense lines to the right into the cell rows."""
    ly, nm, out = datapath.layout(), dbu(1), {}
    dx, dy = plan.origin
    for metal in ("m1", "m2", "m3"):
        shapes = kdb.Region(datapath.begin_shapes_rec(ly.layer(*tech.LAYERS[metal]))).merged()
        for s in datapath.shapes(ly.layer(tech.LAYERS[metal][0], tech.LABEL_DATATYPE)).each(kdb.Shapes.STexts):
            if s.text_string not in nets:
                continue
            at = kdb.Region(kdb.Box(s.text_pos.x - 1, s.text_pos.y - 1, s.text_pos.x + 1, s.text_pos.y + 1))
            box = shapes.interacting(at).bbox()
            x0, y0 = box.left / nm + dx, box.bottom / nm + dy
            x1, y1 = box.right / nm + dx, box.top / nm + dy
            if metal == "m2":
                edge = plan.corner if x1 <= plan.corner else plan.right
                out[s.text_string] = metal, (x1, y0, edge + CONTACT, y1)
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
    """Every bit slice in neighbouring rows next to its sense lines, with the shortest wires."""
    free = {k for k, r in enumerate(plan.cell_rows) if r.x0 == plan.right}
    sites: dict[str, Site] = {}
    for part in all_parts[1:]:
        bit = _place_bit(plan, part, nets, free)
        free -= {s.row for s in bit.values()}
        sites |= bit
    return sites


def _place_bit(plan: Floorplan, part: Part, nets: dict[str, Net], free: set[int]) -> dict[str, Site]:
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
    known = {n: [(r[0], (r[1] + r[3]) / 2)] for n in ends if nets[n].pin for _, r in [nets[n].pin]}
    middle = sum(p[0][1] for p in known.values()) / len(known)

    def cost(sites: dict[str, Site]) -> float:
        return sum(_spread(known.get(net, []) + [_point(plan, cells[c], p, sites[c]) for c, p in e if c in sites])
                   for net, e in ends.items() if net in known or any(c in sites for c, _ in e))

    best: tuple[float, dict[str, Site]] | None = None
    for first in sorted(free):
        rows = range(first, first + len(lines))
        if not free.issuperset(rows) or abs(plan.cell_rows[first].y + ROW * len(lines) / 2 - middle) > BIT / 4:
            continue
        for order in permutations(lines):
            sites: dict[str, Site] = {}
            for k, line in zip(rows, order):
                options = []
                for sequence in permutations(line):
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


def macro_pins(plan: Floorplan, all_parts: list[Part], nets: dict[str, Net],
               sites: dict[str, Site]) -> dict[str, tuple[str, Rect]]:
    """Pins on M4 at the right edge: those of the bits next to their cells, the others spread out below."""
    names, bits = pin_names(all_parts), len(all_parts) - 1
    cells = {k: v for part in all_parts for k, v in part.cells().items()}
    tracks = plan.m4_tracks(M4_TRACK, plan.height - M4_TRACK)  # a via on the outermost would leave the macro
    out = {}

    def add(name: str, y: float) -> None:
        # Not on neighbouring tracks: the corners of the two ends would be too close, unless the wires that come
        # in from outside end exactly there too
        tracks[:] = [t for t in tracks if abs(t - y) > M4_TRACK]
        out[name] = "m4", (plan.width - PIN_LENGTH, y - 12, plan.width, y + 12)

    for name in names[-2 * bits:]:
        cell, pin = nets[name].ends[0]
        _, y = _point(plan, cells[cell], pin, sites[cell])
        add(name, min(tracks, key=lambda t: abs(t - y)))
    lowest, others, below = min(plan.cell_rows[s.row].y for s in sites.values()), names[:-2 * bits], []
    for t in tracks:
        if t < lowest - M4_TRACK / 2 and (not below or t - below[-1] > M4_TRACK):
            below.append(t)
    if len(below) < len(others):
        raise ValueError("no room for all pins at the right edge")
    for i, name in enumerate(others):
        add(name, below[int((i + 0.5) * len(below) / len(others))])
    return out
