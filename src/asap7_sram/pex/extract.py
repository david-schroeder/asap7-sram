"""Resistance and capacitance of a layout, per net.

Connectivity follows verify/lvs.py layer by layer, and every run compares the two: each net found here must
be exactly one net of the LVS extraction, with the same transistors on it. Devices and unnamed nets carry
the LVS numbers.

Resistance. Every shape is cut into rectangles, and current runs along the long side of each. Nodes sit
where something connects, and at most `step` nm apart. Corners count along the centre lines.

Capacitance of M1 to M4 comes from the tables, side by side:
  * Each stretch of a wire's edge looks for its nearest neighbour on the same layer, and for the nearest
    layer with a shape below and above. A shape covers what is within REACH of it, so tightly spaced
    crossing wires act as a plane, as they do in OpenRCX.
  * What OpenRCX calls ground goes to the nets below and above, and only without any to the substrate.
  * Two crossing wires see each other through different tables. Their capacitance is the mean of both.
  * Wires wider than the tables' only width get a plate capacitor for the extra area; line ends count as
    edges.
  * Diagonal coupling between wires that do not overlap is left out, and so are the sides of vias.

Capacitance of gate and contacts is an estimate, see process.py. Facing shapes couple like M1 wires, scaled
by the height they share; shapes on top of each other are plate capacitors. Between a gate and the source,
drain and contacts next to it there is a value per length, which the device model may partly contain.
"""
from bisect import bisect_left, bisect_right
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field

import klayout.db as kdb

from .. import tech
from ..verify import lvs
from . import tables
from .process import EPS0, EPS_METAL, Process, Z, per_um, process

REACH = 27.0  # nm. OpenRCX counts a single 18 nm wire crossing another as 72 nm of plane
BIN = 432  # database units
CUT = 40.0  # nm, width of the strips in which plates look for what is below and above
GROUND = "0"  # the substrate; dummy gates and other shapes connected to nothing are tied to it, as in xACT
SUPPLIES = ("VDD", "VSS")  # ideal at each of their labels. Other nets are driven at their first label only
METALS = ("m1", "m2", "m3", "m4")
CONTACTS = ("gate", "sdt", "lig", "lisd")
VIAS = {"v0": (("lisd", "lig"), "m1"), "v1": (("m1",), "m2"), "v2": (("m2",), "m3"), "v3": (("m3",), "m4")}
# groups in which shapes see each other sideways, and the height in nm that two of them share
SIDEWAYS = ({("gate", "gate"): 56, ("sdt", "sdt"): 40}, {("sdt", "lig"): 22},
            {("lig", "lig"): 50, ("lisd", "lisd"): 28, ("lig", "lisd"): 28})
_NM = tech.DBU * 1000


@dataclass(frozen=True)
class Device:
    name: str  # M and the number of the device in the LVS netlist
    model: str
    d: str
    g: str
    s: str
    nfin: int
    x: float  # um, middle of the channel
    y: float


@dataclass
class Extraction:
    name: str
    pins: list[str]
    devices: list[Device]
    resistors: list[tuple[str, str, float, str]]  # node, node, ohm, layer
    caps: dict[tuple[str, str], float]  # fF between two nodes
    net: dict[str, str]  # node -> net
    where: dict[str, tuple[str, float, float]]  # node -> layer, x and y in um
    seen: dict[str, float] = field(repr=False)  # fF of a net from its own side only, as OpenRCX counts it

    def nets(self) -> list[str]:
        return sorted(set(self.net.values()) - {GROUND})

    def couplings(self, net: str) -> dict[str, float]:
        """fF from `net` to every other net."""
        out: dict[str, float] = defaultdict(float)
        for (a, b), c in self.caps.items():
            na, nb = self.net[a], self.net[b]
            if na != nb and net in (na, nb):
                out[nb if na == net else na] += c
        return dict(out)

    def total(self, net: str) -> float:
        return sum(self.couplings(net).values())

    def span(self, net: str) -> float:
        """ohm between the two ends of a net that lie furthest apart, through its longest wire layer."""
        nodes = [n for n, own in self.net.items() if own == net and n in self.where]
        ends = [(max(self.where[n][1:3][i] for n in nodes) - min(self.where[n][1:3][i] for n in nodes), i)
                for i in (0, 1)] if nodes else [(0, 0)]
        i = max(ends)[1] + 1
        return self.resistance(min(nodes, key=lambda n: (self.where[n][i], n)),
                               max(nodes, key=lambda n: (self.where[n][i], n))) if nodes else 0.0

    def resistance(self, a: str, b: str) -> float:
        """ohm between two nodes of one net."""
        if a == b:
            return 0.0
        g: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
        for x, y, r, _ in self.resistors:
            if self.net[x] == self.net[a] and x != y:
                g[x][y] += 1 / r
                g[y][x] += 1 / r
        todo = set(g) - {a, b}
        while todo:
            n = min(todo, key=lambda k: len(g[k]))
            todo.discard(n)
            row = g.pop(n)
            total = sum(row.values())
            for x in row:
                del g[x][n]
                for y in row:
                    if x != y:
                        g[x][y] += row[x] * row[y] / total
        return 1 / g[a][b] if g[a].get(b) else float("inf")


class _Union:
    def __init__(self):
        self.up: list[int] = []

    def new(self) -> int:
        self.up.append(len(self.up))
        return len(self.up) - 1

    def find(self, a: int) -> int:
        while self.up[a] != a:
            self.up[a] = self.up[self.up[a]]
            a = self.up[a]
        return a

    def join(self, a: int, b: int) -> None:
        self.up[self.find(a)] = self.find(b)


class _Rect:
    __slots__ = ("layer", "x0", "y0", "x1", "y1", "poly", "taps", "nodes", "used", "hidden")

    def __init__(self, layer, box, poly):
        self.layer, self.poly = layer, poly
        self.x0, self.y0, self.x1, self.y1 = box.left, box.bottom, box.right, box.top
        self.taps, self.nodes, self.used, self.hidden = [], [], {}, False

    @property
    def flat(self) -> bool:
        """Longer along x."""
        return self.x1 - self.x0 >= self.y1 - self.y0

    def along(self, x, y):
        return min(max(x, self.x0), self.x1) if self.flat else min(max(y, self.y0), self.y1)

    def overlap(self, o):
        """Common part as (x0, y0, x1, y1), possibly empty or a line."""
        return max(self.x0, o.x0), max(self.y0, o.y0), min(self.x1, o.x1), min(self.y1, o.y1)


class _Index:
    """Rectangles by position."""

    def __init__(self, rects):
        self.bins = defaultdict(list)
        for r in rects:
            for i in range(r.x0 // BIN, r.x1 // BIN + 1):
                for j in range(r.y0 // BIN, r.y1 // BIN + 1):
                    self.bins[i, j].append(r)

    def near(self, x0, y0, x1, y1):
        found = {}
        for i in range(int(x0 // BIN), int(x1 // BIN) + 1):
            for j in range(int(y0 // BIN), int(y1 // BIN) + 1):
                for r in self.bins.get((i, j), ()):
                    if r.x0 <= x1 and r.x1 >= x0 and r.y0 <= y1 and r.y1 >= y0:
                        found[id(r)] = r
        return found.values()


def _slabs(edges: list[tuple[int, int, int]]) -> list[tuple[int, int, int, int]]:
    """Cut a shape across at every height where its outline changes. Takes the upright edges as
    (x, y0, y1) and returns (x0, y0, x1, y1) boxes; equal boxes on top of each other become one."""
    heights = sorted({y for _, a, b in edges for y in (a, b)})
    done, open_ = [], {}
    for lo, hi in zip(heights, heights[1:]):
        xs = sorted(x for x, a, b in edges if a <= lo and b >= hi)
        spans = set(zip(xs[::2], xs[1::2]))
        done += [(a, y, b, lo) for (a, b), y in open_.items() if (a, b) not in spans]
        open_ = {span: open_.get(span, lo) for span in spans}
    return done + [(a, y, b, heights[-1]) for (a, b), y in open_.items()]


def _rectangles(layer: str, region: kdb.Region) -> list[_Rect]:
    out = []
    for n, poly in enumerate(region.merged().each()):
        if not poly.is_rectilinear():
            raise ValueError(f"{layer} has a shape that is not made of rectangles near {poly.bbox()}")
        edges = [(e.x1, e.y1, e.x2, e.y2) for e in poly.each_edge()]
        flat = _slabs([(x, min(a, b), max(a, b)) for x, a, u, b in edges if x == u])
        turned = _slabs([(y, min(a, b), max(a, b)) for a, y, b, v in edges if y == v])
        upright = [(a, b, c, d) for b, a, d, c in turned]
        # few pieces, and no thin slivers beside a wire that carries the current
        boxes = min(flat, upright, key=lambda bs: (len(bs), -min(min(c - a, d - b) for a, b, c, d in bs)))
        out += [_Rect(layer, kdb.Box(*b), (layer, n)) for b in boxes]
    return out


class _Extractor:
    def __init__(self, layout, top, proc: Process, step: float, contacts: bool):
        self.proc, self.step, self.contacts = proc, step / _NM, contacts
        self.flat, self.top = lvs.flat_copy(layout, top)
        self.same, self.wired = _Union(), _Union()  # one node; one net
        self.resistors: list[tuple[int, int, float, str]] = []
        self.caps: dict[tuple[int, int], float] = defaultdict(float)
        self.seen: dict[tuple[int, int], float] = defaultdict(float)  # by roots of `wired`
        self.ground = self.node()
        self.used: set[int] = set()  # nets that do not count as substrate

    # --- network ----------------------------------------------------------------------

    def node(self) -> int:
        self.wired.new()
        return self.same.new()

    def join(self, a, b):
        self.same.join(a, b)
        self.wired.join(a, b)

    def resistor(self, a, b, ohm, layer):
        self.wired.join(a, b)
        if ohm < 1e-3:
            self.same.join(a, b)
        else:
            self.resistors.append((a, b, ohm, layer))

    def tap(self, rect, x, y) -> int:
        n = self.node()
        rect.taps.append((rect.along(x, y), n))
        return n

    def region(self, name) -> kdb.Region:
        return kdb.Region(self.top.begin_shapes_rec(self.flat.layer(*tech.LAYERS[name])))

    def build(self):
        region = {n: self.region(n) for n in tech.LAYERS}
        gate = region["gate"] - region["gcut"]
        self.rects = {n: _rectangles(n, gate if n == "gate" else region[n])
                      for n in (*CONTACTS, *METALS, *VIAS)}
        self.index = {n: _Index(r) for n, r in self.rects.items()}
        for layer in (*CONTACTS, *METALS):
            self._corners(layer)

        nact = (region["active"] & region["nselect"]) - region["well"]
        pact = region["active"] & region["pselect"] & region["well"]
        self.active = _Index(_rectangles("active", region["active"]))
        self.diffusion, self.channels = [], []
        marked = region["sramvt"] + region["lvt"] + region["slvt"]
        vts = {"sram": region["sramvt"], "lvt": region["lvt"], "slvt": region["slvt"]}
        for t, act in (("n", nact), ("p", pact)):
            self.diffusion += _rectangles(f"{t}sd", act - gate)
            for vt in lvs.VTS:
                chan = act & gate
                chan = chan - marked if vt == "rvt" else chan & vts[vt]
                self.channels += _rectangles(f"{t}mos_{vt}", chan)
        self.diffusion_index = _Index(self.diffusion)
        for r in self.diffusion:
            r.nodes = [(0, self.node())]
        self._contacts()
        self._vias()
        self._devices()
        self._labels()
        for layer in (*CONTACTS, *METALS):
            for r in self.rects[layer]:
                self._chain(r)

    def _corners(self, layer):
        """Connect the rectangles of one shape where they touch, and note which sides that covers."""
        for r in self.rects[layer]:
            for o in self.index[layer].near(r.x0, r.y0, r.x1, r.y1):
                if o.poly != r.poly or id(o) <= id(r):
                    continue
                x0, y0, x1, y1 = r.overlap(o)
                if x0 == x1 and y0 < y1:
                    a, b = ("right", "left") if r.x1 == o.x0 else ("left", "right")
                    span = (y0, y1)
                elif y0 == y1 and x0 < x1:
                    a, b = ("top", "bottom") if r.y1 == o.y0 else ("bottom", "top")
                    span = (x0, x1)
                else:
                    continue
                r.used.setdefault(a, []).append(span)
                o.used.setdefault(b, []).append(span)
                x, y = (x0 + x1) / 2, (y0 + y1) / 2
                self.join(self.tap(r, x, y), self.tap(o, x, y))

    def _touching(self, rect, layer):
        """The best overlapping rectangle of every shape on `layer` that touches `rect`: (area, rect, x, y)."""
        best = {}
        for o in self.index[layer].near(rect.x0, rect.y0, rect.x1, rect.y1):
            x0, y0, x1, y1 = rect.overlap(o)
            if x0 == x1 and y0 == y1:
                continue  # only corners touch
            area, found = (x1 - x0) * (y1 - y0), best.get(o.poly)
            if found is None or area > found[0]:
                best[o.poly] = (area, o, (x0 + x1) / 2, (y0 + y1) / 2, (found[4] if found else 0) + area)
            else:
                best[o.poly] = (*found[:4], found[4] + area)
        return best.values()

    def _contacts(self):
        um2 = (_NM / 1000) ** 2
        for r in self.rects["sdt"]:
            r.nodes = [(0, self.node())]
            for o in self.diffusion_index.near(r.x0, r.y0, r.x1, r.y1):
                x0, y0, x1, y1 = r.overlap(o)
                if (x1 - x0) or (y1 - y0):
                    self.join(r.nodes[0][1], o.nodes[0][1])
            for _, o, x, y, area in self._touching(r, "lisd"):
                self.resistor(r.nodes[0][1], self.tap(o, x, y), self.proc.sdt / (max(area, 1) * um2), "sdt")
        for r in self.rects["lig"]:
            for _, o, x, y, _ in self._touching(r, "lisd"):
                self.join(self.tap(r, x, y), self.tap(o, x, y))
            for _, o, x, y, area in self._touching(r, "gate"):
                self.resistor(self.tap(r, x, y), self.tap(o, x, y),
                              self.proc.lig_gate / (max(area, 1) * um2), "lig_gate")

    def _vias(self):
        um2 = (_NM / 1000) ** 2
        for via, (below, above) in VIAS.items():
            for r in self.rects[via]:
                top = self._touching(r, above)
                for layer in below:
                    for _, o, x, y, area in self._touching(r, layer):
                        for _, p, u, v, _ in top:
                            self.resistor(self.tap(o, x, y), self.tap(p, u, v),
                                          self.proc.via / (max(area, 1) * um2), via)

    def _devices(self):
        self.devices = []
        for ch in self.channels:
            x, y = (ch.x0 + ch.x1) / 2, (ch.y0 + ch.y1) / 2
            gates = list(self.index["gate"].near(x, y, x, y))
            ends = {"left": None, "right": None}
            for o in self.diffusion_index.near(ch.x0, ch.y0, ch.x1, ch.y1):
                if min(ch.y1, o.y1) > max(ch.y0, o.y0) and o.layer[0] == ch.layer[0]:
                    ends["left" if o.x1 == ch.x0 else "right"] = o.nodes[0][1]
            if gates and None not in ends.values():
                self.devices.append((ch, x, y, ends["left"], self.tap(gates[0], x, y), ends["right"]))

    def _labels(self):
        self.labels = defaultdict(list)
        for metal in METALS:
            for dt in (tech.LABEL_DATATYPE, 251):
                li = self.flat.find_layer(tech.LAYERS[metal][0], dt)
                if li is None:
                    continue
                texts = [(s.text_pos.x, s.text_pos.y, s.text_string)
                         for s in self.top.shapes(li).each(kdb.Shapes.STexts)]
                for x, y, text in sorted(texts):
                    for r in list(self.index[metal].near(x, y, x, y))[:1]:
                        self.labels[text].append(self.tap(r, x, y))

    def _chain(self, r):
        """Turn the taps of a rectangle into a row of nodes with resistors between them."""
        lo, hi = (r.x0, r.x1) if r.flat else (r.y0, r.y1)
        width = ((r.y1 - r.y0) if r.flat else (r.x1 - r.x0)) * _NM
        if r.layer == "sdt":
            return
        row: list[tuple[float, int]] = []
        for pos, n in sorted(r.taps):
            if row and pos - row[-1][0] < 0.5:
                self.join(row[-1][1], n)
            else:
                row.append((pos, n))
        if not row:
            row = [((lo + hi) / 2, self.node())]
        # long pieces get nodes in between, and long stubs one at their end
        cut = [row[0]]
        for a, b in zip(row, row[1:]):
            pieces = max(1, round((b[0] - a[0]) / self.step + 0.4999))
            cut += [(a[0] + (b[0] - a[0]) * i / pieces, self.node()) for i in range(1, pieces)] + [b]
        for pos, sign in ((lo, -1), (hi, 1)):
            end = cut[0] if sign < 0 else cut[-1]
            if abs(pos - end[0]) > self.step:
                pieces = max(1, round(abs(pos - end[0]) / self.step + 0.4999))
                more = [(end[0] + (pos - end[0]) * i / pieces, self.node()) for i in range(1, pieces + 1)]
                cut = more[::-1] + cut if sign < 0 else cut + more
        curve = self.proc.m123 if r.layer in ("m1", "m2", "m3") else getattr(self.proc, r.layer)
        ohm = per_um(curve, width) * _NM / 1000
        for (p, a), (q, b) in zip(cut, cut[1:]):
            self.resistor(a, b, ohm * (q - p), r.layer)
        r.nodes, r.taps = cut, []

    # --- capacitance ------------------------------------------------------------------

    @staticmethod
    def weights(r, x, y):
        """Nodes that carry a charge at (x, y) on this rectangle, with their shares."""
        row = r.nodes
        if len(row) == 1:
            return ((row[0][1], 1.0),)
        u = r.along(x, y)
        if u <= row[0][0]:
            return ((row[0][1], 1.0),)
        if u >= row[-1][0]:
            return ((row[-1][1], 1.0),)
        lo, hi = 0, len(row) - 1
        while hi - lo > 1:
            mid = (lo + hi) // 2
            lo, hi = (mid, hi) if row[mid][0] <= u else (lo, mid)
        t = (u - row[lo][0]) / (row[hi][0] - row[lo][0])
        return ((row[lo][1], 1 - t), (row[hi][1], t))

    def cap(self, a, b, x, y, fF, view=1.0):
        """fF between rectangle `a` at (x, y) and `b`, or the substrate if `b` is None. `view` is 0.5 if
        `b` counts the same capacitance again from its side."""
        if not fF or a.hidden and (b is None or b.hidden):
            return
        substrate = ((self.ground, 1.0),)
        wa = substrate if a.hidden else self.weights(a, x, y)
        wb = substrate if b is None or b.hidden else self.weights(b, x, y)
        self.seen[self.wired.find(wa[0][0]), self.wired.find(wb[0][0])] += fF
        for na, ta in wa:
            for nb, tb in wb:
                if ta * tb:
                    self.caps[(na, nb) if na < nb else (nb, na)] += fF * ta * tb * view

    def cover(self, layers, flat, at, lo, hi):
        """Split the line from `lo` to `hi` (along x if `flat`, at the other coordinate `at`) by what lies
        on the first of `layers` that has a shape within REACH: [(from, to, rect or None)]. `layers` is a
        list of groups; within a group the nearest shape wins."""
        reach = REACH / _NM
        parts = [(lo, hi, None)]
        for group in layers:
            near = []
            for layer in group:
                box = (lo - reach, at - reach, hi + reach, at + reach) if flat else \
                      (at - reach, lo - reach, at + reach, hi + reach)
                for r in self.index[layer].near(*box):
                    a, b, c, d = (r.x0, r.x1, r.y0, r.y1) if flat else (r.y0, r.y1, r.x0, r.x1)
                    near.append((a, b, max(c - at, at - d, 0), len(near), r))
            if not near:
                continue
            near.sort(key=lambda n: n[:2])
            starts, cuts = [a for a, *_ in near], set()
            for a, b, *_ in near:
                cuts |= {a - reach, b + reach, a, b}
                cuts |= {(b + c) / 2 for c in starts[bisect_right(starts, b):bisect_left(starts, b + 2 * reach)]}
            cuts = sorted(cuts)
            out, close, count = [], [], 0  # `close` are those within reach of the piece, or not far behind it
            for p, q, r in parts:
                if r is not None:
                    out.append((p, q, r))
                    continue
                edges = [p, *cuts[bisect_right(cuts, p):bisect_left(cuts, q)], q]
                for u, v in zip(edges, edges[1:]):
                    m = (u + v) / 2
                    while count < len(near) and starts[count] - m <= reach:
                        close.append(near[count])
                        count += 1
                    close = [n for n in close if m - n[1] <= reach]
                    best = min(close, key=lambda n: (max(n[0] - m, m - n[1], 0), *n[2:4]), default=None)
                    out.append((u, v, best and best[4]))
            parts = out
            if all(r is not None for _, _, r in parts):
                break
        return parts

    def sides(self, r):
        """Free pieces of the four sides: (side, from, to)."""
        for side in ("left", "right", "bottom", "top"):
            lo, hi = (r.y0, r.y1) if side in ("left", "right") else (r.x0, r.x1)
            at = lo
            for a, b in sorted(r.used.get(side, [])):
                if a > at:
                    yield side, at, a
                at = max(at, b)
            if hi > at:
                yield side, at, hi

    def facing(self, r, side, lo, hi, layers, reach):
        """Split a side by its nearest neighbour on any of `layers`: [(from, to, distance in nm, rect)]."""
        reach /= _NM
        x = {"left": (r.x0 - reach, lo, r.x0, hi), "right": (r.x1, lo, r.x1 + reach, hi),
             "bottom": (lo, r.y0 - reach, hi, r.y0), "top": (lo, r.y1, hi, r.y1 + reach)}[side]
        found = []
        for layer in layers:
            for o in (self.index[layer] if isinstance(layer, str) else layer).near(*x):
                gap = {"left": r.x0 - o.x1, "right": o.x0 - r.x1, "bottom": r.y0 - o.y1, "top": o.y0 - r.y1}[side]
                a, b = (o.y0, o.y1) if side in ("left", "right") else (o.x0, o.x1)
                if o is not r and gap >= 0 and min(b, hi) > max(a, lo):
                    found.append((gap, max(a, lo), min(b, hi), o))
        free, out = [(lo, hi)], []
        for gap, a, b, o in sorted(found, key=lambda f: f[:3]):
            rest = []
            for p, q in free:
                u, v = max(a, p), min(b, q)
                if u < v:
                    out.append((u, v, gap * _NM, o))
                    rest += [(s, t) for s, t in ((p, u), (v, q)) if s < t]
                else:
                    rest.append((p, q))
            free = rest
        return out + [(p, q, None, None) for p, q in free]

    def _metal(self):
        for k, layer in enumerate(METALS, 1):
            # what a wire sees below and above, nearest first
            down = [[m] for m in METALS[:k - 1][::-1]]
            if self.contacts and k <= 2:
                down += [["lig", "lisd"], ["gate"]]
            up = [[m] for m in METALS[k:]]
            for r in self.rects[layer]:
                self._plate(r, k, down, up)
                for side, lo, hi in self.sides(r):
                    flat = side in ("bottom", "top")
                    at = {"left": r.x0, "right": r.x1, "bottom": r.y0, "top": r.y1}[side]
                    for a, b, gap, o in self.facing(r, side, lo, hi, [layer], tables.reach(k)):
                        self._edge(r, k, flat, at, a, b, gap, o, down, up)

    def _split(self, flat, at, lo, hi, down, up):
        for a, b, below in self.cover(down, flat, at, lo, hi):
            for c, d, above in self.cover(up, flat, at, a, b):
                yield c, d, below, above

    @staticmethod
    def table(k, below, above):
        """(metal, metal below, metal above) whose table fits a wire on metal k. Contacts below M1 are as
        far away as M1 is below M2, and gates below M1 or contacts below M2 nearly as far as M1 below M3."""
        b, a = below.layer if below else None, METALS.index(above.layer) + 1 if above else None
        if b in METALS:
            return k, METALS.index(b) + 1, a
        if k == 1 and b in ("lig", "lisd"):
            return 2, 1, a and min(a + 1, 4)
        if (k == 1 and b == "gate") or (k == 2 and b in ("lig", "lisd")):
            return 3, 1, a and 4
        return k, 0, a

    def _edge(self, r, k, flat, at, lo, hi, gap, other, down, up):
        for a, b, below, above in self._split(flat, at, lo, hi, down, up):
            table, um, m = self.table(k, below, above), (b - a) * _NM / 1000, (a + b) / 2
            x, y = (m, at) if flat else (at, m)
            cc, ground = tables.side(*table, gap)
            scale = self.proc.metal_cap * um
            if other is not None:
                self.cap(r, other, x, y, cc * scale, 0.5)
            low = tables.share_below(*table, gap)
            half = tables.WIDTH[k] / 2000  # the tables' ground includes half the wire's own plate
            self.cap(r, below, x, y, (ground * low - self.plate(k, below) * half) * scale, self.view(below))
            if above is not None:
                up_cap = ground * (1 - low) - self.plate(k, above) * half
                self.cap(r, above, x, y, up_cap * scale, self.view(above))

    @staticmethod
    def view(other):
        return 0.5 if other is not None and other.layer in METALS else 1.0

    @staticmethod
    def plate(k, other):
        """fF/um^2 between a wire on metal k and what is below or above it."""
        z0, z1 = Z[METALS[k - 1]]
        if other is None:
            return EPS0 * EPS_METAL / (z0 / 1000)
        lo, hi = Z[other.layer]
        return EPS0 * EPS_METAL / ((z0 - hi if hi < z1 else lo - z1) / 1000)

    def _plate(self, r, k, down, up):
        lo, hi, a, b = (r.x0, r.x1, r.y0, r.y1) if r.flat else (r.y0, r.y1, r.x0, r.x1)
        n = max(2, round((b - a) * _NM / CUT + 0.4999))
        for i in range(n):
            # the outer strips look from the edges, as `_edge` does, so that the two cancel on narrow wires
            at = a if i == 0 else b if i == n - 1 else a + (b - a) * (i + 0.5) / n
            for p, q, below, above in self._split(r.flat, at, lo, hi, down, up):
                area = (q - p) * (b - a) / n * (_NM / 1000) ** 2 * self.proc.metal_cap
                x, y = ((p + q) / 2, at) if r.flat else (at, (p + q) / 2)
                self.cap(r, below, x, y, area * self.plate(k, below), self.view(below))
                if above is not None:
                    self.cap(r, above, x, y, area * self.plate(k, above), self.view(above))

    def _contact_caps(self):
        """Gate, SDT, LIG and LISD among themselves and to the substrate."""
        scale = self.proc.contact_cap
        for group in SIDEWAYS:
            layers = list(dict.fromkeys(n for pair in group for n in pair))
            for layer in layers:
                for r in self.rects[layer]:
                    for side, lo, hi in self.sides(r):
                        flat = side in ("bottom", "top")
                        at = {"left": r.x0, "right": r.x1, "bottom": r.y0, "top": r.y1}[side]
                        # source and drain regions stand between two gates
                        hide = [self.diffusion_index] if layer == "gate" else []
                        for a, b, gap, o in self.facing(r, side, lo, hi, [*layers, *hide], 108):
                            if o is None or o.layer in ("nsd", "psd"):
                                continue
                            um = (b - a) * _NM / 1000
                            x, y = ((a + b) / 2, at) if flat else (at, (a + b) / 2)
                            if {layer, o.layer} == {"gate", "sdt"}:
                                if not flat:
                                    self.cap(r, o, x, y, self.proc.gate_sdt * um, 0.5)
                                continue
                            height = group.get((layer, o.layer)) or group.get((o.layer, layer))
                            if height:
                                cc = tables.side(1, 0, None, gap)[0]
                                self.cap(r, o, x, y, cc * um * height / 36 * scale, 0.5)

        for r in self.rects["gate"]:
            for side, lo, hi in self.sides(r):
                if side in ("left", "right"):
                    at = r.x0 if side == "left" else r.x1
                    for a, b, gap, o in self.facing(r, side, lo, hi, [self.diffusion_index], 1):
                        if o is not None:
                            self.cap(r, o, at, (a + b) / 2, self.proc.gate_sd * (b - a) * _NM / 1000)

        eps = EPS0 * EPS_METAL * scale
        for layer, below in (("lisd", ("gate", "sdt")), ("lig", ("gate",)), ("gate", ()), ("sdt", ())):
            z0 = Z[layer][0]
            for r in self.rects[layer]:
                left = (r.x1 - r.x0) * (r.y1 - r.y0)
                for name in below:
                    for o in self.index[name].near(r.x0, r.y0, r.x1, r.y1):
                        x0, y0, x1, y1 = r.overlap(o)
                        area = max(x1 - x0, 0) * max(y1 - y0, 0)
                        left -= area
                        if name == "gate" and layer == "lisd" and area:
                            gap = z0 - Z["gate"][1]
                            self.cap(r, o, (x0 + x1) / 2, (y0 + y1) / 2,
                                     eps * area * _NM ** 2 / gap / 1000)
                for o in self.active.near(r.x0, r.y0, r.x1, r.y1):
                    x0, y0, x1, y1 = r.overlap(o)
                    if layer in ("gate", "sdt"):
                        left -= max(x1 - x0, 0) * max(y1 - y0, 0)
                if left > 0:
                    self.cap(r, None, (r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2,
                             eps * left * _NM ** 2 / (z0 + self.proc.sti) / 1000)

    # --- result -----------------------------------------------------------------------

    def _names(self):
        """Net name for every root in `wired`, from the LVS extraction of the same layout."""
        netlist = lvs.extract(self.flat, self.top)  # keep it: its circuits go when it goes
        ckt = next(iter(netlist.each_circuit_top_down()), None)
        at = {}
        for dev in ckt.each_device() if ckt else ():
            at[round(dev.trans.disp.x / tech.DBU), round(dev.trans.disp.y / tech.DBU)] = dev
        names, back = {}, {}

        def match(node, net):
            root = self.wired.find(node)
            number = net.cluster_id
            if names.setdefault(root, number) != number or back.setdefault(number, root) != root:
                raise RuntimeError(f"net {net.expanded_name()} differs from the LVS extraction")

        waiting = []
        for ch, x, y, left, gate, right in self.devices:
            dev = at.pop((round(x), round(y)), None)
            if dev is None or dev.device_class().name != ch.layer:
                raise RuntimeError(f"no {ch.layer} at {x * _NM:.1f}, {y * _NM:.1f} nm in the LVS extraction")
            s, g, d = (dev.net_for_terminal(t) for t in "SGD")
            match(gate, g)
            waiting.append(((dev.id(), ch, x, y), left, gate, right, s, d))

        # LVS puts the source on either side, so take the transistors with a named side first. A guess for one
        # without could be wrong, and is only made when there are no others.
        devices, guess = [], False
        while waiting:
            later = []
            for device, left, gate, right, s, d in waiting:
                on_left, on_right = (names.get(self.wired.find(n)) for n in (left, right))
                if on_left is on_right is None and not guess:
                    later.append((device, left, gate, right, s, d))
                    continue
                guess = False
                if on_left not in (None, s.cluster_id) or on_right not in (None, d.cluster_id):
                    left, right = right, left
                match(left, s)
                match(right, d)
                devices.append((*device, right, gate, left))
            guess = len(later) == len(waiting)
            waiting = later
        if at:
            raise RuntimeError(f"{len(at)} devices of the LVS extraction were not found")
        given = {n.cluster_id: n.name.split(",")[0] or f"x{n.expanded_name().lstrip('$')}"
                 for n in (ckt.each_net() if ckt else ())}
        return devices, {root: given[cid] for root, cid in names.items()}

    def hide(self, choose: Callable[[list[tuple[str, str, str, str]]], set[str]] | None) -> None:
        """Find what is not substrate: nets with a transistor, but for those that `choose` picks, or with a label."""
        devices, names = self.named
        ends = [(ch.layer, *(self.wired.find(n) for n in nodes)) for _, ch, _, _, *nodes in devices]
        nets = choose([(model, *(names[root] for root in roots)) for model, *roots in ends]) if choose else ()
        self.used = {root for _, *roots in ends for root in roots if names[root] not in nets}
        self.used |= {self.wired.find(n) for nodes in self.labels.values() for n in nodes}
        for r in (*(r for layer in (*CONTACTS, *METALS) for r in self.rects[layer]), *self.diffusion):
            r.hidden = self.wired.find(r.nodes[0][1]) not in self.used

    def result(self) -> Extraction:
        devices, names = self.named
        for text, nodes in self.labels.items():
            pieces = set()
            for n in nodes:
                root = self.wired.find(n)
                names.setdefault(root, text)
                if root not in pieces or text in SUPPLIES:
                    self.same.join(n, nodes[0])
                pieces.add(root)
        port = {self.same.find(nodes[0]): text for text, nodes in self.labels.items()}
        port[self.same.find(self.ground)] = GROUND
        label, count, net = {}, defaultdict(int), {GROUND: GROUND}

        def name(n):
            root = self.same.find(n)
            if root not in label:
                whole = names.get(self.wired.find(n)) if self.wired.find(n) in self.used else None
                if root in port:
                    label[root] = port[root]
                elif whole is None:
                    label[root] = GROUND
                else:
                    count[whole] += 1
                    label[root] = f"{whole}_{count[whole]}" if count[whole] > 1 or whole in self.labels else whole
                net[label[root]] = whole if whole and label[root] != GROUND else GROUND
            return label[root]

        def net_of(root):
            whole = names.get(root) if root in self.used else None
            return whole if whole and root != self.wired.find(self.ground) else GROUND

        resistors = [(name(a), name(b), r, layer) for a, b, r, layer in self.resistors]
        resistors = [r for r in resistors if r[0] != r[1]]
        caps: dict[tuple[str, str], float] = defaultdict(float)
        while self.caps:  # both at once would take much memory
            (a, b), c = self.caps.popitem()
            p, q = sorted((name(a), name(b)))
            if p != q:
                caps[p, q] += c
        seen: dict[str, float] = defaultdict(float)
        for (a, b), c in self.seen.items():
            if net_of(a) != net_of(b):
                seen[net_of(a)] += c
        where = {}
        for layer in (*CONTACTS, *METALS):
            for r in self.rects[layer]:
                for pos, n in r.nodes:
                    x, y = (pos, (r.y0 + r.y1) / 2) if r.flat else ((r.x0 + r.x1) / 2, pos)
                    if layer == "sdt":
                        x, y = (r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2
                    where[name(n)] = (layer, x * tech.DBU, y * tech.DBU)
        out = [Device(f"M{number}", ch.layer, name(d), name(g), name(s),
                      round((ch.y1 - ch.y0) * _NM / tech.FIN_PITCH), x * tech.DBU, y * tech.DBU)
               for number, ch, x, y, d, g, s in devices]
        pins = [t for t in self.labels if net[t] == t]
        return Extraction(self.top.name, pins, out, resistors, dict(caps), net, where, dict(seen))


def extract(layout: kdb.Layout, top: kdb.Cell, proc: Process | None = None, step: float = 216.0,
            contacts: bool = True,
            hide: Callable[[list[tuple[str, str, str, str]]], set[str]] | None = None) -> Extraction:
    """Extract `top`. With contacts=False only M1 to M4 have capacitance, over a bare substrate. `hide` gets the model,
    drain, gate and source of all transistors and picks nets that nobody needs. They count as substrate, like those
    without a transistor or a label, which saves most of the memory for a large array."""
    e = _Extractor(layout, top, proc or process(), step, contacts)
    e.build()
    e.named = e._names()
    e.hide(hide)
    e._metal()
    if contacts:
        e._contact_caps()
    return e.result()
