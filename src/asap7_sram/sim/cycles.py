"""Clock cycles of a macro: what is done in each, the voltages that this puts on the inputs, and whether the macro did
what it should. Both ways to simulate a macro use this, access.py with a netlist and extracted.py with a layout.

Nodes have the names of access.py: wl{row}_{bit}, PCHB_{bit}, BL{bit}_{column}_{place} and so on.
"""
import bisect
from dataclasses import dataclass
from itertools import accumulate

from .. import macro
from ..circuits import MUX

RD_LOAD = 5.0  # fF on every output
TAIL = 100.0  # ps after the last cycle, so that its access can end
SLEW = 20.0  # ps, 0 to 100 % of the clock and all inputs
SETUP, HOLD = 50.0, 50.0  # ps that inputs are valid before and after the clock edge, as FakeRAM asks
START = 100.0  # ps before the first clock edge
KEPT = 60.0  # ps after the next clock edge at which an output is checked; the next access changes it later
THRESHOLD = 0.2  # V of gate drive at which a transistor counts as turning on


@dataclass(frozen=True)
class Op:
    """One clock cycle. With ce=False the other inputs are still applied, and must be ignored."""
    addr: int
    data: int = 0
    we: bool = False
    ce: bool = True
    mask: int = -1  # the write mask, if there is one. By default all of it is 1


@dataclass(frozen=True)
class Cycle:
    op: Op
    output: int | None  # rd_out until KEPT after the next clock edge, modelled bits only; None if a bit is
    # not at full swing. If `delay` is longer than the cycle, only a later clock edge can capture it.
    expected: int | None  # None if nothing has been read yet
    delay: float | None  # ps from the clock edge to the last output that changes
    split: float | None  # mV on the sense lines when SAE is at half the supply, worst bit; negative is wrong
    residue: float | None  # mV between two bitlines or the two sense lines when the wordline opens, worst pair

    @property
    def ok(self) -> bool:
        return self.output is not None and self.expected in (None, self.output)


@dataclass(frozen=True)
class Result:
    cycles: list[Cycle]
    margins: dict[str, float]  # ps, the smallest over all accesses for each rule in RULES and for WRITTEN; negative is
    # wrong
    kept: bool  # every modelled cell holds what it should at the end
    glitch: float  # V, the most gate drive on a wordline or mux line that is not addressed

    @property
    def ok(self) -> bool:
        return (self.kept and self.glitch < THRESHOLD and all(c.ok for c in self.cycles)
                and all(m > 0 for m in self.margins.values()))


# What has to be over before what starts, as (first, second). A line is active from when its transistors have
# THRESHOLD of gate drive until they no longer have it, at the near or at the far end.
RULES = {
    "precharge off before wordline on": ("PCHB", "WL"),
    "read mux off before sense amplifier on": ("YB", "SAE"),
    "read mux off before write mux on": ("YB", "WY"),
    "wordline off before read mux on again": ("WL", "YB again"),
    "wordline off before precharge on": ("WL", "PCHB"),
    "write mux off before precharge on": ("WY", "PCHB"),
    "sense amplifier off before sense precharge on": ("SAE", "SPCB"),
}
WRITTEN = "cell flipped before write mux or wordline off"  # one more, for the writes that change a bit


def clock(count: int, cycle: float, high: float = 0.5, slew: float = SLEW,
          first: float = START) -> list[tuple[float, float]]:
    """`count` cycles from the edge at `first` on, with clk high for the part `high` of each."""
    points = [(0.0, 0.0)]
    for i in range(count):
        for t, v in ((first + i * cycle, 1), (first + (i + high) * cycle, 0)):
            points += [(t - slew / 2, 1 - v), (t + slew / 2, v)]
    return points


def wave(ops: list[Op], value, cycle: float, setup: float, hold: float,
          slew: float = SLEW, first: float = START) -> list[tuple[float, float]]:
    """An input that is right only from `setup` before to `hold` after each edge, and inverted between."""
    points = [(0.0, 1 - value(ops[0]))]
    for i, op in enumerate(ops):
        edge, v = first + i * cycle, value(op)
        for t, level in ((edge - setup, v), (edge + hold, 1 - v)):
            change(points, t, level, slew)
    return points


def change(points: list[tuple[float, float]], t: float, level: int, slew: float) -> None:
    """Let an input go to `level`, half way at `t`. If its last edge is not over by then, it turns back where the two
    edges cross, and does not get to the supply."""
    old = points[-1][1]
    if level == old:
        return
    if t - slew / 2 < points[-1][0]:
        last = points.pop()[0] - slew / 2
        part = 0.5 + (t - last) / slew / 2
        points.append(((last + t) / 2, old * part + (1 - old) * (1 - part)))
    else:
        points.append((t - slew / 2, old))
    points.append((t + slew / 2, level))


class Waves:
    """Voltages by node, and the times at which they cross a level. Times are in ps."""

    def __init__(self, rows: list[list[float]], nodes: list[str]):
        self.t = [r[0] * 1e12 for r in rows]
        self.v = {n: [r[i + 1] for r in rows] for i, n in enumerate(nodes)}

    def index(self, t: float) -> int:
        return min(bisect.bisect_left(self.t, t), len(self.t) - 1)

    def at(self, node: str, t: float) -> float:
        i = max(self.index(t), 1)
        t0, t1, v = self.t[i - 1], self.t[i], self.v[node]
        return v[i - 1] + (v[i] - v[i - 1]) * min(max((t - t0) / (t1 - t0), 0), 1)

    def crossings(self, node: str, level: float, rising: bool, start: float, stop: float) -> list[float]:
        v, out = self.v[node], []
        for i in range(max(self.index(start), 1), self.index(stop) + 1):
            a, b = v[i - 1], v[i]
            if (a < level <= b) if rising else (a > level >= b):
                out.append(self.t[i - 1] + (self.t[i] - self.t[i - 1]) * (level - a) / (b - a))
        return out

    def active(self, nodes: list[str], level: float, high: bool) -> list[tuple[float, float]]:
        """Times during which any of the nodes is past the level, as (start, stop)."""
        spans = []
        for n in nodes:
            on = self.crossings(n, level, high, 0, self.t[-1])
            off = self.crossings(n, level, not high, 0, self.t[-1])
            if (self.v[n][0] > level) == high:
                on.insert(0, 0.0)
            spans += zip(on, [*off, float("inf")])
        out: list[tuple[float, float]] = []
        for a, b in sorted(spans):
            if out and a <= out[-1][1]:
                out[-1] = (out[-1][0], max(b, out[-1][1]))
            else:
                out.append((a, b))
        return out


def switching(rows: int) -> list[int]:
    """The rows whose wordline driver has a switching input when only the first and the last row are addressed: those
    that share XA or XB with one of them."""
    a, _ = macro.predecode(rows)
    return [r for r in range(rows) if any(r % a == n % a or r // a == n // a for n in (0, rows - 1))]


def mask_bit(mask: int | tuple[int, ...], bit: int) -> int:
    """Which bit of the write mask a bit of an array has. `mask` is that of macro_layout.logic: how many bits share one,
    or a number for each of them."""
    if isinstance(mask, tuple):
        return next(j for j, end in enumerate(accumulate(mask)) if bit < end)
    return bit // mask


def written(op: Op, old: int, mask: int | tuple[int, ...] | None) -> int:
    """What a write leaves in a word. `mask` is that of `mask_bit`, or None without a write mask."""
    if not mask:
        return op.data
    picked = sum(1 << b for b in range((op.data | old).bit_length()) if op.mask >> mask_bit(mask, b) & 1)
    return op.data & picked | old & ~picked


def probes(rows: int, bits: tuple[int, ...]) -> list[str]:
    """The nodes that `judge` looks at."""
    real = (0, rows - 1)
    near, far = bits[0], bits[-1]
    nodes = [f"{n}_{b}" for b in (near, far) for n in ("PCHB", "SPCB", "SAE", *(f"{x}{c}" for x in ("YB", "WY")
                                                                                for c in range(MUX)))]
    nodes += [f"wl{r}_{b}" for r in real for b in (near, far)] + [f"wl{r}_0" for r in switching(rows) if r not in real]
    nodes += [f"{n}{b}" for b in bits for n in ("rd", "rdl", "rdlb")]
    nodes += [f"{n}{b}_{c}_{i}" for b in bits for c in range(MUX) for n in ("BL", "BLB") for i in (0, 4)]
    nodes += [f"{q}{r}_{b}_{c}" for r in real for b in bits for c in range(MUX) for q in ("q", "qb")]
    return list(dict.fromkeys(nodes))


def judge(w: Waves, ops: list[Op], cycle: float, rows: int, bits: tuple[int, ...], memory: dict[int, int],
          vdd: float, stop: float, first: float = START, mask: int | tuple[int, ...] | None = None) -> Result:
    """What happened in a simulation up to `stop`. `memory` is what the real rows held at the start; it is
    changed to what they should hold at the end. Wordlines without real cells can be missing in `w`. `mask` is that of
    `written`."""
    real, near, far = (0, rows - 1), bits[0], bits[-1]
    modelled, nodes = sum(1 << b for b in bits), list(w.v)
    spans = {}
    for line in ("PCHB", "SPCB", "SAE", "YB", "WY", "WL"):
        names = ([f"wl{r}_{b}" for r in real for b in (near, far)] if line == "WL" else
                 [n for n in nodes if n.startswith(line)])
        low = line in ("PCHB", "SPCB", "YB")
        spans[line] = w.active(names, vdd - THRESHOLD if low else THRESHOLD, not low)
    spans["YB"], spans["YB again"] = _around(spans["YB"], [a for a, _ in spans["WL"]])

    cycles, last, in_time = [], None, float("inf")
    for i, op in enumerate(ops):
        edge = first + i * cycle
        expected = memory[op.addr] & modelled if op.ce else last
        if op.ce and op.we:
            old, memory[op.addr] = memory[op.addr], written(op, memory[op.addr], mask)
            for b in (near, far):
                if (old ^ memory[op.addr]) >> b & 1:
                    in_time = min(in_time, _write_margin(w, op, b, edge, edge + cycle))
        cycles.append(_cycle(w, op, edge, cycle, bits, spans, vdd, expected))
        last = expected
    accesses = [op for op in ops if op.ce]
    margins = {rule: _margin(spans, *pair, accesses) for rule, pair in RULES.items()} | {WRITTEN: in_time}
    kept = all((w.at(f"q{r}_{b}_{c}", stop) - w.at(f"qb{r}_{b}_{c}", stop))
               * (1 if memory[MUX * r + c] >> b & 1 else -1) > 0.9 * vdd
               for r in real for b in bits for c in range(MUX))
    glitch = max([0.0, *(max(w.v[n]) for n in (f"wl{r}_0" for r in switching(rows) if r not in real) if n in w.v)])
    writes = [op for op in accesses if op.we]
    for line, which, values in (("WL", accesses, real), ("YB", accesses, range(MUX)), ("WY", writes, range(MUX))):
        for (a, b), (opened, _), op in zip(spans[line], spans["WL" if line != "WY" else line], which):
            a = max(a, opened)  # while the addressed one is on
            for v in values:
                if v != (op.addr // MUX if line == "WL" else op.addr % MUX):
                    node = f"wl{v}_{near}" if line == "WL" else f"{line}{v}_{near}"
                    span = w.v[node][w.index(a):w.index(b) + 1]
                    glitch = max(glitch, vdd - min(span) if line == "YB" else max(span))
    return Result(cycles, margins, kept, glitch)


def _around(spans: list[tuple[float, float]], times: list[float]) -> tuple[list, list]:
    """The read mux is open between accesses too. Of its spans, those with one of the times in them, so when a wordline
    opens, and the next one after each of these."""
    during = [s for t in times for s in spans if s[0] <= t < s[1]]
    never = float("inf"), float("inf")
    return during, [next((s for s in spans if s[0] >= stop), never) for _, stop in during]


def _margin(spans, first: str, second: str, accesses: list[Op]) -> float:
    """Smallest time from the end of `first` to the start of `second`, or -inf if the two did not take
    turns once per access."""
    writes = sum(op.we for op in accesses)
    want = {"PCHB": len(accesses) + 1, "SPCB": len(accesses) + 1, "WY": writes}
    if any(len(spans[n]) != want.get(n, len(accesses)) for n in (first, second)):
        return float("-inf")
    a, b = spans[first], spans[second]
    if second in ("PCHB", "SPCB"):  # precharging before the first access does not follow anything
        b = b[1:]
    which = [i for i, op in enumerate(accesses) if op.we]
    if second == "WY":
        a = [a[i] for i in which]
    elif first == "WY":
        b = [b[i] for i in which]
    return min((y[0] - x[1] for x, y in zip(a, b)), default=float("inf"))


def _write_margin(w: Waves, op: Op, bit: int, start: float, stop: float) -> float:
    """Time from when the two sides of a cell cross until its write mux or its wordline turns off, or -inf if they do
    not cross while both are on."""
    row, col = divmod(op.addr, MUX)
    ends = [next((b for a, b in w.active([line], THRESHOLD, True) if start < a < stop), start)
            for line in (f"WY{col}_{bit}", f"wl{row}_{bit}")]
    sides = [w.v[f"{q}{row}_{bit}_{col}"] for q in ("q", "qb")]
    apart = [a - b for a, b in zip(*sides)]
    first, last = w.index(start), w.index(min(ends))
    crossed = next((w.t[i] for i in range(first, last) if apart[i] * apart[first] <= 0), None)
    return float("-inf") if crossed is None else min(ends) - crossed


def _cycle(w: Waves, op: Op, edge: float, cycle: float, bits, spans, vdd: float, expected) -> Cycle:
    level = {b: w.at(f"rd{b}", edge + cycle + KEPT) for b in bits}
    clear = all(not 0.1 * vdd < v < 0.9 * vdd for v in level.values())
    output = sum((v > vdd / 2) << b for b, v in level.items()) if clear else None
    changes = [t - edge for b in bits for rising in (True, False)
               for t in w.crossings(f"rd{b}", vdd / 2, rising, edge + KEPT, edge + cycle + KEPT)]
    split = residue = None
    if op.ce and expected is not None:
        splits = []
        for b in (bits[0], bits[-1]):
            for t in w.crossings(f"SAE_{b}", vdd / 2, True, edge, edge + cycle)[:1]:
                splits.append(1000 * (w.at(f"rdl{b}", t) - w.at(f"rdlb{b}", t)) * (1 if expected >> b & 1 else -1))
        split = min(splits, default=None)
        opened = next((a for a, _ in spans["WL"] if edge < a < edge + cycle), None)
        if opened is not None:
            residue = max(1000 * abs(w.at(f"BL{b}_{c}_{i}", opened) - w.at(f"BLB{b}_{c}_{i}", opened))
                          for b in bits for c in range(MUX) for i in (0, 4))
            residue = max(residue, *(1000 * abs(w.at(f"rdl{b}", opened) - w.at(f"rdlb{b}", opened)) for b in bits))
    return Cycle(op, output, expected, max(changes, default=None), split, residue)
