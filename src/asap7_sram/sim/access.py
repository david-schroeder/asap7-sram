"""Simulate whole clock cycles of a macro: the control logic of control.py, the circuits in circuits.py and
the bitcells they address, all as transistors.

What is modelled
  * The control logic with all its cells, every wordline driver, and all columns of the bits in `bits`. The
    other bits only load the wordlines, control lines and clock with their gates.
  * Two rows of real cells: the first, at the far end of the bitlines, and the last, next to the column
    circuits. The off pass-gates of the other rows are lumped into transistors along the bitlines.
  * Resistance and capacitance of all lines and circuits of the data path as in path.py, from pex/values.py.
    Bit 0 and the last row are nearest to the control logic.
  * The capacitance inside the control logic's cells, from the PDK's own extraction, except at level "low".
  * An offset of path.OFFSET in every sense amplifier. It is against a 1 in even bits and against a 0 in odd
    ones, or the other way round with flip=True.

What is not
  * The control logic has no layout, so its wires are guesses: LOCAL, TO_LINES and TO_DATA.
  * No coupling between lines that switch, no resistance inside the control logic's cells, no mismatch
    besides the offset.
"""
import bisect
from dataclasses import dataclass

from .. import control, macro
from ..circuits import MUX, SENSE_AMP
from ..pex.process import per_um, process
from ..pex.values import values
from . import ngspice, path

# Wires of the control logic, in um, all 18 nm wide on M2 or M3. Guesses until it has a layout.
LOCAL = 1.0  # every net between two of its cells
TO_LINES = 1.5  # from the control logic to the end of each line that runs into the blocks
TO_DATA = 1.5  # from the clock buffer to the first data register
BIT = MUX * 0.216  # the clock's way past one bit
# fF per um by level: an average signal wire in the ASAP7 platform of OpenROAD-flow-scripts (setRC.tcl), times
# what process.py makes of the same capacitance tables
ROUTED = {"low": 0.121, "nominal": 0.139, "high": 0.173}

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


@dataclass(frozen=True)
class Cycle:
    op: Op
    output: int | None  # rd_out until KEPT after the next clock edge, modelled bits only; None if a bit is
    # not at full swing. If `delay` is longer than the cycle, only a later clock edge can capture it.
    expected: int | None  # None if nothing has been read yet
    delay: float | None  # ps from the clock edge to the last output that changes
    split: float | None  # mV on the sense lines when SAE is at half the supply, worst bit; negative is wrong
    residue: float | None  # mV between two bitlines of a pair when the wordline opens, worst pair

    @property
    def ok(self) -> bool:
        return self.output is not None and self.expected in (None, self.output)


@dataclass(frozen=True)
class Result:
    cycles: list[Cycle]
    margins: dict[str, float]  # ps, the smallest over all accesses for each rule in RULES; negative is wrong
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
    "wordline off before precharge on": ("WL", "PCHB"),
    "write mux off before precharge on": ("WY", "PCHB"),
    "sense amplifier off before sense precharge on": ("SAE", "SPCB"),
}


class _Deck:
    def __init__(self, vdd: float, level: str):
        self.lines, self.vdd, self.level, self.count = [f"vdd vdd 0 {vdd}", "vss vss 0 0", ".option klu"], vdd, level, 0

    def add(self, *lines: str) -> None:
        self.lines += lines

    def name(self) -> int:
        self.count += 1
        return self.count

    def x(self, circuit: str, *nets: str) -> str:
        name = f"x{self.name()}"
        self.add(f"{name} {' '.join(nets)} vdd vss {circuit}")
        return name

    def wire(self, a: str, b: str, ohm: float, fF: float) -> None:
        self.add(path.pi(f"w{self.name()}", a, b, max(ohm, 0.01), fF))

    def routed(self, a: str, b: str, um: float) -> None:
        """One of the control logic's wires."""
        self.wire(a, b, um * per_um(process(self.level).m123, 18), um * ROUTED[self.level])

    def ladder(self, source: str, name: str, count: int, ohm: float, fF: float) -> None:
        """Line from `source` past the nodes name_0 .. name_{count - 1}, with `ohm` and `fF` between two."""
        nodes = [source, *(f"{name}_{i}" for i in range(count))]
        for a, b in zip(nodes, nodes[1:]):
            self.wire(a, b, ohm, fF)

    def source(self, name: str, points: list[tuple[float, float]]) -> None:
        self.add(f"v{name} {name} 0 pwl({' '.join(f'{t:.6g}p {self.vdd * v:.6g}' for t, v in points)})")


def _wave(ops: list[Op], value, cycle: float, setup: float, hold: float) -> list[tuple[float, float]]:
    """An input that is right only from `setup` before to `hold` after each edge, and inverted between."""
    points = [(0.0, 1 - value(ops[0]))]
    for i, op in enumerate(ops):
        edge, v = START + i * cycle, value(op)
        for t, level in ((edge - setup, v), (edge + hold, 1 - v)):
            if level != points[-1][1]:
                points += [(t - SLEW / 2, points[-1][1]), (t + SLEW / 2, level)]
    return points


def _circuit(d: _Deck, rows: int, cols: int, bits: tuple[int, ...], logic: control.Netlist,
             memory: dict[int, int], flip: bool) -> None:
    n_bits, v, extracted = cols // MUX, values(d.level), d.level != "low"
    bit_slice, local = control.bit_slice(), ROUTED[d.level] * LOCAL
    d.add(path.block_spice(d.level), path.cell_spice(d.level),
          *(path.amp_spice(d.level, path.OFFSET, b).replace(SENSE_AMP.name, f"{SENSE_AMP.name}{b}") for b in (0, 1)),
          SENSE_AMP.spice(), control.spice_cells(logic, bit_slice, extracted=extracted),
          logic.spice(local), bit_slice.spice(local))

    # --- control logic and its lines ---------------------------------------------------------
    outputs = [p for p in logic.pins if p.isupper()]
    d.add(f"xcontrol {' '.join(f'c_{p}' if p in outputs else p for p in logic.pins)} vdd vss control")
    for g in logic.gates:  # start with ACT low, whatever the flip-flops do on their own
        if g.cell.startswith("DFF"):
            d.add(f".ic v(xcontrol.x{g.name}.{control.state_net(g.cell, extracted)})=0")
    for p in outputs:
        d.routed(f"c_{p}", p, TO_LINES)
        kind = p.rstrip("0123456789").lower()
        d.add(f"cend{p} {p} 0 {v[f'{kind}_end']}f")
        if kind in ("xa", "xb"):
            d.ladder(p, p, rows, v["bl_ohm"], v[kind])
        else:
            d.ladder(p, p, n_bits, MUX * v["wl_ohm"], v[kind])
    d.routed("ck", "ckd", TO_DATA)
    d.ladder("ckd", "ck", n_bits, BIT * per_um(process(d.level).m123, 18), BIT * ROUTED[d.level])

    # --- rows. XA and XB arrive from the last row's side ---------------------------------------
    real = (0, rows - 1)
    a, _ = macro.predecode(rows)
    wordline = v["wl"] - 2 * v["q_wl"] - 2 * v["bl_wl"]  # full cells bring the rest
    for r in range(rows):
        near = rows - 1 - r
        xa, xb = f"XA{r % a}_{near}", f"XB{r // a}_{near}"
        d.x("wl_driver", xa, xb, f"wl{r}")
        d.add(f"cxa{r} {xa} 0 {v['xa_load']}f", f"cxb{r} {xb} 0 {v['xb_load']}f")
        if r in real:
            d.wire(f"wl{r}", f"wl{r}_in", v["wl_lead_ohm"], v["wl_end"] + 2 * v["wl"])  # with both dummy cells
            d.ladder(f"wl{r}_in", f"wl{r}", n_bits, MUX * v["wl_ohm"], MUX * wordline)
        else:
            d.wire(f"wl{r}", f"wl{r}_0", v["wl_lead_ohm"], v["wl_end"] + (cols + 2) * v["wl"])

    for b in range(n_bits):
        d.x("bit_slice", f"ck_{b}", f"wd{b}" if b in bits else "vss", f"D{b}", f"rdl{b}", f"rdlb{b}", f"rd{b}")
        d.add(f"crd{b} rd{b} 0 {RD_LOAD}f")
        if b not in bits:  # gates only, on lines that stay at the supply
            for c in range(MUX):
                d.x("precharge", "vdd", "vdd", f"PCHB_{b}")
                d.x("read_mux", "vdd", "vdd", f"YB{c}_{b}", "vdd", "vdd")
                d.x("write_mux", "vdd", "vdd", f"WY{c}_{b}", "vdd", "vdd")
                for r in real:
                    d.x("bitcell", "vdd", "vdd", f"wl{r}_{b}", f"q{r}_{b}_{c}", f"qb{r}_{b}_{c}")
            d.x("sense_amp", f"rdl{b}", f"rdlb{b}", f"SAE_{b}", f"SPCB_{b}")
            continue

        # --- one bit with everything in it ----------------------------------------------------
        for c in range(MUX):
            col, pieces, others = f"{b}_{c}", 4, rows  # rows - 2 without real cells, and 2 dummy rows
            for net in ("BL", "BLB"):
                node = f"{net}{col}"
                # node_0 is the far end; the last one is where the column circuits are
                for i in range(pieces):
                    d.wire(f"{node}_{i}", f"{node}_{i + 1}", v["bl_ohm"] * (rows + 2) / pieces,
                           v["bl"] * (rows + 2) / pieces)
                    count = others * (i + 1) // pieces - others * i // pieces
                    d.add(f"noff{node}_{i} {node}_{i} 0 0 0 0 nmos_sram l=20n nfin={count}")
                d.add(f".ic v({node}_{pieces})={d.vdd}")
                # on to the precharge, the write mux and the read mux
                ohm = [0, v["bl_pre_ohm"], v["bl_wmux_ohm"], v["bl_rmux_ohm"]]
                for i, (n, m) in enumerate(((f"{node}_{pieces}", f"{node}_p"), (f"{node}_p", f"{node}_w"),
                                            (f"{node}_w", f"{node}_r"))):
                    d.wire(n, m, ohm[i + 1] - ohm[i], v["bl_end"] / 3)
                for n in "pw":
                    d.add(f"rstub{node}_{n} {node}_{n} {node}_{n}s {v['bl_stub_ohm']}")
            for r, at in zip(real, (0, pieces - 1)):
                value = memory[MUX * r + c] >> b & 1
                d.x("bitcell", f"BL{col}_{at}", f"BLB{col}_{at}", f"wl{r}_{b}", f"q{r}_{col}", f"qb{r}_{col}")
                d.add(*(f"cless{r}{n}{col} {n}{col}_{at} 0 {-v['bl_wl']}f" for n in ("BL", "BLB")))
                d.add(f".ic v(q{r}_{col})={d.vdd * value} v(qb{r}_{col})={d.vdd * (1 - value)}")
            d.x("precharge", f"BL{col}_ps", f"BLB{col}_ps", f"PCHB_{b}")
            d.x("read_mux", f"BL{col}_r", f"BLB{col}_r", f"YB{c}_{b}", f"rdlm{b}", f"rdlbm{b}")
            d.x("write_mux", f"BL{col}_ws", f"BLB{col}_ws", f"WY{c}_{b}", f"wdlm{b}", f"wdlbm{b}")
        d.add(path.sense_lines(f"rdl{b}_", (f"rdlm{b}", f"rdlbm{b}"), (f"rdl{b}", f"rdlb{b}"), d.level))
        for net in ("wdl", "wdlb"):
            d.wire(f"{net}{b}", f"{net}m{b}", v["wdl_ohm"], v["wdl"])
        d.wire(f"D{b}", f"Dw{b}", v["d_ohm"], v["d"])
        d.x("write_driver", f"Dw{b}", f"wdl{b}", f"wdlb{b}")
        against = (b % 2 == 0) ^ flip  # the value that this amplifier's offset works against
        d.x(f"sense_amp{int(against)}", f"rdl{b}", f"rdlb{b}", f"SAE_{b}", f"SPCB_{b}")


class _Waves:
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


def simulate(ops: list[Op], corner: str = "TT", cycle: float = 300.0, rows: int = 16, cols: int = 32,
             bits: tuple[int, ...] | None = None, logic: control.Netlist | None = None, vdd: float = 0.7,
             memory: dict[int, int] | None = None, flip: bool = False, setup: float = SETUP,
             hold: float = HOLD, step: float = 1.0, level: str = "nominal") -> Result:
    """Run `ops`, one per clock cycle of `cycle` ps. Only the first and the last row can be addressed.
    `memory` is what they hold at the start, by address; `logic` replaces the control logic. `level` picks the
    wires, one of pex.process.LEVELS."""
    n_bits = cols // MUX
    bits = (0, n_bits - 1) if bits is None else bits
    real = (0, rows - 1)
    if any(op.addr // MUX not in real for op in ops):
        raise ValueError(f"only the addresses of rows {real} have real cells")
    mask = sum(1 << b for b in bits)
    memory = {MUX * r + c: 0 for r in real for c in range(MUX)} | (memory or {})
    d = _Deck(vdd, level)
    _circuit(d, rows, cols, bits, logic or control.control(rows), memory, flip)

    stop = START + len(ops) * cycle + TAIL
    clock = [(0.0, 0.0)]
    for i in range(len(ops)):
        for t, v in ((START + i * cycle, 1), (START + (i + 0.5) * cycle, 0)):
            clock += [(t - SLEW / 2, 1 - v), (t + SLEW / 2, v)]
    d.source("clk", clock)
    d.source("ce", _wave(ops, lambda op: int(op.ce), cycle, setup, hold))
    d.source("we", _wave(ops, lambda op: int(op.we), cycle, setup, hold))
    for i in range((MUX * rows).bit_length() - 1):
        d.source(f"addr{i}", _wave(ops, lambda op, i=i: op.addr >> i & 1, cycle, setup, hold))
    for b in bits:
        d.source(f"wd{b}", _wave(ops, lambda op, b=b: op.data >> b & 1, cycle, setup, hold))

    near, far = bits[0], bits[-1]
    nodes = [f"{n}_{b}" for b in (near, far) for n in ("PCHB", "SPCB", "SAE", *(f"{x}{c}" for x in ("YB", "WY")
                                                                                for c in range(MUX)))]
    nodes += [f"wl{r}_{b}" for r in real for b in (near, far)] + [f"wl{r}_0" for r in range(rows) if r not in real]
    nodes += [f"{n}{b}" for b in bits for n in ("rd", "rdl", "rdlb")]
    nodes += [f"{n}{b}_{c}_{i}" for b in bits for c in range(MUX) for n in ("BL", "BLB") for i in (0, 4)]
    nodes += [f"{q}{r}_{b}_{c}" for r in real for b in bits for c in range(MUX) for q in ("q", "qb")]
    nodes = list(dict.fromkeys(nodes))
    res = ngspice.run("\n".join(d.lines), {"tran": (f"tran {step}p {stop}p", [f"v({n})" for n in nodes])},
                      corner, timeout=600)["tran"]
    w = _Waves(res, nodes)
    if w.t[-1] < stop - 1:
        raise RuntimeError(f"the simulation stopped at {w.t[-1]:.0f} ps of {stop:.0f} ps")

    spans = {}
    for line in ("PCHB", "SPCB", "SAE", "YB", "WY", "WL"):
        names = ([f"wl{r}_{b}" for r in real for b in (near, far)] if line == "WL" else
                 [n for n in nodes if n.startswith(line)])
        low = line in ("PCHB", "SPCB", "YB")
        spans[line] = w.active(names, vdd - THRESHOLD if low else THRESHOLD, not low)

    cycles, last = [], None
    for i, op in enumerate(ops):
        edge = START + i * cycle
        expected = memory[op.addr] & mask if op.ce else last
        if op.ce and op.we:
            memory[op.addr] = op.data
        cycles.append(_cycle(w, op, edge, cycle, bits, spans, vdd, expected))
        last = expected
    accesses = [op for op in ops if op.ce]
    margins = {rule: _margin(spans, *pair, accesses) for rule, pair in RULES.items()}
    kept = all((w.at(f"q{r}_{b}_{c}", stop) - w.at(f"qb{r}_{b}_{c}", stop))
               * (1 if memory[MUX * r + c] >> b & 1 else -1) > 0.9 * vdd
               for r in real for b in bits for c in range(MUX))
    glitch = max([0.0, *(max(w.v[f"wl{r}_0"]) for r in range(rows) if r not in real)])
    writes = [op for op in accesses if op.we]
    for line, which, values in (("WL", accesses, real), ("YB", accesses, range(MUX)), ("WY", writes, range(MUX))):
        for (a, b), op in zip(spans[line], which):  # while the addressed one is on
            for v in values:
                if v != (op.addr // MUX if line == "WL" else op.addr % MUX):
                    node = f"wl{v}_{near}" if line == "WL" else f"{line}{v}_{near}"
                    span = w.v[node][w.index(a):w.index(b) + 1]
                    glitch = max(glitch, vdd - min(span) if line == "YB" else max(span))
    return Result(cycles, margins, kept, glitch)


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


def _cycle(w: _Waves, op: Op, edge: float, cycle: float, bits, spans, vdd: float, expected) -> Cycle:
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
    return Cycle(op, output, expected, max(changes, default=None), split, residue)


def input_times(corner: str = "TT", cols: int = 32, vdd: float = 0.7, step: float = 5.0,
                level: str = "nominal") -> dict[str, tuple[float, float]]:
    """(setup, hold) of each group of inputs in ps, rounded up to `step`: the closest that data may change
    before and after the clock edge without the register failing or being more than 3 ps late."""
    edge, late, n_bits = 300.0, 3.0, cols // MUX
    offsets = [step * i for i in range(-round(10 / step), round(60 / step) + 1)]
    n = control.Netlist("plain", ("ck", "d", "qn"))
    n.add("DFFHQNx1", "qn", "ck", "d")
    r = control.Netlist("resettable", ("ck", "d", "qn"))
    r.add("DFFASRHQNx1", "qn", CLK="ck", D="d", RESETn="VDD", SETn="VDD")
    tree = control.Netlist("tree", ("clk", "ck"))
    tree.add("BUFx4f", "ck", "clk")
    d = _Deck(vdd, level)
    d.add(control.spice_cells(n, r, tree, extracted=level != "low"), n.spice(), r.spice(), tree.spice())
    d.source("clk", [(0, 0), (90, 0), (110, 1), (190, 1), (210, 0), (edge - SLEW / 2, 0), (edge + SLEW / 2, 1)])
    d.x("tree", "clk", "ck")
    d.routed("ck", "ckd", TO_DATA)
    d.ladder("ckd", "ck", n_bits, BIT * per_um(process(level).m123, 18), BIT * ROUTED[level])
    for b in range(n_bits):
        d.x("plain", f"ck_{b}", "vss", f"load{b}")
    # copies of the clock without load, so that they can drive as many registers as needed
    clocks = {"clk": "clk", "near": "ck_0", "far": f"ck_{n_bits - 1}"}
    d.add(*(f"e{name} e{name} 0 {node} 0 1" for name, node in clocks.items()))
    kinds = {("addr_in, we_in", "plain", "clk"), ("ce_in", "resettable", "clk"),
             ("wd_in", "plain", "near"), ("wd_in", "plain", "far")}
    nodes = {}
    for new in (0, 1):
        for i, x in enumerate(offsets):
            s, h = f"ds{new}_{i}", f"dh{new}_{i}"
            d.source(s, [(0, 1 - new), (edge - x - SLEW / 2, 1 - new), (edge - x + SLEW / 2, new)])
            d.source(h, [(0, 1 - new), (edge - 90, 1 - new), (edge - 70, new),
                         (edge + x - SLEW / 2, new), (edge + x + SLEW / 2, 1 - new)])
            for k, (_, cell, clock) in enumerate(sorted(kinds)):
                for what, data in (("setup", s), ("hold", h)):
                    out = nodes[k, what, new, i] = f"q{k}{what}{new}_{i}"
                    d.x(cell, f"e{clock}", data, out)
    names = list(nodes.values())
    stop = edge + 150
    w = _Waves(ngspice.run("\n".join(d.lines), {"tran": (f"tran 1p {stop}p", [f"v({n})" for n in names])},
                           corner, timeout=300)["tran"], names)

    def arrives(key) -> float:
        node, new = nodes[key], key[2]
        t = w.crossings(node, vdd / 2, not new, edge, stop)
        return t[0] if len(t) == 1 and abs(w.at(node, stop) - vdd * (1 - new)) < 0.1 * vdd else float("inf")

    out: dict[str, tuple[float, float]] = {}
    for k, (name, _, _) in enumerate(sorted(kinds)):
        worst = []
        for what in ("setup", "hold"):
            need = []
            for new in (0, 1):
                limit = arrives((k, "setup", new, len(offsets) - 1)) + late
                bad = [i for i in range(len(offsets)) if arrives((k, what, new, i)) > limit]
                need.append(offsets[max(bad) + 1] if bad and max(bad) + 1 < len(offsets) else
                            float("inf") if bad else offsets[0])
            worst.append(max(need))
        old = out.get(name, (float("-inf"),) * 2)
        out[name] = (max(old[0], worst[0]), max(old[1], worst[1]))
    return out
