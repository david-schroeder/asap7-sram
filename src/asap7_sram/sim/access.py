"""Simulate whole clock cycles of a macro: the control logic of control.py, the circuits in circuits.py and
the bitcells they address, all as transistors.

What is modelled
  * The control logic with all its cells, all columns of the bits in `bits`, and the wordline drivers of all rows
    that share an address line with an addressed one. The other bits only load the wordlines, control lines and
    clock with their gates. That gives the times of a model with everything in it within 1 ps, and the split on the
    sense lines within 2 mV.
  * Two rows of real cells: the first, at the far end of the bitlines, and the last, next to the column
    circuits. The off pass-gates of the other rows are lumped into transistors along the bitlines.
  * Resistance and capacitance of all lines and circuits of the data path as in path.py, from pex/values.py.
    Bit 0 and the last row are nearest to the control logic.
  * The capacitance inside the control logic's cells, from the PDK's own extraction, except at level "low".
  * The control logic's wires, each with its length in the first macro and the values of an average wire.
  * An offset of path.OFFSET in every sense amplifier. It is against a 1 in even bits and against a 0 in odd
    ones, or the other way round with flip=True.

What is not
  * No coupling between lines that switch, no resistance inside the control logic's cells, no mismatch
    besides the offset.
  * Wires of nets that the first macro does not have. They are guesses, see _um.
"""
import bisect
from collections import Counter
from dataclasses import dataclass
from itertools import product

from .. import control, macro
from ..cells.wl_driver import LongWlDriver, driver
from ..circuits import MASKED_WRITE_DRIVER, MUX, PRECHARGE, READ_MUX, SENSE_AMP, WRITE_MUX
from ..pex.process import per_um, process
from ..pex.values import values
from ..pex.wires import HOOKED, LENGTHS
from . import ngspice, path

# fF per um by level: an average signal wire in the ASAP7 platform of OpenROAD-flow-scripts (setRC.tcl), times
# what process.py makes of the same capacitance tables. An extraction of the first macro gives 0.08 to 0.13
ROUTED = {"low": 0.121, "nominal": 0.139, "high": 0.173}
JOINT = {"low": 40.0, "nominal": 120.0, "high": 250.0}  # ohm of the vias and contacts at each end of a wire
HOOK = 0.25  # of JOINT, for a line that starts on several vias
LOCAL = 1.0  # um, a wire of the control logic that the first macro does not have
BIT = MUX * 0.216  # um, the clock's way past one bit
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
        """One of the wires that the router makes, 18 nm wide on M2 or M3, up to where another line takes over."""
        self.wire(a, b, *_routed(um, self.level))

    def ladder(self, source: str, name: str, count: int, ohm: float, fF: float) -> None:
        """Line from `source` past the nodes name_0 .. name_{count - 1}, with `ohm` and `fF` between two."""
        nodes = [source, *(f"{name}_{i}" for i in range(count))]
        for a, b in zip(nodes, nodes[1:]):
            self.wire(a, b, ohm, fF)

    def clock(self, n_bits: int, wires: dict[str, float]) -> None:
        """clk to the control logic at the node ck, and past the data registers of all bits, ck_0, ck_1, ..."""
        self.routed("clk", "ck", max(_um("clk", wires) - n_bits * BIT, 0) / 2)
        self.routed("clk", "ck_in", LOCAL)
        self.ladder("ck_in", "ck", n_bits, BIT * per_um(process(self.level).m123, 18), BIT * ROUTED[self.level])

    def source(self, name: str, points: list[tuple[float, float]]) -> None:
        self.add(f"v{name} {name} 0 pwl({' '.join(f'{t:.6g}p {self.vdd * v:.6g}' for t, v in points)})")


def _um(net: str, wires: dict[str, float]) -> float:
    """Length of a net, or of the longest that has the same name but for its number, or LOCAL."""
    kind = net.rstrip("0123456789")
    return wires.get(net) or max((um for n, um in wires.items() if n.rstrip("0123456789") == kind != net),
                                 default=LOCAL)


def _routed(um: float, level: str, joints: int = 1) -> tuple[float, float]:
    """(ohm, fF) of a wire with the joints at one or both ends."""
    return um * per_um(process(level).m123, 18) + joints * JOINT[level], um * ROUTED[level]


def _inside(n: control.Netlist, wires: dict[str, float], level: str) -> dict[str, tuple[float, float]]:
    """(ohm, fF) of all wires between the cells of a netlist. Where a net has several inputs they are spread over
    its length, and see half of its resistance."""
    ends, out = Counter(net for g in n.gates for net in g.nets.values()), {}
    for net in n.internal():
        um = _um(net, wires)
        ohm, _ = _routed(um if ends[net] == 2 else um / 2, level, joints=2)
        out[net] = ohm, um * ROUTED[level]
    return out


def _rows(rows: int, real: tuple[int, int]) -> list[int]:
    """Those that share XA or XB with a row in `real`. On the lines of all others nothing ever switches."""
    a, _ = macro.predecode(rows)
    return [r for r in range(rows) if any(r % a == n % a or r // a == n // a for n in real)]


def _clock_load(bit_slice: control.Netlist, extracted: bool) -> str:
    """Subcircuit of what a bit's registers put on clk: the first inverter in each, and the wires inside the cell."""
    out = [".subckt clock_load CLK VDD VSS"]
    for k, cell in enumerate(g.cell for g in bit_slice.gates if g.nets.get("CLK") == "clk"):
        text = control.extracted_cell(cell) if extracted else control.library()[cell].spice()
        words = [w for w in map(str.split, text.splitlines()) if w[0][0] in "NC" and "CLK" in w[1:4]]
        inverter = {n for w in words if w[0][0] == "N" for n in w[1:4]}
        for name, *nets, last in ((w[0], *w[1:4], w[4:]) if w[0][0] == "N" else (*w[:3], w[3:]) for w in words):
            nets = [n if n in ("CLK", "VDD", "VSS") else f"inner{k}" if n in inverter else "0" for n in nets]
            out.append(" ".join((f"{name}_{k}", *nets, *last)))
    return "\n".join([*out, ".ends"])


def _loads(d: _Deck, b: int, real: tuple[int, int], v: dict[str, float]) -> None:
    """Bit `b` as nothing but the gates on its lines, and what they switch as far as that matters for their load."""
    def mos(model: str, drain: str, gate: str, source: str, fins: int) -> None:
        bulk = "vss" if model[0] == "n" else "vdd"
        d.add(f"nload{d.name()} {drain} {gate} {source} {bulk} 0 {model} l=20n nfin={fins}")

    lines = [("PCHB", PRECHARGE, "PCHB", MUX)]
    lines += [(f"{pin}{c}", circuit, pin, 1) for c in range(MUX)
              for pin, circuit in (("YB", READ_MUX), ("WY", WRITE_MUX))]
    for line, circuit, pin, count in lines:
        on = [m for m in circuit.devices if m.g == pin]
        mos(on[0].model, "vdd", f"{line}_{b}", "vdd", count * sum(m.nfin for m in on))
    d.x("sense_amp", f"rdl{b}", "vdd", f"SAE_{b}", f"SPCB_{b}")  # it finds a 0
    d.add(f"crdl{b} rdl{b} 0 {v['rdl'] + v['rdl_rdlb']}f")
    d.x("clock_load", f"ck_{b}")
    for r in real:  # pass-gates, those on one side of the cells with a 0 behind them
        gate, low = f"wl{r}_{b}g", f"q{r}_{b}"
        d.wire(f"wl{r}_{b}", gate, v["cell_wl_ohm"] / MUX, MUX * 2 * (v["q_wl"] + v["bl_wl"]))
        mos("nmos_sram", "vdd", gate, "vdd", MUX)
        mos("nmos_sram", "vdd", gate, low, MUX)
        mos("nmos_sram", low, "vdd", "vss", MUX)


def _shared_masks(d: _Deck, bits: tuple[int, ...], n_bits: int, mask: int, wires: dict[str, float],
                  v: dict[str, float]) -> None:
    """The registers of mask bits that several bits share, with the write drivers that are not modelled as gates."""
    gates = [m for m in MASKED_WRITE_DRIVER.devices if m.g == "WM"]
    um = max(_um("WM", wires), (mask - 1) * BIT)
    for j in range(n_bits // mask):
        real = [b for b in bits if b // mask == j]
        d.x("mask_slice", f"ck_{j * mask}", f"mask{j}" if real else "vdd", f"WMc{j}")
        d.add(f"cwm{j} WMc{j} 0 {um * ROUTED[d.level] + (mask - len(real)) * v['masked_wm']}f")
        for model, bulk in (("nmos", "vss"), ("pmos", "vdd")):
            fins = sum(m.nfin for m in gates if m.model.startswith(model)) * (mask - len(real))
            name = next(m.model for m in gates if m.model.startswith(model))
            if fins:
                d.add(f"nwm{model}{j} {bulk} WMc{j} {bulk} {bulk} 0 {name} l=20n nfin={fins}")
        for b in real:  # the far end of the line
            d.wire(f"WMc{j}", f"WM{b}", _routed(um, d.level)[0], 0)


def _wave(ops: list[Op], value, cycle: float, setup: float, hold: float) -> list[tuple[float, float]]:
    """An input that is right only from `setup` before to `hold` after each edge, and inverted between."""
    points = [(0.0, 1 - value(ops[0]))]
    for i, op in enumerate(ops):
        edge, v = START + i * cycle, value(op)
        for t, level in ((edge - setup, v), (edge + hold, 1 - v)):
            if level != points[-1][1]:
                points += [(t - SLEW / 2, points[-1][1]), (t + SLEW / 2, level)]
    return points


def _circuit(d: _Deck, rows: int, cols: int, bits: tuple[int, ...], logic: control.Netlist, memory: dict[int, int],
             flip: bool, wires: dict[str, float], lvt: bool, mask: int | None = None,
             bit_slice: control.Netlist | None = None) -> None:
    """The array of a macro. A `bit_slice` of banks.py has further pins; `off` is one node, the others one per bit."""
    n_bits, v, extracted = cols // MUX, values(d.level), d.level != "low"
    bit_slice, writer = bit_slice or control.bit_slice(lvt, mask == 1), "masked_" if mask else ""
    netlists = [logic, bit_slice, *([control.mask_slice(mask)] if mask and mask > 1 else [])]
    d.add(path.block_spice(d.level), path.cell_spice(d.level),
          *(path.amp_spice(d.level, path.OFFSET, b).replace(SENSE_AMP.name, f"{SENSE_AMP.name}{b}") for b in (0, 1)),
          SENSE_AMP.spice(), _clock_load(bit_slice, extracted),
          control.spice_cells(*netlists, extracted=extracted),
          *(n.spice(_inside(n, wires, d.level)) for n in netlists))

    # --- control logic and its lines ---------------------------------------------------------
    outputs = [p for p in logic.pins if p.isupper()]
    pins = {"clk": "ck", **{p: f"c_{p}" for p in outputs}}
    d.add(f"xcontrol {' '.join(pins.get(p, p) for p in logic.pins)} vdd vss control")
    for g in logic.gates:  # start with ACT low, whatever the flip-flops do on their own
        if g.cell.startswith("DFF"):
            d.add(f".ic v(xcontrol.x{g.name}.{control.state_net(g.cell, extracted)})=0")
    d.add(f".ic v(xcontrol.act)=0 v(xcontrol.actn)={d.vdd}")
    for p in outputs:
        um = _um(p, wires)
        if p in HOOKED:
            d.wire(f"c_{p}", p, um * per_um(process(d.level).m123, HOOKED[p]) + HOOK * JOINT[d.level],
                   um * ROUTED[d.level] * HOOKED[p] / 18)
        else:
            d.routed(f"c_{p}", p, um)
        kind = p.rstrip("0123456789").lower()
        if kind == "xa" and driver(rows) is LongWlDriver:
            d.ladder(p, p, rows, v["xa_m4_ohm"], v["xa_m4"])
            continue
        d.add(f"cend{p} {p} 0 {v[f'{kind}_end']}f")
        if kind in ("xa", "xb"):
            d.ladder(p, p, rows, v["bl_ohm"], v[kind])
        else:
            d.wire(p, f"{p}_in", v[f"{kind}_lead_ohm"], 0)
            d.ladder(f"{p}_in", p, n_bits, v[f"{kind}_ohm"], v[kind])
    d.clock(n_bits, wires)

    # --- rows. XA and XB arrive from the last row's side ---------------------------------------
    real = (0, rows - 1)
    a, _ = macro.predecode(rows)
    wordline = v["wl"] - 2 * v["q_wl"] - 2 * v["bl_wl"]  # full cells bring the rest
    for r in _rows(rows, real):
        near = rows - 1 - r
        xa, xb = f"XA{r % a}_{near}", f"XB{r // a}_{near}"
        d.x("wl_driver", xa, xb, f"wl{r}")
        if driver(rows) is not LongWlDriver:
            d.add(f"cxa{r} {xa} 0 {v['xa_load']}f")
        d.add(f"cxb{r} {xb} 0 {v['xb_load']}f")
        if r in real:
            d.wire(f"wl{r}", f"wl{r}_in", v["wl_lead_ohm"], v["wl_end"] + 2 * v["wl"])  # with both dummy cells
            d.ladder(f"wl{r}_in", f"wl{r}", n_bits, MUX * v["wl_ohm"], MUX * wordline)
        else:
            d.wire(f"wl{r}", f"wl{r}_0", v["wl_lead_ohm"], v["wl_end"] + (cols + 2) * v["wl"])

    if mask and mask > 1:
        _shared_masks(d, bits, n_bits, mask, wires, v)
    for b in range(n_bits):
        if b not in bits:
            _loads(d, b, real, v)
            continue
        d.x("bit_slice", f"ck_{b}", f"wd{b}", f"Dc{b}", f"rdlc{b}", f"rdlbc{b}",
            *(p if p == "off" else f"{'WMc' if p == 'WM' else p}{b}" for p in bit_slice.pins[5:]))
        if mask == 1:
            d.routed(f"WMc{b}", f"WM{b}", _um("WM", wires))
        for a, z, net in ((f"Dc{b}", f"D{b}", "D"), (f"rdl{b}", f"rdlc{b}", "RDL"), (f"rdlb{b}", f"rdlbc{b}", "RDLB")):
            d.routed(a, z, _um(net, wires))
        if "rd" in bit_slice.pins:
            d.add(f"crd{b} rd{b} 0 {RD_LOAD}f")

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
            d.wire(f"{net}{b}", f"{net}m{b}", v[f"{writer}wdl_ohm"], v[f"{writer}wdl"])
        d.wire(f"D{b}", f"Dw{b}", v[f"{writer}d_ohm"], v[f"{writer}d"])
        if mask:
            d.wire(f"WM{b}", f"WMw{b}", v["masked_wm_ohm"], v["masked_wm"])
        d.x(f"{writer}write_driver", f"Dw{b}", *([f"WMw{b}"] if mask else []), f"wdl{b}", f"wdlb{b}")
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


def written(op: Op, old: int, n_bits: int, mask: int | None) -> int:
    """What a write leaves in a word."""
    picked = sum(1 << b for b in range(n_bits) if not mask or op.mask >> b // mask & 1)
    return op.data & picked | old & ~picked


def simulate(ops: list[Op], corner: str = "TT", cycle: float = 300.0, rows: int = 16, cols: int = 32,
             bits: tuple[int, ...] | None = None, logic: control.Netlist | None = None, vdd: float = 0.7,
             memory: dict[int, int] | None = None, flip: bool = False, setup: float = SETUP,
             hold: float = HOLD, step: float = 1.0, level: str = "nominal", high: float = 0.5,
             wires: dict[str, float] = LENGTHS, lvt: bool = True, mask: int | None = None) -> Result:
    """Run `ops`, one per clock cycle of `cycle` ps. Only the first and the last row can be addressed.
    `memory` is what they hold at the start, by address; `logic` replaces the control logic, and `lvt` puts LVT cells
    on the critical path of the bit slices and of the control logic, if that is not replaced. `level` picks the
    wires, one of pex.process.LEVELS, and `wires` has the length of each in um. `high` is the part of a cycle that
    clk is high. `mask` is how many bits share a bit of the write mask, or None without one."""
    n_bits = cols // MUX
    bits = (0, n_bits - 1) if bits is None else bits
    real = (0, rows - 1)
    if any(op.addr // MUX not in real for op in ops):
        raise ValueError(f"only the addresses of rows {real} have real cells")
    modelled = sum(1 << b for b in bits)
    memory = {MUX * r + c: 0 for r in real for c in range(MUX)} | (memory or {})
    d = _Deck(vdd, level)
    logic = logic or control.control(rows, control.timing(rows, cols), lvt, cols)
    _circuit(d, rows, cols, bits, logic, memory, flip, wires, lvt, mask)

    stop = START + len(ops) * cycle + TAIL
    clock = [(0.0, 0.0)]
    for i in range(len(ops)):
        for t, v in ((START + i * cycle, 1), (START + (i + high) * cycle, 0)):
            clock += [(t - SLEW / 2, 1 - v), (t + SLEW / 2, v)]
    d.source("clk", clock)
    d.source("ce", _wave(ops, lambda op: int(op.ce), cycle, setup, hold))
    d.source("we", _wave(ops, lambda op: int(op.we), cycle, setup, hold))
    for i in range((MUX * rows).bit_length() - 1):
        d.source(f"addr{i}", _wave(ops, lambda op, i=i: op.addr >> i & 1, cycle, setup, hold))
    for b in bits:
        d.source(f"wd{b}", _wave(ops, lambda op, b=b: op.data >> b & 1, cycle, setup, hold))
    for j in sorted({b // mask for b in bits} if mask else ()):
        d.source(f"mask{j}", _wave(ops, lambda op, j=j: op.mask >> j & 1, cycle, setup, hold))

    near, far, others = bits[0], bits[-1], [r for r in _rows(rows, real) if r not in real]
    nodes = [f"{n}_{b}" for b in (near, far) for n in ("PCHB", "SPCB", "SAE", *(f"{x}{c}" for x in ("YB", "WY")
                                                                                for c in range(MUX)))]
    nodes += [f"wl{r}_{b}" for r in real for b in (near, far)] + [f"wl{r}_0" for r in others]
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
    spans["YB"], spans["YB again"] = _around(spans["YB"], [a for a, _ in spans["WL"]])

    cycles, last, written_in_time = [], None, float("inf")
    for i, op in enumerate(ops):
        edge = START + i * cycle
        expected = memory[op.addr] & modelled if op.ce else last
        if op.ce and op.we:
            old, memory[op.addr] = memory[op.addr], written(op, memory[op.addr], n_bits, mask)
            for b in (near, far):
                if (old ^ memory[op.addr]) >> b & 1:
                    written_in_time = min(written_in_time, _write_margin(w, op, b, edge, edge + cycle))
        cycles.append(_cycle(w, op, edge, cycle, bits, spans, vdd, expected))
        last = expected
    accesses = [op for op in ops if op.ce]
    margins = {rule: _margin(spans, *pair, accesses) for rule, pair in RULES.items()} | {WRITTEN: written_in_time}
    kept = all((w.at(f"q{r}_{b}_{c}", stop) - w.at(f"qb{r}_{b}_{c}", stop))
               * (1 if memory[MUX * r + c] >> b & 1 else -1) > 0.9 * vdd
               for r in real for b in bits for c in range(MUX))
    glitch = max([0.0, *(max(w.v[f"wl{r}_0"]) for r in others)])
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


def _write_margin(w: _Waves, op: Op, bit: int, start: float, stop: float) -> float:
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
            residue = max(residue, *(1000 * abs(w.at(f"rdl{b}", opened) - w.at(f"rdlb{b}", opened)) for b in bits))
    return Cycle(op, output, expected, max(changes, default=None), split, residue)


def _input_circuits() -> dict[str, control.Netlist]:
    """What each kind of input goes through before it no longer matters when it changes, with its last pin or
    two as output: a register's QN, the line that an address bit selects when it is 1 or 0, and ACT. The cells
    are those of the control logic."""
    cell = {net: g.cell for g in control.control(16).gates for p, net in g.nets.items() if p in control.OUTPUTS}
    register = control.Netlist("register", ("ck", "d", "qn"))
    register.add(cell["wen"], "qn", "ck", "d")
    address = control.Netlist("address", ("closed", "set", "act", "d", "line1", "line0"))
    address.add(cell["a2"], "a1", CLK="closed", D="d")
    address.add(cell["an2"], "a0", "a1")
    for v in "10":
        address.add(cell["XA0"], f"line{v}", "set", "act", address.add(cell["dec0"], f"dec{v}", f"a{v}", f"a{v}"))
    start = control.Netlist("start", ("clk", "d", "act"))
    start.add(cell["en"], "en", CLK="clk", D="d")
    start.add(cell["set_n"], "set_n", "clk", "en", "VDD")
    start.add(cell["act"], "act", "set_n", "actn")
    start.add(cell["actn"], "actn", "act", "VDD")
    start.add(cell["set"], "set", "set_n")
    start.add(cell["wlen"], "wlen", "act")
    start.add(cell["busy"], "busy", "set_n", "VDD")
    return {n.name: n for n in (register, address, start)}


def input_times(corner: str = "TT", cols: int = 32, vdd: float = 0.7, step: float = 5.0,
                level: str = "nominal") -> dict[str, tuple[float, float]]:
    """(setup, hold) of each group of inputs in ps, rounded up to `step`: the closest that data may change
    before and after the clock edge. Nothing may switch more than 3 ps later than with early data or let go of its
    value, no address line may start to open that should stay closed, and no access may start without ce_in."""
    edge, late, n_bits, logic = 300.0, 3.0, cols // MUX, control.control(16)
    offsets = {"setup": [step * i for i in range(-round(10 / step), round(55 / step) + 1)] + [70.0],
               "hold": [step * i for i in range(round(50 / step) + 1)]}
    circuits, extracted = _input_circuits(), level != "low"
    d = _Deck(vdd, level)
    d.add(control.spice_cells(logic, *circuits.values(), extracted=extracted),
          *(n.spice(_inside(n, LENGTHS, level)) for n in (logic, *circuits.values())))
    first = [(90, 0), (110, 1), (190, 1), (210, 0)]  # an edge that brings the registers into a known state
    d.source("clk", [(0, 0), *first, (edge - SLEW / 2, 0), (edge + SLEW / 2, 1)])
    d.source("once", [(0, 0), (edge - SLEW / 2, 0), (edge + SLEW / 2, 1)])
    d.clock(n_bits, LENGTHS)
    for b in range(n_bits):
        d.x("register", f"ck_{b}", "vss", f"load{b}")
    # The control logic runs one access for the address latches, which close and open with it. All copies get
    # their clocks without loading them.
    d.source("ce", [(0, 0), (240, 0), (250, 1)])
    pins = {"clk": "ck", "ce": "ce"}
    d.add(f"xcontrol {' '.join(pins.get(p, 'vss' if p.islower() else f'c_{p}') for p in logic.pins)} vdd vss control",
          f".ic v(xcontrol.act)=0 v(xcontrol.actn)={vdd}")
    clocks = {"clk": "ck", "once": "once", "near": "ck_0", "far": f"ck_{n_bits - 1}", "closed": "xcontrol.closed",
              "set": "xcontrol.set", "act": "xcontrol.act"}
    d.add(*(f"e{name} e{name} 0 {node} 0 1" for name, node in clocks.items()))
    kinds = [("we_in", "register", ("clk",)), ("wd_in", "register", ("near",)), ("wd_in", "register", ("far",)),
             ("addr_in", "address", ("closed", "set", "act")), ("ce_in", "start", ("once",))]
    nodes = {}
    for new, what in product((0, 1), offsets):
        for i, x in enumerate(offsets[what]):
            net = f"d{what}{new}_{i}"
            d.source(net, [(0, 1 - new), *(
                [(edge - x - SLEW / 2, 1 - new), (edge - x + SLEW / 2, new)] if what == "setup" else
                [(edge - 90, 1 - new), (edge - 70, new), (edge + x - SLEW / 2, new), (edge + x + SLEW / 2, 1 - new)])])
            for k, (_, circuit, clock) in enumerate(kinds):
                outs = nodes[k, what, new, i] = [f"q{k}{what}{new}_{i}_{o}" for o in range(1 + (circuit == "address"))]
                name = d.x(circuit, *(f"e{c}" for c in clock), net, *outs)
                if circuit == "start":
                    d.add(f".ic v({name}.act)=0 v({name}.actn)={vdd}")
    names = [n for outs in nodes.values() for n in outs]
    stop = edge + 200  # long enough for an address latch or ACT to let go of what it holds
    w = _Waves(ngspice.run("\n".join(d.lines), {"tran": (f"tran 1p {stop}p", [f"v({n})" for n in names])},
                           corner, timeout=600)["tran"], names)

    def arrives(key) -> float:
        """When the output has reacted for good, or inf."""
        k, _, new, _ = key
        switching, rising, quiet = nodes[key][0], bool(new), None
        if kinds[k][1] == "register":
            rising = not new  # QN
        elif kinds[k][1] == "address":  # line1, line0
            switching, rising, quiet = nodes[key][1 - new], True, nodes[key][new]
        elif not new:
            switching, quiet = None, nodes[key][0]
        if quiet and max(w.v[quiet][w.index(edge - 60):]) > THRESHOLD:
            return float("inf")
        if switching is None:
            return 0.0
        there, back = (w.crossings(switching, vdd / 2, r, edge - 60, stop) for r in (rising, not rising))
        return there[0] if len(there) == 1 and not back else float("inf")

    out: dict[str, tuple[float, float]] = {}
    for k, (name, _, _) in enumerate(kinds):
        worst = []
        for what in ("setup", "hold"):
            need = []
            for new in (0, 1):
                limit = arrives((k, "setup", new, len(offsets["setup"]) - 1)) + late
                x = offsets[what]
                bad = [i for i in range(len(x)) if arrives((k, what, new, i)) > min(limit, stop)]
                need.append(x[max(bad) + 1] if bad and max(bad) + 1 < len(x) else float("inf") if bad else x[0])
            worst.append(max(need))
        old = out.get(name, (float("-inf"),) * 2)
        out[name] = (max(old[0], worst[0]), max(old[1], worst[1]))
    return out
