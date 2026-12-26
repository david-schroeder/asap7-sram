"""Simulate whole clock cycles of a macro with banks: one array per bank as in access.py, with the logic of banks.py,
and the wires between the banks.

What is modelled besides access.py
  * clk, ce_in, we_in, addr_in and wd_in come from the left edge, each on an M4 line past all banks. The lines that
    pick one of 4 banks are double, and the one for clk is 312 nm wide.
  * With `trunk`, the wide M3 lines at the left edge between the pins and a channel, which a macro of 3 or 4 arrays per
    bank has. Its two channels do not see each other's loads as long as the pins are driven well.
  * The lines of each bank and bit to the gate in the last bank.
  * With `full`, only these banks have an array. The others do not drive anything, and the last one still has its
    output gates. That is enough for the delay of one bank, and saves most of the time.

What is not: the other arrays of a bank, which only load clk and the inputs, and coupling between lines.
"""
import re
from dataclasses import dataclass, replace

from .. import banks, control
from ..banks import Bank
from ..circuits import MUX
from ..control import Timing
from ..pex.process import per_um, process
from ..pex.wires import LENGTHS
from . import access, ngspice
from .access import HOLD, KEPT, ROUTED, SETUP, SLEW, START, TAIL, Op

SECTIONS = 3  # of the wire model per array that a line passes
CLK_WIDTH = 312  # nm
TRUNK, CLK_TRUNK = 72, 432  # nm, widths of the M3 between two channels, as in macro_layout/assembly.py
OFF_INPUT = 0.7  # fF of the AOI21x1 on `off` in every bit slice that is not modelled
INPUT = 2.0  # fF that an array puts on ce, we and every address bit, and
CLK_INPUT = 12.0  # on clk


@dataclass(frozen=True)
class Cycle:
    op: Op
    output: int | None  # rd_out until KEPT after the next clock edge, modelled bits only; None if one is not clear
    expected: int | None  # None if nothing has been read yet
    first: float | None  # ps from the clock edge to the first and to the last change of an output
    delay: float | None

    @property
    def ok(self) -> bool:
        return self.output is not None and self.expected in (None, self.output)


@dataclass(frozen=True)
class Result:
    cycles: list[Cycle]
    kept: bool  # every modelled cell of every full bank holds what it should at the end
    stray: float  # V, the most on a wordline of a bank while another one is addressed or ce_in is low

    @property
    def ok(self) -> bool:
        return self.kept and self.stray < access.THRESHOLD and all(c.ok for c in self.cycles)


def _bank_circuit(d: access._Deck, bank: Bank, rows: int, cols: int, bits: tuple[int, ...], logic: control.Netlist,
                  memory: dict[int, int], flip: bool, wires: dict[str, float], lvt: bool, mask: int | None) -> str:
    """Adds the subcircuits of a bank and its start values. Returns its pins, which are also the nodes to connect."""
    own = access._Deck(d.vdd, d.level)
    own.lines = []
    bit_slice = banks.bit_slice(bank, lvt, mask == 1)
    access._circuit(own, rows, cols, bits, logic, memory, flip, wires, lvt, mask, bit_slice)
    own.add(f"coff off 0 {(access._um('off', wires) + cols * 0.216) * ROUTED[d.level]}f",
            f"coff_loads off 0 {(cols // MUX - len(bits)) * OFF_INPUT}f")
    inputs = [p for p in logic.pins if re.fullmatch(r"clk|ce|we|addr\d+", p)]
    lines = [p for p in bit_slice.pins if p.startswith("line")]
    pins = " ".join([*inputs, *_data(bits, mask), *(f"{p}{b}" for p in lines for b in bits),
                     *(f"rd{b}" for b in bits if bank.last)])

    inside, body = False, []
    for line in "\n".join(own.lines).splitlines():
        # both netlists are different in every bank
        line = re.sub(r"(?<=\s)(control|bit_slice)(?=\s|$)", rf"\1_{bank.index}", line)
        inside = inside or line.startswith(".subckt")
        if inside:
            d.add(line)
        elif line.startswith(".ic"):
            d.add(line.replace("v(", f"v(xbank{bank.index}."))
        else:
            body.append(line)
        inside = inside and not line.startswith(".ends")
    d.add(f".subckt bank{bank.index} {pins} vdd vss", *body, f".ends bank{bank.index}")
    return pins


def _data(bits: tuple[int, ...], mask: int | None) -> list[str]:
    """The inputs of the modelled bits. `mask` is how many bits share a bit of the write mask."""
    return [*(f"wd{b}" for b in bits), *(f"mask{j}" for j in sorted({b // mask for b in bits} if mask else ()))]


def _input_wires(d: access._Deck, inputs: list[str], count: int, level: str, pitch: float, trunk: float,
                 mask: int | None = None) -> None:
    """From each pin past all banks. Bank k is at the node with _k at the end. What belongs to a single bit comes in
    beside its array and not through the trunk."""
    ohm, m4 = {w: per_um(process(level).m4, w) for w in (24, CLK_WIDTH)}, ROUTED[level]
    upper = [f"addr{i}" for i in _upper(inputs, count)]
    for name in inputs:
        tracks = 2 if count > 2 and name in ("ce", *upper) else 1
        node = name
        if trunk and not name.startswith(("wd", "mask") if mask == 1 else "wd"):
            width = CLK_TRUNK if name == "clk" else TRUNK
            d.wire(node, node := f"{name}_trunk", trunk * per_um(process(level).m123, width), trunk * m4)
        for k in range(count):
            um = pitch * (k > 0 or 0.5)
            d.wire(node, f"{name}_{k}", um * ohm[CLK_WIDTH if name == "clk" else 24] / tracks, um * m4 * tracks)
            node = f"{name}_{k}"


def _upper(inputs: list[str], count: int) -> range:
    """Which address bits pick the bank."""
    bits = sum(n.startswith("addr") for n in inputs)
    return range(bits - Bank(0, count).address_bits, bits)


def _clock(cycles: int, cycle: float, high: float = 0.5) -> list[tuple[float, float]]:
    points = [(0.0, 0.0)]
    for i in range(cycles):
        for t, v in ((START + i * cycle, 1), (START + (i + high) * cycle, 0)):
            points += [(t - SLEW / 2, 1 - v), (t + SLEW / 2, v)]
    return points


def _without_repeats(lines: list[str]) -> list[str]:
    """Every subcircuit once, because the banks share most of theirs."""
    out, seen, block = [], set(), None
    for line in "\n".join(lines).splitlines():
        if line.startswith(".subckt"):
            block, name = [], line.split()[1]
        (out if block is None else block).append(line)
        if line.startswith(".ends"):
            if name not in seen:
                out += block
            seen.add(name)
            block = None
    return out


def simulate(ops: list[Op], corner: str = "TT", cycle: float = 400.0, count: int = 2, rows: int = 16, cols: int = 8,
             bits: tuple[int, ...] | None = None, full: tuple[int, ...] | None = None, timing: Timing | None = None,
             vdd: float = 0.7, memory: dict[int, int] | None = None, flip: bool = False, setup: float = SETUP,
             hold: float = HOLD, level: str = "nominal", wires: dict[str, float] = LENGTHS, pitch: float = 5.6,
             lvt: bool = True, logic: dict[int, control.Netlist] | None = None, mask: int | None = None,
             high: float = 0.5, trunk: float = 0.0) -> Result:
    """Run `ops`, one per clock cycle of `cycle` ps. Their addresses are those of the macro. As in access.simulate only
    the first and the last row of a bank can be addressed. `pitch` is the width of an array in um, `logic` replaces
    the control logic of some banks, `mask` and `high` are those of access.simulate, and `trunk` is how many um the pins
    are away from the channel."""
    n_bits, words, per_bank = cols // MUX, MUX * rows * count, MUX * rows
    bits = (0, n_bits - 1) if bits is None else bits
    full = tuple(range(count)) if full is None else full
    real, modelled = (0, rows - 1), sum(1 << b for b in bits)
    if any(op.addr % per_bank // MUX not in real or op.addr // per_bank not in full for op in ops):
        raise ValueError(f"only the addresses of rows {real} in the banks {full} have real cells")
    memory = {per_bank * k + MUX * r + c: 0 for k in full for r in real for c in range(MUX)} | (memory or {})
    d = access._Deck(vdd, level)
    address_bits, ohm = words.bit_length() - 1, per_um(process(level).m4, 24)
    inputs = ["clk", "ce", "we", *(f"addr{i}" for i in range(address_bits)), *_data(bits, mask)]
    timing = timing or control.timing(rows, cols)
    _input_wires(d, inputs, count, level, pitch, trunk, mask)
    for k in range(count):
        bank = Bank(k, count)
        if k in full:
            own = {a - per_bank * k: v for a, v in memory.items() if a // per_bank == k}
            n = (logic or {}).get(k) or banks.control_logic(rows, bank, timing, lvt, cols)
            pins = _bank_circuit(d, bank, rows, cols, bits, n, own, flip, wires, lvt, mask).split()
            nodes = [f"{p}_{k}" if p in inputs else f"{p}_end" if p.startswith("line") and p[4] != str(k) else p
                     for p in pins]
            d.add(f"xbank{k} {' '.join(nodes)} vdd vss bank{k}")
        elif bank.last:
            d.add(control.spice_cells(gates := banks.bit_slice(bank, lvt), extracted=level != "low"),
                  gates.spice(access._inside(gates, wires, level)))
            for b in bits:
                d.x("bit_slice", "vss", "vss", f"unused{b}", "vdd", "vdd", "vdd",
                    *(f"{p}{b}_end" for p in bank.ending()), f"rd{b}")
                d.add(f"crd{b} rd{b} 0 {access.RD_LOAD}f")
        for b in () if bank.last else bits:
            node = f"line{k}{b}"
            if k not in full:
                d.add(f"r{node} vdd {node} 1")
            pieces = SECTIONS * (count - 1 - k)
            for i in range(pieces):
                end = f"{node}_end" if i == pieces - 1 else f"{node}_{i}"
                d.wire(node if i == 0 else f"{node}_{i - 1}", end, pitch / SECTIONS * ohm,
                       pitch / SECTIONS * ROUTED[level])

    stop = START + len(ops) * cycle + TAIL
    d.source("clk", _clock(len(ops), cycle, high))
    values = {"ce": lambda op: int(op.ce), "we": lambda op: int(op.we),
              **{f"addr{i}": lambda op, i=i: op.addr >> i & 1 for i in range(address_bits)},
              **{f"wd{b}": lambda op, b=b: op.data >> b & 1 for b in bits},
              **{n: lambda op, j=int(n[4:]): op.mask >> j & 1 for n in _data(bits, mask) if n.startswith("mask")}}
    for name, value in values.items():
        d.source(name, access._wave(ops, value, cycle, setup, hold))

    wordlines = {k: [f"xbank{k}.wl{r}_{bits[0]}" for r in real] for k in full}
    cells = [f"xbank{k}.{q}{r}_{b}_{c}" for k in full for r in real for b in bits for c in range(MUX)
             for q in ("q", "qb")]
    nodes = [*(f"rd{b}" for b in bits), *(n for names in wordlines.values() for n in names), *cells]
    res = ngspice.run("\n".join(_without_repeats(d.lines)), {"tran": (f"tran 1p {stop}p", [f"v({n})" for n in nodes])},
                      corner, timeout=1500)["tran"]
    w = access._Waves(res, nodes)
    if w.t[-1] < stop - 1:
        raise RuntimeError(f"the simulation stopped at {w.t[-1]:.0f} ps of {stop:.0f} ps")

    cycles, last_word, stray = [], None, 0.0
    for i, op in enumerate(ops):
        edge = START + i * cycle
        end = edge + cycle + KEPT
        expected = memory[op.addr] & modelled if op.ce else last_word
        if op.ce and op.we:
            memory[op.addr] = access.written(op, memory[op.addr], n_bits, mask)
        volts = {b: w.at(f"rd{b}", end) for b in bits}
        clear = all(not 0.1 * vdd < v < 0.9 * vdd for v in volts.values())
        changes = [t - edge for b in bits for rising in (True, False)
                   for t in w.crossings(f"rd{b}", vdd / 2, rising, edge + KEPT, end)]
        cycles.append(Cycle(op, sum((v > vdd / 2) << b for b, v in volts.items()) if clear else None, expected,
                            min(changes, default=None), max(changes, default=None)))
        last_word = expected
        for k, names in wordlines.items():
            if not op.ce or op.addr // per_bank != k:  # an access before may still end at the start of the cycle
                stray = max(stray, *(max(w.v[n][w.index(edge + KEPT):w.index(edge + cycle) + 1]) for n in names))
    kept = all((w.at(f"xbank{k}.q{r}_{b}_{c}", stop) - w.at(f"xbank{k}.qb{r}_{b}_{c}", stop))
               * (1 if memory[per_bank * k + MUX * r + c] >> b & 1 else -1) > 0.9 * vdd
               for k in full for r in real for b in bits for c in range(MUX))
    return Result(cycles, kept, stray)


@dataclass(frozen=True)
class Selected:
    start: float | None  # ps from the clock edge at the pin to ACT in the addressed bank
    shown: bool  # after each cycle the bank last addressed shows its data, and no other one
    alone: bool  # an access only starts in the addressed bank

    @property
    def ok(self) -> bool:
        return self.start is not None and self.shown and self.alone


def select(corner: str = "TT", bank: int = 0, count: int = 4, rows: int = 16, cols: int = 64, halves: int = 2,
           pitch: float = 10.75, setup: float = SETUP, hold: float = HOLD, cycle: float = 420.0, vdd: float = 0.7,
           level: str = "nominal", wires: dict[str, float] = LENGTHS, lvt: bool = True,
           logic: control.Netlist | None = None, trunk: float = 0.0) -> Selected:
    """Only the control logic of one array, with the wires from the pins and the other arrays of the same channel as
    loads on them: `halves` rows of arrays, and `trunk` um of M3 from the pins to the channel. In turn
    `bank` is addressed, no bank at all, and another bank whose number differs in one bit. This finds the setup and
    hold time of ce and the upper address bits much faster than whole accesses."""
    d = access._Deck(vdd, level)
    logic = logic or banks.control_logic(rows, Bank(bank, count), control.timing(rows, cols), lvt, cols)
    d.add(control.spice_cells(logic, extracted=level != "low"),
          replace(logic, name="control").spice(access._inside(logic, wires, level)))
    inputs = [p for p in logic.pins if re.fullmatch(r"clk|ce|we|addr\d+", p)]
    upper = _upper(inputs, count)
    _input_wires(d, inputs, count, level, pitch, trunk)
    for name in inputs:
        for k in range(count):
            load = CLK_INPUT if name == "clk" else INPUT
            d.add(f"cin_{name}_{k} {name}_{k} 0 {load * (halves - (k == bank and name != 'clk'))}f")
    d.routed(f"clk_{bank}", "ck", max(access._um("clk", wires) - cols // MUX * access.BIT, 0) / 2)  # as in _Deck.clock
    nodes = {p: f"{p}_{bank}" for p in inputs} | {"clk": "ck"}
    d.add(f"xcontrol {' '.join(nodes.get(p, p) for p in logic.pins)} vdd vss control",
          f".ic v(xcontrol.act)=0 v(xcontrol.actn)={vdd}",
          f"coff off 0 {cols * 0.216 * ROUTED[level] + cols // MUX * OFF_INPUT}f")

    others = [bank ^ 1 << i for i in range(len(upper))]
    order = [bank, None, others[0], None, bank, others[-1]]
    ops = [Op(addr=(bank if k is None else k) << upper[0], ce=k is not None) for k in order]
    stop = START + len(ops) * cycle
    d.source("clk", _clock(len(ops), cycle))
    d.source("ce", access._wave(ops, lambda op: int(op.ce), cycle, setup, hold))
    d.source("we", [(0.0, 0.0)])
    for i in range(sum(p.startswith("addr") for p in inputs)):
        d.source(f"addr{i}", access._wave(ops, lambda op, i=i: op.addr >> i & 1, cycle, setup, hold))
    act, off = "xcontrol.act", "off"
    res = ngspice.run("\n".join(d.lines), {"tran": (f"tran 1p {stop}p", [f"v({n})" for n in (act, off)])}, corner,
                      timeout=600)["tran"]
    w = access._Waves(res, [act, off])

    starts, shown, alone, last = [], True, True, None
    for i, k in enumerate(order):
        edge = START + i * cycle
        last = last if k is None else k
        if k == bank:
            starts += [t - edge for t in w.crossings(act, vdd / 2, True, edge, edge + cycle / 2)[:1]] or [None]
        else:
            alone &= max(w.v[act][w.index(edge):w.index(edge + cycle - 1) + 1]) < access.THRESHOLD
        v = w.at(off, edge + cycle - setup)
        shown &= v < 0.1 * vdd if last == bank else v > 0.9 * vdd
    return Selected(None if None in starts else max(starts), shown, alone)
