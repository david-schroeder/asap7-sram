"""Control logic of a macro as a netlist of standard cells: input registers, address decoders, the timing
of one access, and the output latches.

The macro behaves like the FakeRAM models of OpenROAD-flow-scripts. Everything starts at a rising edge of
clk. With ce_in high the word at addr_in goes to rd_out, and with we_in high it is then replaced by wd_in.
So rd_out shows the old word during a write. With ce_in low nothing happens and rd_out keeps its value,
where FakeRAM makes it unknown.

One access
  * The edge sets a flip-flop, ACT, if ce_in is high. A delay chain resets it when the access is over, so
    the length of the clock's high phase does not matter.
  * ACT turns the precharge off, and one gate later WLEN opens the wordline and the read mux.
  * SENSE rises after the first part of the chain. It closes the read mux and then, in a write, opens the
    write mux. AMPLIFY follows two gates later and starts the sense amplifiers, which set the output latches.
  * DONE rises one gate after SENSE and resets ACT. That closes the wordline and the muxes and stops the
    sense amplifiers. The precharge waits for HOLD, a delayed copy of WLEN.
Every two-input gate of the chain gets ACT as well, so the chain is ready again soon after ACT has fallen.
The clock period has to be long enough for the precharge between two accesses. If it is much too short, ACT
is still being reset at the next edge, and that access is skipped.

Why a delay chain and not a replica bitline: at 16 rows most of the time up to SAE is spent in gates, which
the chain follows. The sense lines are 143 to 157 mV apart at SAE over TT, SS and FF at 0.7 V, 111 mV or more with
the pessimistic wires of pex, and 116 mV at SS and 0.63 V; the assumed offset of the amplifier is 30 mV. A replica
would shorten the access at FF by a few ps, and it needs its own column in the array. More rows change that. The
default Timing fits 16 rows only: with 64 rows it fails.

clk runs to every register without a buffer. One in front of the data registers would make wd_in need more hold
than the 50 ps that FakeRAM asks. The way to the blocks matters most for PCHB: with 4 um of 18 nm wide M3 instead
of the 1.5 um assumed in sim/access.py the wordline opens 5 ps too early at FF; 36 nm wide wire is good for 8 um.

The transistors come from the PDK's netlist of the RVT library and are read when needed.
"""
import re
from collections import Counter
from dataclasses import dataclass, field, replace
from functools import cache

from . import config
from .circuits import MUX, Circuit
from .macro import predecode
from .verify import lvs

_SUFFIX = "_ASAP7_75t_R"
_SUPPLIES = ("VDD", "VSS")


@cache
def library() -> dict[str, Circuit]:
    """The RVT standard cells as transistor netlists, by name without the library's suffix."""
    cells = lvs.read_cdl(config.STDCELL / "CDL" / "LVS" / "asap7sc7p5t_28_R.cdl")
    return {name.removesuffix(_SUFFIX): Circuit(name, tuple(pins), tuple(devices))
            for name, (devices, pins) in cells.items()}


@cache
def _xact() -> dict[str, tuple[list[str], list[str]]]:
    """(pins, lines) of every subcircuit in the PDK's extraction of the RVT library with Calibre xACT 3D."""
    file = config.STDCELL / "CDL" / "xAct3D_extracted" / "asap7sc7p5t_28_R.sp"
    out = {}
    for block in re.sub(r"\n\+", " ", file.read_text()).split("\n.subckt ")[1:]:
        head, *lines = block.split("\n.ends", 1)[0].splitlines()
        name, *pins = head.split()
        out[name] = pins, [ln for ln in lines if ln and ln[0] not in "*."]
    return out


@cache
def extracted_cell(name: str, short: float = float("inf")) -> str:
    """A cell of `library` as ngspice subcircuit with all of its capacitance from the PDK's extraction. That
    doubles the delay of an AND2x2. Resistors up to `short` ohm are left out; all of them together are worth
    1 % of the delay of an AND2x2 and 5 % of that of an INVx5."""
    pins, lines = _xact()[name + _SUFFIX]
    devices, resistors, caps = [], [], []
    for line in lines:
        kind, *words = line.split()
        if kind[0] == "M":
            devices.append((words[:3], words[4].lower(), re.search(r"nfin=(\d+)", line.lower())[1]))
        elif kind.startswith("cc_"):
            caps.append((*words[:2], float(words[2][:-1])))
        else:  # the wires of one net
            formal, inner = _xact()[words.pop()]
            nets = dict(zip(formal, words, strict=True))
            for part in inner:
                r, a, b, value = part.split()[:4]
                a, b = (nets.get(n, f"{kind}_{n}") for n in (a, b))
                (resistors if r[0] == "r" else caps).append((a, b, float(value.rstrip("f"))))
    same = {"vss": "VSS"}

    def node(n: str) -> str:
        while n in same:
            n = same[n]
        return n

    for a, b, ohm in resistors:
        a, b = sorted((node(a), node(b)), key=lambda n: n in pins)
        if ohm <= short and a != b and a not in pins:
            same[a] = b
    total: Counter = Counter()
    for a, b, fF in caps:
        total[tuple(sorted((node(a), node(b))))] += fF
    out = [f".subckt {name}{_SUFFIX} {' '.join(library()[name].pins)}"]
    out += [f"N{i} {' '.join(map(node, dgs))} {'VSS' if model[0] == 'n' else 'VDD'} 0 {model} l=20n nfin={nfin}"
            for i, (dgs, model, nfin) in enumerate(devices)]
    out += [f"R{i} {node(a)} {node(b)} {max(ohm, 0.01):.4g}" for i, (a, b, ohm) in enumerate(resistors)
            if node(a) != node(b)]
    out += [f"C{i} {a} {b} {fF:.4g}f" for i, ((a, b), fF) in enumerate(total.items()) if a != b]
    return "\n".join([*out, ".ends"]).replace("%", "_").replace("@", "_")


@cache
def widths() -> dict[str, float]:
    """Width of every RVT cell in nm. All are 270 nm tall."""
    text = (config.STDCELL / "LEF" / "asap7sc7p5t_28_R_1x_220121a.lef").read_text()
    found = re.findall(rf"^MACRO (\S+){_SUFFIX}\n.*?^\s*SIZE ([\d.]+) BY", text, re.M | re.S)
    return {name: round(1000 * float(w)) for name, w in found}


@dataclass(frozen=True)
class Gate:
    name: str
    cell: str
    nets: dict[str, str]  # by pin, without the supplies
    part: str  # which cells belong next to each other in the layout


@dataclass
class Netlist:
    name: str
    pins: tuple[str, ...]
    gates: list[Gate] = field(default_factory=list)
    part: str = ""  # given to the cells that are added next

    def add(self, cell: str, out: str, *inputs: str, **pins: str) -> str:
        """Add a cell that drives `out`. Inputs go to the cell's inputs in alphabetical order, unless
        they are given by pin name. Returns `out`."""
        free = [p for p in library()[cell].pins if p not in (*_SUPPLIES, *pins)]
        output = next(p for p in free if p in ("Y", "Q", "QN", "H"))
        free = sorted(p for p in free if p != output)
        if len(free) != len(inputs):
            raise ValueError(f"{cell} for {out} needs inputs {free}, got {inputs}")
        self.gates.append(Gate(f"g{len(self.gates)}", cell, {**dict(zip(free, inputs)), **pins, output: out},
                               self.part))
        return out

    def internal(self) -> list[str]:
        """Nets between cells that are not pins."""
        return sorted({n for g in self.gates for n in g.nets.values()} - set(self.pins))

    def cells(self, part: str | None = None) -> Counter:
        return Counter(g.cell for g in self.gates if part in (None, g.part))

    def width(self, part: str | None = None) -> float:
        """Total width in nm of all cells, or of those of one part."""
        return sum(widths()[c] * n for c, n in self.cells(part).items())

    def devices(self) -> list[lvs.Mos]:
        """All transistors, with the nets inside a cell named after it."""
        out = []
        for g in self.gates:
            names = {**g.nets, **{s: s for s in _SUPPLIES}}
            out += [replace(m, **{t: names.get(n, f"{g.name}_{n}") for t, n in (("d", m.d), ("g", m.g), ("s", m.s))})
                    for m in library()[g.cell].devices]
        return out

    def spice(self, wire: float = 0.0) -> str:
        """ngspice subcircuit, with `wire` fF on every internal net. It needs those from `spice_cells`."""
        lines = [f".subckt {self.name} {' '.join(self.pins)} {' '.join(_SUPPLIES)}"]
        for g in self.gates:
            nets = {**g.nets, **{s: s for s in _SUPPLIES}}
            lines.append(f"x{g.name} {' '.join(nets[p] for p in library()[g.cell].pins)} {g.cell}{_SUFFIX}")
        lines += [f"c{n} {n} 0 {wire}f" for n in self.internal() if wire]
        return "\n".join([*lines, f".ends {self.name}"])


def spice_cells(*netlists: Netlist, extracted: bool = True) -> str:
    """Subcircuits of all cells in the netlists, as transistors with or without the capacitance around them."""
    return "\n".join(extracted_cell(c) if extracted else library()[c].spice()
                     for c in sorted({c for n in netlists for c in n.cells()}))


def state_net(cell: str, extracted: bool = True) -> str:
    """The net inside a flip-flop that drives QN, by its name in the subcircuit."""
    text = extracted_cell(cell) if extracted else library()[cell].spice()
    return next(w[2] for w in map(str.split, text.splitlines()) if w[0][0] == "N" and "QN" in (w[1], w[3]))


@dataclass(frozen=True)
class Timing:
    """Cells in series on the delays of an access. Two-input cells get ACT on the second input."""
    wordline: tuple[str, ...] = ()  # ACT to WLEN: the precharge has to be off first
    sense: tuple[str, ...] = ("AND2x2",) * 6  # ACT to SENSE: the bitlines need time
    amplify: tuple[str, ...] = ("AND2x2",) * 2  # SENSE to AMPLIFY: the read mux has to be off first
    write: tuple[str, ...] = ("AND2x2",)  # SENSE to DONE: a write needs time, and so do the output latches
    hold: tuple[str, ...] = ("HB2xp67",)  # end of WLEN to HOLD: the wordline has to be off first


def _decode(n: Netlist, name: str, address: list[tuple[str, str]], cells: dict[int, str], *enable: str) -> list[str]:
    """One line per value of the address, given as (true, complement) from the lowest bit up."""
    return [n.add(cells[len(address)], f"{name}{v}",
                  *(pair[not v >> i & 1] for i, pair in enumerate(address)), *enable)
            for v in range(1 << len(address))]


def control(rows: int, timing: Timing = Timing()) -> Netlist:
    """Everything that exists once per macro, up to the lines that run into the array's blocks. Sized for
    16 rows and 32 columns."""
    lines = predecode(rows)
    row_bits = [n.bit_length() - 1 for n in lines]
    col_bits = MUX.bit_length() - 1
    count = col_bits + sum(row_bits)
    xa, xb = ([f"{x}{i}" for i in range(k)] for x, k in zip(("XA", "XB"), lines))
    wy, yb = ([f"{x}{i}" for i in range(MUX)] for x in ("WY", "YB"))
    n = Netlist("control", ("clk", "ce", "we", *(f"addr{i}" for i in range(count)),
                            *xa, *xb, *wy, *yb, "PCHB", "SPCB", "SAE"))

    n.part = "registers"
    address = []
    for i in range(count):
        n.add("DFFHQNx1", f"an{i}", "clk", f"addr{i}")
        address.append((n.add("INVx2", f"a{i}", f"an{i}"), f"an{i}"))
    n.add("DFFHQNx1", "wen", "clk", "we")
    n.add("INVx1", "wq", "wen")

    # ACT, and the chain that ends it
    n.part = "timing"
    n.add("TIEHIx1", "high")
    n.add("DFFASRHQNx1", "actn", CLK="clk", D="ce", RESETn="donen", SETn="high")
    n.add("INVx5", "act", "actn")

    def chain(name: str, start: str, cells: tuple[str, ...]) -> str:
        for i, cell in enumerate(cells):
            gated = "B" in library()[cell].pins
            start = n.add(cell, f"{name}{i}", start, *(("act",) if gated else ()))
        return start

    n.add("AND2x4", "wlen", "act", chain("wl", "act", timing.wordline))
    sense = chain("s", "act", timing.sense)
    amplify = chain("e", sense, timing.amplify)
    n.add("INVx1", "donen", chain("d", sense, timing.write))

    # Precharge off while ACT or HOLD is high
    n.add("INVx1", "holdn", chain("h", "wlen", timing.hold))
    n.add("NAND2x1p5", "busy", "actn", "holdn")

    # Only XA carries the timing, XB just follows the address
    n.part = "rows"
    low, high = address[col_bits:col_bits + row_bits[0]], address[col_bits + row_bits[0]:]
    _decode(n, "XA", low, {1: "AND2x2", 2: "AND3x2", 3: "AND4x1"}, "wlen")
    _decode(n, "XB", high, {1: "BUFx3", 2: "AND2x2", 3: "AND3x2"})

    n.part = "columns"
    n.add("BUFx12f", "PCHB", "busy")
    n.add("BUFx5", "SPCB", "busy")
    n.add("INVx2", "sensen", sense)
    n.add("AND3x1", "wgate", "act", sense, "wq")
    n.add("NAND2x1", "saen", "act", amplify)
    n.add("INVx8", "SAE", "saen")
    for i, dec in enumerate(_decode(n, "col", address[:col_bits], {2: "AND2x2"})):
        n.add("AND3x2", f"yp{i}", dec, "wlen", "sensen")
        n.add("INVx5", yb[i], f"yp{i}")
        n.add("NAND2x1", f"wp{i}", dec, "wgate")
        n.add("INVx8", wy[i], f"wp{i}")
    return n


def bit_slice() -> Netlist:
    """Everything that exists once per bit: the data register, and the latch that keeps what the sense
    amplifier has found while the sense lines are precharged."""
    n = Netlist("bit_slice", ("ck", "wd", "D", "RDL", "RDLB", "rd"))
    n.add("DFFHQNx1", "dn", "ck", "wd")
    n.add("INVx3", "D", "dn")
    n.add("NAND2xp5", "q", "RDLB", "qn")
    n.add("NAND2xp5", "qn", "RDL", "q")
    n.add("INVx3", "rd", "qn")
    return n
