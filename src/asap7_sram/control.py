"""Control logic of a macro as a netlist of standard cells: input registers, address decoders, the timing
of one access, and the output latches.

The macro behaves like the FakeRAM models of OpenROAD-flow-scripts. Everything starts at a rising edge of
clk. With ce_in high the word at addr_in goes to rd_out, and with we_in high it is then replaced by wd_in.
So rd_out shows the old word during a write. With ce_in low nothing happens and rd_out keeps its value,
where FakeRAM makes it unknown.

One access
  * The address is decoded before the edge. Its latches are transparent while clk is low and no access runs.
  * clk and the latched ce_in pull set_n low. That sets a latch, ACT, and turns the precharge off. WLEN is ACT
    with a driver; it opens the wordline and the read mux.
  * SENSE rises after the first part of a delay chain. It closes the read mux and then, in a write, opens the
    write mux. AMPLIFY follows two gates later and starts the sense amplifiers, which set the output latches.
  * DONE rises two gates after SENSE. It resets ACT, which closes the wordline and the muxes and stops the sense
    amplifiers. The precharge waits for HOLD, a delayed copy of WLEN.
  * DONE also pulls `again` low until clk has fallen. So an access runs once per edge and takes the same time
    whether clk stays high for longer or for less than that.
Every two-input gate of the chain gets WLEN as well, so the chain is ready again soon after WLEN has fallen.
The clock period has to be long enough for the precharge between two accesses. If it is much too short, DONE
is still there at the next edge, and that access is skipped.

What limits the time from clock to data: the wordline must not open before the precharge is off in the last
column. The delays here come from the time before PCHB had its wide M3 line. Now 24 to 56 ps are left between the
two, so the wordline could open earlier. The split on the sense lines is that at the end of the read mux; the time
from there to SAE adds nothing to it.

Why a delay chain and not a replica bitline: at 16 rows most of the time up to SAE is spent in gates, which
the chain follows. A replica needs its own column in the array. With the wires of the first macro the sense lines
are 129 to 161 mV apart at SAE over TT, SS and FF at 0.7 V, and 107 mV both at SS with the pessimistic wires of pex
and at SS and 0.63 V. The assumed offset of the amplifier is 30 mV. More rows change that: the default Timing fits
16 rows only. That of `timing` for 64 rows leaves at least 67 mV with 72 columns, and 75 mV with up to 60.

clk runs to every register without a buffer. One in front of the data registers would make wd_in need more hold
than the 50 ps that FakeRAM asks.

The transistors come from the PDK's netlists of the RVT library and are read when needed. With lvt=True the cells that
drive the nets in CRITICAL come from the LVT library. They have the same layout but for the threshold marker, and the
design rules let both stand side by side. In an array of 64 x 60 that saves 25 to 33 ps from clk to rd_out.
"""
import re
from collections import Counter
from dataclasses import dataclass, field, replace
from functools import cache

from . import config
from .circuits import MUX, Circuit
from .macro import predecode
from .verify import lvs

SUFFIX = {"rvt": "_ASAP7_75t_R", "lvt": "_ASAP7_75t_L"}  # of the cells in each library
# Nets that lie between clk and the wordline or between SAE and rd_out. A faster cell there makes a read faster,
# while one in the delay chain would only shorten the time that the bitlines get.
CRITICAL = {"set_n", "act", "actn", "wlen", "XA", "busy", "PCHB", "saen", "SAE", "q", "qn", "rd", "found", "line"}
_SUPPLIES = ("VDD", "VSS")
OUTPUTS = ("Y", "Q", "QN", "H", "GCLK")  # pins of the cells


@cache
def library(vt: str = "rvt") -> dict[str, Circuit]:
    """The standard cells as transistor netlists, by name without the library's suffix."""
    cells = lvs.read_cdl(config.STDCELL / "CDL" / "LVS" / f"asap7sc7p5t_28_{SUFFIX[vt][-1]}.cdl")
    return {name.removesuffix(SUFFIX[vt]): Circuit(name, tuple(pins), tuple(devices))
            for name, (devices, pins) in cells.items()}


@cache
def _xact(vt: str) -> dict[str, tuple[list[str], list[str]]]:
    """(pins, lines) of every subcircuit in the PDK's extraction of a library with Calibre xACT 3D."""
    file = config.STDCELL / "CDL" / "xAct3D_extracted" / f"asap7sc7p5t_28_{SUFFIX[vt][-1]}.sp"
    out = {}
    for block in re.sub(r"\n\+", " ", file.read_text()).split("\n.subckt ")[1:]:
        head, *lines = block.split("\n.ends", 1)[0].splitlines()
        name, *pins = head.split()
        out[name] = pins, [ln for ln in lines if ln and ln[0] not in "*."]
    return out


def _fF(value: str) -> float:
    """The extraction writes `0.00207126f`, but small values as `4.32133e-19`, in farad."""
    return float(value[:-1]) if value.endswith("f") else float(value) * 1e15


@cache
def extracted_cell(name: str, vt: str = "rvt", short: float = float("inf")) -> str:
    """A cell of `library` as ngspice subcircuit with all of its capacitance from the PDK's extraction. That
    doubles the delay of an AND2x2. Resistors up to `short` ohm are left out; all of them together are worth
    1 % of the delay of an AND2x2 and 5 % of that of an INVx5."""
    pins, lines = _xact(vt)[name + SUFFIX[vt]]
    devices, resistors, caps = [], [], []
    for line in lines:
        kind, *words = line.split()
        if kind[0] == "M":
            devices.append((words[:3], words[4].lower(), int(re.search(r"nfin=(\d+)", line.lower())[1])))
        elif kind.startswith("cc_"):
            caps.append((*words[:2], _fF(words[2])))
        else:  # the wires of one net
            formal, inner = _xact(vt)[words.pop()]
            nets = dict(zip(formal, words, strict=True))
            for part in inner:
                r, a, b, value = part.split()[:4]
                a, b = (nets.get(n, f"{kind}_{n}") for n in (a, b))
                if r[0] == "r":
                    resistors.append((a, b, float(value)))
                else:
                    caps.append((a, b, _fF(value)))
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
    fingers: Counter = Counter()
    for (d, g, s), model, nfin in devices:
        d, s = sorted((node(d), node(s)))
        fingers[d, node(g), s, model] += nfin
    out = [f".subckt {name}{SUFFIX[vt]} {' '.join(library()[name].pins)}"]
    out += [f"N{i} {d} {g} {s} {'VSS' if model[0] == 'n' else 'VDD'} 0 {model} l=20n nfin={nfin}"
            for i, ((d, g, s, model), nfin) in enumerate(fingers.items())]
    out += [f"R{i} {node(a)} {node(b)} {max(ohm, 0.01):.4g}" for i, (a, b, ohm) in enumerate(resistors)
            if node(a) != node(b)]
    out += [f"C{i} {a} {b} {fF:.4g}f" for i, ((a, b), fF) in enumerate(total.items()) if a != b]
    return "\n".join([*out, ".ends"]).replace("%", "_").replace("@", "_")


@cache
def widths() -> dict[str, float]:
    """Width of every cell in nm. All are 270 nm tall."""
    text = (config.STDCELL / "LEF" / "asap7sc7p5t_28_R_1x_220121a.lef").read_text()
    found = re.findall(rf"^MACRO (\S+){SUFFIX['rvt']}\n.*?^\s*SIZE ([\d.]+) BY", text, re.M | re.S)
    return {name: round(1000 * float(w)) for name, w in found}


@dataclass(frozen=True)
class Gate:
    name: str
    cell: str
    nets: dict[str, str]  # by pin, without the supplies
    part: str  # which cells belong next to each other in the layout
    vt: str = "rvt"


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
        output = next(p for p in free if p in OUTPUTS)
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
                    for m in library(g.vt)[g.cell].devices]
        return out

    def with_lvt(self) -> "Netlist":
        """The same with LVT cells on the critical path."""
        def critical(g: Gate) -> bool:
            net = next(n for p, n in g.nets.items() if p in OUTPUTS)
            return net in CRITICAL or net.rstrip("0123456789") in CRITICAL

        return replace(self, gates=[replace(g, vt="lvt") if critical(g) else g for g in self.gates])

    def spice(self, wires: dict[str, tuple[float, float]] | None = None) -> str:
        """ngspice subcircuit. It needs those from `spice_cells`. `wires` gives (ohm, fF) of internal nets: `net_out`
        is then the output that drives the net, and all inputs are on the other side of the resistance."""
        wires = wires or {}
        lines = [f".subckt {self.name} {' '.join(self.pins)} {' '.join(_SUPPLIES)}"]
        for g in self.gates:
            nets = {**{p: f"{n}_out" if n in wires and p in OUTPUTS else n for p, n in g.nets.items()},
                    **{s: s for s in _SUPPLIES}}
            lines.append(f"x{g.name} {' '.join(nets[p] for p in library()[g.cell].pins)} {g.cell}{SUFFIX[g.vt]}")
        for n, (ohm, fF) in wires.items():
            lines += [f"r{n} {n}_out {n} {ohm:.4g}", f"c{n}_out {n}_out 0 {fF / 2:.4g}f", f"c{n} {n} 0 {fF / 2:.4g}f"]
        return "\n".join([*lines, f".ends {self.name}"])


def spice_cells(*netlists: Netlist, extracted: bool = True) -> str:
    """Subcircuits of all cells in the netlists, as transistors with or without the capacitance around them."""
    return "\n".join(extracted_cell(c, vt) if extracted else library(vt)[c].spice()
                     for c, vt in sorted({(g.cell, g.vt) for n in netlists for g in n.gates}))


def state_net(cell: str, extracted: bool = True) -> str:
    """The net inside a flip-flop that drives QN, by its name in the subcircuit."""
    text = extracted_cell(cell) if extracted else library()[cell].spice()
    return next(w[2] for w in map(str.split, text.splitlines()) if w[0][0] == "N" and "QN" in (w[1], w[3]))


@dataclass(frozen=True)
class Timing:
    """Cells in series on the delays of an access. The further inputs of gates get WLEN."""
    wordline: tuple[str, ...] = ()  # WLEN to the address lines, if the precharge needs longer to turn off
    sense: tuple[str, ...] = ("AND2x2", "AND2x2", "AND3x2")  # WLEN to SENSE: the bitlines need time
    amplify: tuple[str, ...] = ("AND2x2", "BUFx3")  # SENSE to AMPLIFY: the read mux has to be off first
    write: tuple[str, ...] = ("AND2x2",) * 2  # SENSE to DONE: a write needs time, and so do the output latches
    hold: tuple[str, ...] = ("HB2xp67",)  # end of WLEN to HOLD: the wordline has to be off first


def timing(rows: int) -> Timing:
    """What an array needs: the default up to 16 rows, or a slower one that is made for 64 rows and up to 72 columns."""
    if rows <= 16:
        return Timing()
    return Timing(sense=("AND2x2",) * 3 + ("AND3x2",), amplify=("AND2x2", "AND3x2"), write=("AND2x2",) * 3,
                  hold=("HB3xp67",))


def _decode(n: Netlist, name: str, address: list[tuple[str, str]], cells: dict[int, str], *enable: str) -> list[str]:
    """One line per value of the address, given as (true, complement) from the lowest bit up."""
    return [n.add(cells[len(address)], f"{name}{v}",
                  *(pair[not v >> i & 1] for i, pair in enumerate(address)), *enable)
            for v in range(1 << len(address))]


def control(rows: int, timing: Timing = Timing(), lvt: bool = False, latched: bool = True) -> Netlist:
    """Everything that exists once per array, up to the lines that run into the array's blocks. Sized for
    16 rows and 32 columns. With `latched` off there is no latch for ce, and `again` also keeps an access from starting
    that ce asks for after the edge. That leaves banks.py time for a gate before ce."""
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
    # With more address bits one gate and its wires would close the latches too late for a hold time of 50 ps at SS
    closed = ["closed"] if count <= 6 else ["closed0", "closed1"]
    for i in range(count):
        n.add("DLLx1", f"a{i}", CLK=closed[i * len(closed) // count], D=f"addr{i}")
        address.append((f"a{i}", n.add("INVx2", f"an{i}", f"a{i}")))
    start = n.add("DLLx3", "en", CLK="clk", D="ce") if latched else "ce"
    n.add("DFFHQNx1", "wen", "clk", "we")
    n.add("INVx1", "wq", "wen")

    # ACT, and the chain that ends it
    n.part = "timing"
    n.add("NAND3x2", "set_n", "clk", start, "again")
    n.add("NAND2x2", "act", "set_n", "actn")
    n.add("NAND2xp5", "actn", "act", "donen")
    n.add("BUFx8", "wlen", "act")
    n.add(*(("NAND2xp5", "ended", "donen", "again") if latched else ("NAND3xp33", "ended", "donen", "again", start)))
    n.add("NAND2xp5", "again", "ended", "clk")
    for net in closed:  # the address latches
        n.add("OR2x2", net, "act", "clk")

    def chain(name: str, start: str, cells: tuple[str, ...]) -> str:
        for i, cell in enumerate(cells):
            gates = len(library()[cell].pins) - 4  # inputs besides the first one
            start = n.add(cell, f"{name}{i}", start, *("wlen",) * gates)
        return start

    sense = chain("s", "wlen", timing.sense)
    amplify = chain("e", sense, timing.amplify)
    n.add("INVx1", "donen", chain("d", sense, timing.write))

    # Precharge off while ACT or HOLD is high, and already when ACT is about to rise
    # The weak inverter is part of the delay: in the extracted macro WY needs longer to fall than the wordline
    n.add("INVxp33", "holdn", chain("h", "wlen", timing.hold))
    n.add("NAND3x2", "busy", "set_n", "actn", "holdn")

    # Only XA carries the timing, XB just follows the address
    n.part = "rows"
    low, high = address[col_bits:col_bits + row_bits[0]], address[col_bits + row_bits[0]:]
    start = chain("wl", "wlen", timing.wordline)
    for line, dec in zip(xa, _decode(n, "dec", low, {1: "BUFx3", 2: "AND2x2", 3: "AND3x2"})):
        n.add("AND2x2", line, start, dec)
    _decode(n, "XB", high, {1: "BUFx3", 2: "AND2x2", 3: "AND3x2", 4: "AND4x1"})

    n.part = "columns"
    n.add("BUFx12f", "PCHB", "busy")
    n.add("BUFx5", "SPCB", "busy")
    n.add("INVx5", "sensen", sense)
    n.add("AND3x1", "wgate", "wlen", sense, "wq")
    n.add("NAND2x1", "saen", "wlen", amplify)
    n.add("INVx8", "SAE", "saen")
    for i, dec in enumerate(_decode(n, "col", address[:col_bits], {2: "AND2x2"})):
        n.add("AND3x2", f"yp{i}", dec, "wlen", "sensen")
        n.add("INVx5", yb[i], f"yp{i}")
        n.add("NAND2x1", f"wp{i}", dec, "wgate")
        n.add("INVx8", wy[i], f"wp{i}")
    return n.with_lvt() if lvt else n


def bit_slice(lvt: bool = False) -> Netlist:
    """Everything that exists once per bit: the data register, and the latch that keeps what the sense
    amplifier has found while the sense lines are precharged."""
    n = Netlist("bit_slice", ("clk", "wd", "D", "RDL", "RDLB", "rd"))
    n.add("DFFHQNx1", "dn", "clk", "wd")
    n.add("INVx3", "D", "dn")
    n.add("NAND2xp5", "q", "RDLB", "qn")
    n.add("NAND2xp5", "qn", "RDL", "q")
    n.add("INVx3", "rd", "qn")
    return n.with_lvt() if lvt else n
