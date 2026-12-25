"""Control logic of a macro as a netlist of standard cells: input registers, address decoders, the timing
of one access, and the output latches.

The macro behaves like the FakeRAM models of OpenROAD-flow-scripts. Everything starts at a rising edge of
clk. With ce_in high the word at addr_in goes to rd_out, and with we_in high it is then replaced by wd_in.
So rd_out shows the old word during a write. With ce_in low nothing happens and rd_out keeps its value,
where FakeRAM makes it unknown.

One access
  * The address is decoded before the edge. Its latches are transparent while clk is low and no access runs.
  * clk and the latched ce_in pull set_n low. That turns the precharge off and raises SET, which opens the wordline.
    It also sets a latch, ACT, which keeps both that way. WLEN is ACT with a driver.
  * The read mux of the decoded column is open between accesses too, when both sides are precharged. So the sense lines
    follow the bitlines from the start, and a short chain is enough.
  * SENSE rises after the first part of a delay chain that starts at WLEN. It closes the read mux and then, in a
    write, opens the write mux. AMPLIFY follows later and starts the sense amplifiers, which set the output latches.
  * DONE rises a few gates after SENSE, when a write has flipped the cell. It resets ACT, which closes the wordline
    and the write mux and stops the sense amplifiers. The precharge waits for HOLD, a delayed copy of WLEN. When
    SENSE has fallen, the read mux opens again. The wordline has to be off by then, or the amplifier could write the
    old word back.
  * DONE also pulls `again` low until clk has fallen, so an access runs once per edge. If clk is still high then, ACT
    falls only after `again`, about 100 ps later. So whether a write has enough time shows with a short pulse of clk.
The further inputs of the gates in the chain get WLEN, so the chain is ready again soon after WLEN has fallen. An
AND3x2 is faster at that than an AND2x2, too fast for the last gate before SENSE: see the wordline above.
The clock period has to be long enough for the precharge between two accesses. If it is much too short, DONE
is still there at the next edge, and that access is skipped.

What depends on the size of the array: the chain, because the bitlines of more rows, the lines over more columns and
writes of taller arrays need longer, see `timing`. The start, because the wordline must not open before the precharge
is off in the last column, see `_START`. And the drivers, see `_cells`.

Why a delay chain and not a replica bitline: at 16 rows most of the time up to SAE is spent in gates, which
the chain follows. A replica needs its own column in the array. Each chain is the fastest that leaves about 100 mV
between the sense lines at SAE at TT, SS and FF at 0.7 V, and about 75 mV at SS both with the pessimistic wires of pex
and at 0.63 V. These two decide in arrays of 64 rows and more. The assumed offset of the amplifier is 30 mV.

clk runs to every register without a buffer. One in front of the data registers would make wd_in need more hold
than the 50 ps that FakeRAM asks.

The transistors come from the PDK's netlists of the standard cells and are read when needed. The cells that drive the
nets in CRITICAL come from the LVT library, or with lvt=False from the RVT library like all others. Both have the same
layout but for the threshold marker, and the design rules let them stand side by side.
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
# Nets that lie between clk and the wordline or between SENSE and rd_out. A faster cell there makes a read faster, while
# one before SENSE would only shorten the time that the bitlines get. So would LVT cells at the read mux: they close it
# earlier at SS and 0.63 V, where that time is scarce, and leak 20 nA
CRITICAL = {"set_n", "set", "act", "actn", "held", "XA", "idle", "busy", "PCHB", "e", "SAE", "q", "qn", "rd", "found",
            "line"}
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
    """Cells in series on the delays of an access, by default for 16 rows x 32 columns."""
    sense: tuple[str, ...] = ("BUFx3",)  # WLEN to SENSE: the bitlines need time
    amplify: tuple[str, ...] = ("AND2x2",) * 2  # SENSE to AMPLIFY: the read mux has to be off first
    write: tuple[str, ...] = ("AND2x2",) * 3  # SENSE to DONE: a write needs time, and so do the output latches
    hold: tuple[str, ...] = ("AND2x2",)  # end of WLEN to HOLD: the wordline has to be off first


# What depends on the size of the array, by the most rows, for up to 32, 48, 64 and 72 columns.
# The gates of Timing.sense and Timing.amplify as digits: 0 is a BUFx3, 1 an HB1xp67, 2 an AND2x2 and 3 an AND3x2, which
# takes 10 ps longer than that at SS. At 128 rows SENSE ends in gates without WLEN, so that it falls later
_CHAINS = {16: ("0 22", "2 23", "2 222", "02 203"), 32: ("2 22", "02 23", "3 222", "22 203"),
           64: ("32 22", "32 23", "222 222", "302 33"), 128: ("3310 22", "3310 23", "32110 13", "33110 13")}
_LINKS = {"0": "BUFx3", "1": "HB1xp67", "2": "AND2x2", "3": "AND3x2"}
# The inverter from SET_N to SET, which opens the wordline before ACT does. The fewer rows and the more columns there
# are, the later is the precharge off compared to that, down to where only ACT may open the wordline
_START = {8: ("INVx1", "INVx1", None, None), 16: ("INVx4", "INVx1", "INVx1", None),
          32: ("INVx4", "INVx2", "INVx2", "INVx1"), 64: ("INVx4", "INVx4", "INVx4", "INVx2"),
          128: ("INVx4", "INVx4", "INVx4", "INVx4")}


def _by_size(table: dict[int, tuple], rows: int, cols: int):
    return next(row for most, row in table.items() if rows <= most)[sum(cols > most for most in (32, 48, 64))]


def timing(rows: int, cols: int = 72) -> Timing:
    """The shortest delays that an array of this size can do with."""
    sense, amplify = (tuple(_LINKS[k] for k in chain) for chain in _by_size(_CHAINS, rows, cols).split())
    write = ("AND2x2",) * (4 if rows > 64 else 3)
    # With LVT cells, at FF and 0.77 V, the precharge starts 3 to 13 ps after the last line that has to be off by then
    hold = "HB3xp67" if rows > 64 else "HB2xp67" if cols > 32 else "HB1xp67" if rows > 16 else "AND2x2"
    return Timing(sense, amplify, write, (hold,))


def _decode(n: Netlist, name: str, address: list[tuple[str, str]], cells: dict[int, str], *enable: str) -> list[str]:
    """One line per value of the address, given as (true, complement) from the lowest bit up."""
    return [n.add(cells[len(address)], f"{name}{v}",
                  *(pair[not v >> i & 1] for i, pair in enumerate(address)), *enable)
            for v in range(1 << len(address))]


def _cells(rows: int, cols: int) -> dict[str, str]:
    """The cells whose size depends on the array, by the net that they drive."""
    cells = {"wlen": "BUFx5", "PCHB": "BUFx12f", "SPCB": "BUFx5", "yp": "AND2x2", "YB": "INVx5", "wp": "NAND2x1",
             "WY": "INVx8", "saen": "NAND2x1", "SAE": "INVx8", "sensen": "INVx8"}
    if cols > 32:
        cells["YB"] = "INVx8"
    if rows > 64 and cols > 48:
        cells["saen"] = "NAND2xp67"  # a slower one, because the wires of the read mux delay it more
    return cells


def control(rows: int, timing: Timing = Timing(), lvt: bool = True, cols: int = 32, latched: bool = True) -> Netlist:
    """Everything that exists once per array, up to the lines that run into the array's blocks. With `latched` off
    there is no latch for ce, and `again` also keeps an access from starting that ce asks for after the edge. That
    leaves banks.py time for a gate before ce."""
    lines, cell = predecode(rows), _cells(rows, cols)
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
    if count <= 6:
        closed = ["closed"] * count
    elif count <= 8:
        closed = [f"closed{i // 4}" for i in range(count)]
    else:  # by what the bits select, as those latches are far apart
        closed = ["closed0"] * col_bits + ["closed1"] * row_bits[0] + ["closed2"] * row_bits[1]
    for i in range(count):
        n.add("DLLx1", f"a{i}", CLK=closed[i], D=f"addr{i}")
        address.append((f"a{i}", n.add("INVx2", f"an{i}", f"a{i}")))
    enable = n.add("DLLx3", "en", CLK="clk", D="ce") if latched else "ce"
    n.add("DFFHQNx1", "wen", "clk", "we")
    n.add("INVx1", "wq", "wen")

    # ACT, and the chain that ends it
    n.part = "timing"
    n.add("NAND3x2", "set_n", "clk", enable, "again")
    if early := _by_size(_START, rows, cols):
        n.add(early, "set", "set_n")
    n.add("NAND2x2", "act", "set_n", "actn")
    # Without the latch ce has to stay until ACT holds itself. `held` does that before ACT has got through its wires
    n.add("NAND2xp5", "actn", "act" if latched else n.add("NAND2xp5", "held", "set_n", "actn"), "donen")
    n.add(cell["wlen"], "wlen", "act")
    n.add(*(("NAND2xp5", "ended", "donen", "again") if latched else ("NAND3xp33", "ended", "donen", "again", enable)))
    n.add("NAND2xp5", "again", "ended", "clk")
    for net in dict.fromkeys(closed):  # the address latches
        n.add("OR2x2", net, "act", "clk")

    def chain(name: str, start: str, cells: tuple[str, ...]) -> str:
        for i, kind in enumerate(cells):
            gates = len(library()[kind].pins) - 4  # inputs besides the first one
            start = n.add(kind, f"{name}{i}", start, *("wlen",) * gates)
        return start

    sense = chain("s", "wlen", timing.sense)
    amplify = chain("e", sense, timing.amplify)
    n.add("INVx1", "donen", chain("d", sense, timing.write))

    # Precharge off while ACT or HOLD is high, and already when ACT is about to rise
    n.add("NOR2x1", "idle", "act", chain("h", "wlen", timing.hold))
    n.add("NAND2x2", "busy", "set_n", "idle")

    # Only XA carries the timing, XB just follows the address
    n.part = "rows"
    low, high = address[col_bits:col_bits + row_bits[0]], address[col_bits + row_bits[0]:]
    for i, dec in enumerate(_decode(n, "dec", low, {1: "BUFx3", 2: "AND2x2", 3: "AND3x2"})):
        if early:
            n.add("OA21x2", xa[i], "set", "act", dec)
        else:
            n.add("AND2x2", xa[i], "act", dec)
    if len(high) < 4:
        _decode(n, "XB", high, {1: "BUFx3", 2: "AND2x2", 3: "AND3x2"})
    else:  # in two steps. 16 gates with four inputs each are too many pins for the wires around them
        pre = [_decode(n, name, pair, {2: "AND2x2"}) for name, pair in (("lo", high[:2]), ("hi", high[2:]))]
        for i, line in enumerate(xb):
            n.add("AND2x2", line, pre[0][i % 4], pre[1][i // 4])

    n.part = "columns"
    n.add(cell["PCHB"], "PCHB", "busy")
    n.add(cell["SPCB"], "SPCB", "busy")
    n.add(cell["sensen"], "sensen", sense)
    n.add("AND3x1", "wgate", "act", sense, "wq")
    n.add(cell["saen"], "saen", "wlen", amplify)
    n.add(cell["SAE"], "SAE", "saen")
    for i, dec in enumerate(_decode(n, "col", address[:col_bits], {2: "AND2x2"})):
        n.add(cell["yp"], f"yp{i}", dec, "sensen")
        n.add(cell["YB"], yb[i], f"yp{i}")
        n.add(cell["wp"], f"wp{i}", dec, "wgate")
        n.add(cell["WY"], wy[i], f"wp{i}")
    return n.with_lvt() if lvt else n


def bit_slice(lvt: bool = True, masked: bool = False) -> Netlist:
    """Everything that exists once per bit: the data register, and the latch that keeps what the sense
    amplifier has found while the sense lines are precharged. With `masked` also the register for its own mask bit."""
    n = Netlist("bit_slice", ("clk", "wd", "D", "RDL", "RDLB", "rd", *(("mask", "WM") if masked else ())))
    n.add("DFFHQNx1", "dn", "clk", "wd")
    n.add("INVx2" if masked else "INVx3", "D", "dn")  # all but the registers have to fit into one row
    if masked:
        n.add("DFFHQNx1", "mn", "clk", "mask")
        n.add("INVx1", "WM", "mn")
    n.add("NAND2xp5", "q", "RDLB", "qn")
    n.add("NAND2xp5" if masked else "NAND2x1", "qn", "RDL", "q")
    n.add("INVx3", "rd", "qn")
    return n.with_lvt() if lvt else n


def mask_slice(bits: int) -> Netlist:
    """The register for a mask bit that `bits` bits of an array share."""
    n = Netlist("mask_slice", ("clk", "mask", "WM"))
    n.add("DFFHQNx1", "mn", "clk", "mask")
    n.add("INVx5" if bits <= 9 else "INVx8", "WM", "mn")
    return n
