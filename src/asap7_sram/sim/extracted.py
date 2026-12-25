"""Simulate whole clock cycles of a finished macro as it is drawn: all transistors, wires and contacts that
pex.extract finds in the layout.

What is modelled
  * Every transistor of the control logic, the bit slices, the wordline drivers and the column circuits.
  * Two rows of cells: the first, at the far end of the bitlines, and the last. The pass-gates of all other rows
    stay as loads, on the bitlines turned off and on their own wordlines with the other two pins grounded. Dummy
    cells are treated the same way.
  * The resistance and capacitance of the extraction, with coupling between all lines, made smaller by pex.reduce.
  * An offset of path.OFFSET in every sense amplifier, as in access.py.

What is not
  * Supply wires from M1 up are ideal. The contacts between them and the transistors are not.
  * Devices are nominal but for that offset.

The deck starts with ACT low, all bitlines precharged and the cells as given. The runs are judged by the rules of
cycles.py, so that the two can be compared.
"""
from collections import defaultdict
from dataclasses import dataclass, replace

import klayout.db as kdb

from .. import pex
from ..circuits import MUX
from ..macro_layout import MacroLayout
from ..macro_layout.floorplan import ROW
from ..pex.extract import GROUND, METALS, SUPPLIES, Device, Extraction
from ..pex.reduce import Network, reduce
from . import cycles, ngspice, path
from .cycles import START, TAIL, Op, Result

VDD = "vdd"
ROWS_PER_LOAD = 16  # rows whose turned-off pass-gates are put on one point of a bitline
TAU = 0.2  # ps, see pex.reduce. With 0.02 the delays are the same within 0.1 ps
STEPS = (2.0, 1.0)  # ps between two points of a simulation at most; both give the same delays within 0.3 ps
OPTIONS = ".option klu trtol=7"  # the usual trtol of 1 gives the same delays and takes 20 % longer
FULL = 0.8  # part of the supply between 10 and 90 %, where a slew counts
SLEW = FULL * cycles.SLEW  # ps, that of access.py


@dataclass(frozen=True)
class Model:
    """A macro ready to simulate. Bits, columns and rows are numbered as in the netlist."""
    network: Network
    rows: int
    bits: int
    nodes: dict[str, str]  # what access.py calls a node -> its name in the network
    amps: dict[int, dict[str, str]]  # bit -> net on the gate, RDL or RDLB -> input transistor of the sense amplifier
    start: dict[str, float]  # node -> its voltage at the start as a part of the supply, but for the cells
    of: dict[str, str]  # node -> net
    hidden: dict[str, str]  # nets of the netlist without a label in the layout -> their names here
    logic: frozenset[str]  # transistors of the standard cells and of the wordline drivers
    cells: int  # bitcells in the layout, with dummies
    fins: tuple[int, int, int]  # of a cell's pull-up, pass-gate and pull-down

    @property
    def words(self) -> int:
        return self.rows * MUX


def model(built: MacroLayout, layout: kdb.Layout, cell: kdb.Cell | None = None, level: str = "nominal") -> Model:
    """Extract the macro, or `cell` if that is given: a copy with the same names in the same places."""
    if not isinstance(built, MacroLayout):
        raise ValueError(f"{built.cell.name} has several arrays, and only macros of one can be simulated as a whole")
    return from_extraction(built, pex.extract(layout, cell or built.cell, pex.process(level)))


def from_extraction(built: MacroLayout, e: Extraction) -> Model:
    rows, cols, bits = built.plan.rows, built.plan.cols, built.plan.cols // MUX
    real = (0, rows - 1)
    net, loads = _network(e, real, cols)
    of = {n: e.net.get(n, n) for n in {*e.net, VDD}} | {VDD: VDD}
    signals = [p for p in built.pins if p not in SUPPLIES]
    small = reduce(net, of, TAU, keep=[*signals, *(d.g for d in loads), *(d.d for d in loads)])
    small.devices += loads

    where = {n: e.where[n][1:] for n in e.where}
    find = _Finder(small, of, where)
    nodes = {p: p for p in signals}
    amps = {b: {g: find.device("nmos_rvt", g, {f"RDL{b}", f"RDLB{b}"} - {g}).name
                for g in (f"RDL{b}", f"RDLB{b}")} for b in range(bits)}
    place = {d.name: d for d in small.devices}
    for b in range(bits):
        nodes[f"rd{b}"] = f"rd_out[{b}]"
        for kind in ("RDL", "RDLB"):
            nodes[f"{kind.lower()}{b}"] = place[amps[b][f"{kind}{b}"]].g
        y = place[amps[b][f"RDL{b}"]].y
        for line in ("PCHB", "SPCB", "SAE", *(f"{x}{c}" for x in ("YB", "WY") for c in range(MUX))):
            nodes[f"{line}_{b}"] = find.gate(line, y)
        nodes[f"D{b}"] = find.gate(f"D{b}", y)
        for c in range(MUX):
            for i, r in ((0, 0), (4, rows - 1)):
                q, qb = (find.device("nmos_sram", f"WL{r}", {f"{x}{MUX * b + c}"}) for x in ("BL", "BLB"))
                for name, inner, d in (("BL", "q", q), ("BLB", "qb", qb)):
                    on_line = of[d.d] == f"{name}{MUX * b + c}"
                    nodes[f"{name}{b}_{c}_{i}"] = d.d if on_line else d.s
                    nodes[f"{inner}{r}_{b}_{c}"] = d.s if on_line else d.d
                if c == 0:
                    nodes[f"wl{r}_{b}"] = q.g
    for r in range(rows):
        if r not in real:
            nodes[f"wl{r}_0"] = next(d.g for d in loads if of[d.g] == f"WL{r}")

    hidden = _routed(built, e, ("ctl_act", "ctl_actn", "ctl_wen"))
    act = {hidden["ctl_act"]: 0.0, hidden["ctl_actn"]: 1.0}
    start = {n: 1.0 for d in small.devices for n in (d.d, d.g, d.s) if of[n].startswith("BL")}
    start |= {n: act[of[n]] for d in small.devices for n in (d.d, d.g, d.s) if of[n] in act}

    def in_logic(d: Device) -> bool:
        x, y = 1000 * d.x, 1000 * d.y
        return (any(r.x0 < x < r.x1 and r.y < y < r.y + ROW for r in built.plan.cell_rows)
                or not d.model.endswith("sram") and any(of[n].startswith(("XA", "XB", "WL")) for n in (d.g, d.d, d.s)))

    return Model(small, rows, bits, nodes, amps, start, of, hidden,
                 frozenset(d.name for d in small.devices if in_logic(d)), *_cells(e))


def _cells(e: Extraction) -> tuple[int, tuple[int, int, int]]:
    """How many bitcells there are, and their fins."""
    pull_ups = [d for d in e.devices if d.model == "pmos_sram"]
    gates = [d for d in e.devices if d.model == "nmos_sram" and e.net[d.g].startswith("WL")]
    inner = {e.net[n] for n in (gates[0].d, gates[0].s)}
    pull_down = next(d for d in e.devices if d.model == "nmos_sram" and d not in gates
                     and inner & {e.net[d.d], e.net[d.s]})
    return len(pull_ups) // 2, (pull_ups[0].nfin, gates[0].nfin, pull_down.nfin)


def _network(e: Extraction, real: tuple[int, ...], cols: int) -> tuple[Network, list[Device]]:
    """The extraction without the cells of all rows but the real ones, and transistors to load the lines in
    their place."""
    lines = {f"{x}{c}" for x in ("BL", "BLB") for c in range(cols)}
    inner: dict[str, int] = {}  # net inside a cell -> row
    sram = [d for d in e.devices if d.model.endswith("sram")]
    for d in sram:
        gate, ends = e.net[d.g], (e.net[d.d], e.net[d.s])
        if gate.startswith("WL") and lines & set(ends):
            inner[next(n for n in ends if n not in lines)] = int(gate[2:])
    devices = [d for d in e.devices if not d.model.endswith("sram")]
    off, wordlines = defaultdict(list), defaultdict(list)
    for d in sram:
        gate, ends = e.net[d.g], (e.net[d.d], e.net[d.s])
        rows = {inner[n] for n in (gate, *ends) if n in inner}
        if rows and rows <= set(real):
            devices.append(d)
            continue
        off_line = [n for n in (d.d, d.s) if e.net[n] in lines]
        if off_line:
            off[e.net[off_line[0]]].append((d, off_line[0]))
        if gate.startswith("WL"):
            wordlines[gate].append((d, d.g))
    loads = []

    def load(name: str, group: list[tuple[Device, str]], on_gate: bool) -> None:
        d, node = group[len(group) // 2]
        rest = {"d": GROUND, "g": GROUND, "s": GROUND} | {"g" if on_gate else "d": node}
        loads.append(replace(d, name=name, nfin=sum(x.nfin for x, _ in group), **rest))

    for line, group in off.items():
        group.sort(key=lambda x: x[0].x)
        count = max(1, round(len(group) / ROWS_PER_LOAD))
        for i in range(count):
            load(f"off{line}_{i}", group[len(group) * i // count:len(group) * (i + 1) // count], False)
    for line, group in wordlines.items():
        load(f"on{line}", sorted(group, key=lambda x: x[0].y), True)

    used = {e.net[n] for d in (*devices, *loads) for n in (d.d, d.g, d.s)} | {e.net[p] for p in e.pins}
    ideal = {"VDD": VDD, "VSS": GROUND}

    def node(n: str) -> str:
        own = e.net.get(n, GROUND)
        if own in ideal and (n == own or e.where.get(n, ("",))[0] in METALS):
            return ideal[own]
        return n if own in used else GROUND

    net = Network([replace(d, d=node(d.d), g=node(d.g), s=node(d.s)) for d in devices],
                  fixed=frozenset({GROUND, VDD}))
    for a, b, ohm, _ in e.resistors:
        if e.net.get(a) in used:
            net.resistor(node(a), node(b), ohm)
    for (a, b), fF in e.caps.items():
        net.cap(node(a), node(b), fF)
    return net, loads


class _Finder:
    """Transistors by the nets around them."""

    def __init__(self, net: Network, of: dict[str, str], where: dict[str, tuple[float, float]]):
        self.of, self.where, self.by_gate = of, where, defaultdict(list)
        for d in net.devices:
            self.by_gate[of[d.g]].append(d)

    def device(self, model: str, gate: str, ends: set[str]) -> Device:
        found = [d for d in self.by_gate[gate] if d.model == model and ends & {self.of[d.d], self.of[d.s]}]
        if len(found) != 1:
            raise ValueError(f"{len(found)} transistors {model} on {gate} and {ends} instead of one")
        return found[0]

    def gate(self, line: str, y: float) -> str:
        """The gate on a line that is nearest to a height."""
        if not self.by_gate[line]:
            raise ValueError(f"nothing is connected to {line}")
        return min(self.by_gate[line], key=lambda d: abs(d.y - y)).g


def _routed(built: MacroLayout, e: Extraction, names: tuple[str, ...]) -> dict[str, str]:
    """The names in the extraction of nets between standard cells. They have no labels, so they are found by
    where their wires are."""
    at = defaultdict(list)
    for n, (layer, x, y) in e.where.items():
        at[layer].append((1000 * x, 1000 * y, n))
    out = {}
    for name in names:
        found: dict[str, int] = defaultdict(int)
        for layer, (x0, y0, x1, y1) in built.routes[name].shapes:
            for x, y, n in at.get(layer, ()):
                if x0 <= x <= x1 and y0 <= y <= y1:
                    found[e.net[n]] += 1
        if not found:
            raise ValueError(f"the layout has no wire where {name} should be")
        out[name] = max(found, key=lambda n: found[n])
    return out


def deck(m: Model, vdd: float, memory: dict[int, int], flip: bool = False) -> list[str]:
    """The macro as ngspice lines, with a supply and the voltages at the start."""
    shifted = {}
    for b, inputs in m.amps.items():
        against = int((b % 2 == 0) ^ flip)  # the value that this amplifier's offset works against
        shifted[inputs[f"RDL{b}" if against else f"RDLB{b}"]] = f"shifted{b}"
    out = [f"vdd {VDD} 0 {vdd}"]
    out += [f"voffset{shifted[d.name][7:]} {d.g} {shifted[d.name]} {path.OFFSET}" for d in m.network.devices
            if d.name in shifted]
    out += replace(m.network, devices=[replace(d, g=shifted.get(d.name, d.g)) for d in m.network.devices]).spice()
    start = dict(m.start)
    for r in (0, m.rows - 1):
        for b in range(m.bits):
            for c in range(MUX):
                value = memory[MUX * r + c] >> b & 1
                start |= {m.nodes[f"q{r}_{b}_{c}"]: value, m.nodes[f"qb{r}_{b}_{c}"]: 1 - value}
    return out + [f".ic v({n})={vdd * v:g}" for n, v in start.items()]


def measure(m: Model, ops: list[Op], corner: str = "TT", cycle: float = 400.0, vdd: float = 0.7,
            memory: dict[int, int] | None = None, flip: bool = False, setup: float | dict[str, float] = cycles.SETUP,
            hold: float | dict[str, float] | None = cycles.HOLD, high: float = 0.5, temperature: float = ngspice.ROOM,
            clk_slew: float = SLEW, slew: float = SLEW,
            loads: tuple[float, ...] | None = None) -> tuple[Result, cycles.Waves]:
    """Run `ops`, one per clock cycle of `cycle` ps, like access.simulate. `setup` and `hold` can have one value for
    each input, as {"we_in": ...}. Without `hold`, inputs keep their value until `setup` before the next edge. Slews
    are 10 to 90 %, in ps, and `loads` are the fF on each output. The waves have the nodes of access.py, and the
    current out of the source of each supply and pin as i(vdd), i(clk), ..."""
    if any(op.ce and op.addr // MUX not in (0, m.rows - 1) for op in ops):
        raise ValueError(f"only the addresses of rows 0 and {m.rows - 1} have real cells")
    memory = {MUX * r + c: 0 for r in (0, m.rows - 1) for c in range(MUX)} | (memory or {})
    first = first_edge(clk_slew, slew)
    stop = first + len(ops) * cycle + TAIL
    lines = deck(m, vdd, memory, flip)
    inputs = {"ce_in": lambda op: int(op.ce), "we_in": lambda op: int(op.we)}
    inputs |= {f"addr_in[{i}]": lambda op, i=i: op.addr >> i & 1 for i in range((m.words - 1).bit_length())}
    inputs |= {f"wd_in[{b}]": lambda op, b=b: op.data >> b & 1 for b in range(m.bits)}
    lines.append(source("clk", cycles.clock(len(ops), cycle, high, clk_slew / FULL, first), vdd))
    for pin, value in inputs.items():
        name = pin.split("[")[0]
        before, after = (x[name] if isinstance(x, dict) else x for x in (setup, hold))
        points = (_steady(ops, value, cycle, before, slew / FULL, first) if after is None else
                  cycles.wave(ops, value, cycle, before, after, slew / FULL, first))
        lines.append(source(pin, points, vdd))
    lines += [f"Cload{b} rd_out[{b}] 0 {fF}f" for b, fF in enumerate(loads or (cycles.RD_LOAD,) * m.bits)]

    bits = tuple(range(m.bits))
    vectors = {n: f"v({m.nodes[n]})" for n in cycles.probes(m.rows, bits)}
    currents = {f"i({p})": f"i(v{p})" for p in ("clk", *inputs)} | {"i(vdd)": "i(vdd)"}
    w = transient(lines, vectors | currents, stop, corner, temperature)
    w.v |= {n: [-x for x in w.v[n]] for n in currents}  # ngspice counts the current into a source
    return cycles.judge(w, ops, cycle, m.rows, bits, memory, vdd, stop, first), w


def first_edge(clk_slew: float = SLEW, slew: float = SLEW) -> float:
    """ps from the start of `measure` to the first edge of clk."""
    return START + max(clk_slew, slew)


def _steady(ops: list[Op], value, cycle: float, setup: float, ramp: float, first: float) -> list[tuple[float, float]]:
    points = [(0.0, value(ops[0]))]
    for i, op in enumerate(ops):
        if value(op) != points[-1][1]:
            t = first + i * cycle - setup
            points += [(t - ramp / 2, points[-1][1]), (t + ramp / 2, value(op))]
    return points


def simulate(m: Model, ops: list[Op], **settings) -> Result:
    """The result of `measure`."""
    return measure(m, ops, **settings)[0]


def source(pin: str, points: list[tuple[float, float]], vdd: float) -> str:
    """An ideal voltage at a pin, through (ps, part of the supply)."""
    return f"v{pin} {pin} 0 pwl({' '.join(f'{t:.6g}p {vdd * v:.6g}' for t, v in points)})"


def transient(lines: list[str], vectors: dict[str, str], stop: float, corner: str, temperature: float,
              steps: tuple[float, ...] = STEPS) -> cycles.Waves:
    """Run up to `stop` ps and return the `vectors`, given as {name: ngspice vector}. If ngspice gives up it is run
    again with the next of `steps`."""
    def plain(text: str) -> str:  # ngspice takes no brackets in names
        return text.replace("[", "_").replace("]", "")

    for step in steps:
        rows = ngspice.run(plain("\n".join([OPTIONS, f".save {' '.join(vectors.values())}", *lines])),
                           {"tran": (f"tran {step}p {stop}p", list(map(plain, vectors.values())))},
                           corner, timeout=3000, temperature=temperature, keep=True)["tran"]
        w = cycles.Waves(rows, list(vectors))
        if w.t[-1] > stop - 1:
            return w
    raise RuntimeError(f"the simulation stopped at {w.t[-1]:.0f} ps of {stop:.0f} ps")
