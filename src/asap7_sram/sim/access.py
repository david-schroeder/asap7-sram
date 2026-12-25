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
  * The control logic's wires, each with its length in the first macro and the values of an average wire.
  * An offset of path.OFFSET in every sense amplifier. It is against a 1 in even bits and against a 0 in odd
    ones, or the other way round with flip=True.

What is not
  * No coupling between lines that switch, no resistance inside the control logic's cells, no mismatch
    besides the offset.
  * Wires of nets that the first macro does not have. They are guesses, see _um.
"""
from collections import Counter
from itertools import product

from .. import control, macro
from ..cells.wl_driver import LongWlDriver, driver
from ..circuits import MUX, SENSE_AMP
from ..pex.process import per_um, process
from ..pex.values import values
from ..pex.wires import LENGTHS
from . import ngspice, path
from .cycles import HOLD, RD_LOAD, SETUP, SLEW, START, TAIL, THRESHOLD, Op, Result, Waves, clock, judge, probes, wave

# fF per um by level: an average signal wire in the ASAP7 platform of OpenROAD-flow-scripts (setRC.tcl), times
# what process.py makes of the same capacitance tables. An extraction of the first macro gives 0.08 to 0.13
ROUTED = {"low": 0.121, "nominal": 0.139, "high": 0.173}
JOINT = {"low": 40.0, "nominal": 120.0, "high": 250.0}  # ohm of the vias and contacts at each end of a wire
LOCAL = 1.0  # um, a wire of the control logic that the first macro does not have
BIT = MUX * 0.216  # um, the clock's way past one bit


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


def _circuit(d: _Deck, rows: int, cols: int, bits: tuple[int, ...], logic: control.Netlist,
             memory: dict[int, int], flip: bool, wires: dict[str, float], lvt: bool,
             bit_slice: control.Netlist | None = None) -> None:
    """The array of a macro. A `bit_slice` of banks.py has further pins; `off` is one node, the others one per bit."""
    n_bits, v, extracted = cols // MUX, values(d.level), d.level != "low"
    bit_slice = bit_slice or control.bit_slice(lvt)
    d.add(path.block_spice(d.level), path.cell_spice(d.level),
          *(path.amp_spice(d.level, path.OFFSET, b).replace(SENSE_AMP.name, f"{SENSE_AMP.name}{b}") for b in (0, 1)),
          SENSE_AMP.spice(), control.spice_cells(logic, bit_slice, extracted=extracted),
          *(n.spice(_inside(n, wires, d.level)) for n in (logic, bit_slice)))

    # --- control logic and its lines ---------------------------------------------------------
    outputs = [p for p in logic.pins if p.isupper()]
    pins = {"clk": "ck", **{p: f"c_{p}" for p in outputs}}
    d.add(f"xcontrol {' '.join(pins.get(p, p) for p in logic.pins)} vdd vss control")
    for g in logic.gates:  # start with ACT low, whatever the flip-flops do on their own
        if g.cell.startswith("DFF"):
            d.add(f".ic v(xcontrol.x{g.name}.{control.state_net(g.cell, extracted)})=0")
    d.add(f".ic v(xcontrol.act)=0 v(xcontrol.actn)={d.vdd}")
    for p in outputs:
        d.routed(f"c_{p}", p, _um(p, wires))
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
    for r in range(rows):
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

    for b in range(n_bits):
        d.x("bit_slice", f"ck_{b}", f"wd{b}" if b in bits else "vss", f"Dc{b}", f"rdlc{b}", f"rdlbc{b}",
            *(p if p == "off" else f"{p}{b}" for p in bit_slice.pins[5:]))
        for a, z, net in ((f"Dc{b}", f"D{b}", "D"), (f"rdl{b}", f"rdlc{b}", "RDL"), (f"rdlb{b}", f"rdlbc{b}", "RDLB")):
            d.routed(a, z, _um(net, wires))
        if "rd" in bit_slice.pins:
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


def simulate(ops: list[Op], corner: str = "TT", cycle: float = 300.0, rows: int = 16, cols: int = 32,
             bits: tuple[int, ...] | None = None, logic: control.Netlist | None = None, vdd: float = 0.7,
             memory: dict[int, int] | None = None, flip: bool = False, setup: float = SETUP,
             hold: float = HOLD, step: float = 1.0, level: str = "nominal", high: float = 0.5,
             wires: dict[str, float] = LENGTHS, lvt: bool = False, temperature: float = ngspice.ROOM) -> Result:
    """Run `ops`, one per clock cycle of `cycle` ps. Only the first and the last row can be addressed.
    `memory` is what they hold at the start, by address; `logic` replaces the control logic, and `lvt` puts LVT cells
    on the critical path of the bit slices and of the control logic, if that is not replaced. `level` picks the
    wires, one of pex.process.LEVELS, and `wires` has the length of each in um. `high` is the part of a cycle that
    clk is high."""
    n_bits = cols // MUX
    bits = (0, n_bits - 1) if bits is None else bits
    real = (0, rows - 1)
    if any(op.addr // MUX not in real for op in ops):
        raise ValueError(f"only the addresses of rows {real} have real cells")
    memory = {MUX * r + c: 0 for r in real for c in range(MUX)} | (memory or {})
    d = _Deck(vdd, level)
    _circuit(d, rows, cols, bits, logic or control.control(rows, lvt=lvt), memory, flip, wires, lvt)

    stop = START + len(ops) * cycle + TAIL
    d.source("clk", clock(len(ops), cycle, high))
    d.source("ce", wave(ops, lambda op: int(op.ce), cycle, setup, hold))
    d.source("we", wave(ops, lambda op: int(op.we), cycle, setup, hold))
    for i in range((MUX * rows).bit_length() - 1):
        d.source(f"addr{i}", wave(ops, lambda op, i=i: op.addr >> i & 1, cycle, setup, hold))
    for b in bits:
        d.source(f"wd{b}", wave(ops, lambda op, b=b: op.data >> b & 1, cycle, setup, hold))

    nodes = probes(rows, bits)
    res = ngspice.run("\n".join(d.lines), {"tran": (f"tran {step}p {stop}p", [f"v({n})" for n in nodes])},
                      corner, timeout=600, temperature=temperature)["tran"]
    w = Waves(res, nodes)
    if w.t[-1] < stop - 1:
        raise RuntimeError(f"the simulation stopped at {w.t[-1]:.0f} ps of {stop:.0f} ps")

    return judge(w, ops, cycle, rows, bits, memory, vdd, stop)


def _input_circuits() -> dict[str, control.Netlist]:
    """What each kind of input goes through before it no longer matters when it changes, with its last pin or
    two as output: a register's QN, the line that an address bit selects when it is 1 or 0, and ACT. The cells
    are those of the control logic."""
    cell = {net: g.cell for g in control.control(16).gates for p, net in g.nets.items() if p in control.OUTPUTS}
    register = control.Netlist("register", ("ck", "d", "qn"))
    register.add(cell["wen"], "qn", "ck", "d")
    address = control.Netlist("address", ("closed", "wlen", "d", "line1", "line0"))
    address.add(cell["a2"], "a1", CLK="closed", D="d")
    address.add(cell["an2"], "a0", "a1")
    for v in "10":
        address.add(cell["XA0"], f"line{v}", "wlen", address.add(cell["dec0"], f"dec{v}", f"a{v}", f"a{v}"))
    start = control.Netlist("start", ("clk", "d", "act"))
    start.add(cell["en"], "en", CLK="clk", D="d")
    start.add(cell["set_n"], "set_n", "clk", "en", "VDD")
    start.add(cell["act"], "act", "set_n", "actn")
    start.add(cell["actn"], "actn", "act", "VDD")
    start.add(cell["wlen"], "wlen", "act")
    start.add(cell["busy"], "busy", "set_n", "actn", "VDD")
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
              "wlen": "xcontrol.wlen"}
    d.add(*(f"e{name} e{name} 0 {node} 0 1" for name, node in clocks.items()))
    kinds = [("we_in", "register", ("clk",)), ("wd_in", "register", ("near",)), ("wd_in", "register", ("far",)),
             ("addr_in", "address", ("closed", "wlen")), ("ce_in", "start", ("once",))]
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
    w = Waves(ngspice.run("\n".join(d.lines), {"tran": (f"tran 1p {stop}p", [f"v({n})" for n in names])},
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
