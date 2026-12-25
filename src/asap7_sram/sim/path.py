"""Simulate one read or write through the circuits in circuits.py: wordline driver, bitcells, precharge,
muxes, sense amplifier and write driver.

What is modelled
  * The slowest cell: far from the wordline driver, and at the far end of its bitline.
  * On the selected row every cell is a full bitcell, dummy columns included. They load the wordline, and
    show whether cells in columns that are not addressed keep their data.
  * Every column has its precharge, muxes and bitlines. The off pass-gates of its other rows and of the
    dummy rows are lumped into one transistor per piece of bitline; that loads it like full cells do.
    Those rows store the opposite of the selected cell, which leaks into the bitline that should stay
    high and so gives the smallest split.
  * One bit has a sense amplifier and a write driver. Outputs carry no load besides the wires.
  * Wires, vias and contacts are lumped from extractions, see pex/values.py: bitlines per row, wordlines per
    column, the inside of the bitcell, and the nets between the stages of the blocks. `level` picks the
    optimistic or pessimistic set. 4 x 4 cells and their blocks with every extracted resistor and capacitor,
    and only the further rows and columns lumped, give the same times within 3 ps for 16 and 64 x 32 cells.

What is not
  * Devices are nominal, because the PDK has no mismatch models. Only the sense amplifier gets a threshold
    difference, OFFSET, which is an assumption. Without it the amplifier is perfectly symmetric, decides
    correctly from microvolts, and a read passes even if SAE comes before the wordline.
  * Control signals are ideal ramps that reach everything at once. line_delay has what the slowest lines add.

Times are in ps and count from the middle of the edge on the wordline driver's input.
"""
from dataclasses import dataclass, replace

from .. import control
from ..cells.wl_driver import LongWlDriver, driver
from ..circuits import (MASKED_WRITE_DRIVER, MUX, PRECHARGE, READ_MUX, SENSE_AMP, WL_DRIVER, WRITE_DRIVER,
                        WRITE_MUX, Circuit, bitcell)
from ..macro import predecode
from ..pex.values import values
from . import ngspice

OFFSET = 0.030  # V, assumed difference between the sense amplifier's two input NMOS

EDGE = 8.0  # ps, 0 to 100 % of every control signal
START = 60.0  # ps before the wordline driver's input switches
SETTLE = 80.0  # ps after the wordline should have closed


@dataclass(frozen=True)
class Read:
    wl_delay: float | None  # ps until the far end of the wordline is at half the supply
    bitline_split: float  # mV when SAE is at half the supply; negative means the wrong way round
    sense_split: float  # mV, the same on the sense lines
    latched: bool  # the sense lines end up at full swing with the right value
    cell_kept: bool
    neighbours_kept: bool  # cells of the same row in columns that are not addressed

    @property
    def ok(self) -> bool:
        return self.latched and self.cell_kept and self.neighbours_kept


@dataclass(frozen=True)
class Write:
    wl_delay: float | None
    flip_time: float | None  # ps until the cell's two sides cross
    written: bool  # the cell holds the new value at full swing after the wordline has closed
    kept: bool  # it holds the old one, as it should with the write mask low
    neighbours_kept: bool

    @property
    def ok(self) -> bool:
        return self.written and self.neighbours_kept


def pi(name: str, a: str, b: str, ohm: float, fF: float) -> str:
    """A piece of wire from a to b."""
    return f"r{name} {a} {b} {ohm:.6g}\nc{name}a {a} 0 {fF / 2:.6g}f\nc{name}b {b} 0 {fF / 2:.6g}f\n"


def cell_spice(level: str = "nominal", fins=(1, 1, 1)) -> str:
    """Subcircuit of the bitcell with the resistance of its contacts and all capacitance inside it."""
    v = values(level)
    inner = {("BL", "b"): v["cell_bl_ohm"], ("BLB", "bb"): v["cell_bl_ohm"], ("WL", "w"): v["cell_wl_ohm"],
             ("Q", "gq"): v["cell_gate_ohm"], ("QB", "gqb"): v["cell_gate_ohm"],
             ("Q", "pq"): v["cell_pu_ohm"], ("QB", "pqb"): v["cell_pu_ohm"],
             ("VDD", "d"): 2 * v["cell_vdd_ohm"], ("VDD", "e"): 2 * v["cell_vdd_ohm"],  # contacts for two cells
             ("VSS", "s"): v["cell_vss_ohm"], ("VSS", "t"): v["cell_vss_ohm"]}
    caps = {("Q", "QB"): v["q_qb"], ("Q", "WL"): v["q_wl"], ("QB", "WL"): v["q_wl"], ("BL", "WL"): v["bl_wl"],
            ("BLB", "WL"): v["bl_wl"], ("Q", "VSS"): v["q"], ("QB", "VSS"): v["q"]}
    pu, pg, pd = fins
    cell = bitcell(fins)
    return "\n".join([
        f".subckt {cell.name} {' '.join(cell.pins)}",
        *(f"R{i} {a} {b} {ohm}" for i, ((a, b), ohm) in enumerate(inner.items())),
        *(f"C{i} {a} {b} {fF}f" for i, ((a, b), fF) in enumerate(caps.items())),
        f"N0 pq gqb d VDD 0 pmos_sram l=20n nfin={pu}", f"N1 pqb gq e VDD 0 pmos_sram l=20n nfin={pu}",
        f"N2 Q gqb s VSS 0 nmos_sram l=20n nfin={pd}", f"N3 QB gq t VSS 0 nmos_sram l=20n nfin={pd}",
        f"N4 b w Q VSS 0 nmos_sram l=20n nfin={pg}", f"N5 bb w QB VSS 0 nmos_sram l=20n nfin={pg}",
        f".ends {cell.name}"])


def _with_caps(circuit: Circuit, caps: dict[tuple[str, str], float]) -> str:
    *lines, end = circuit.spice().splitlines()
    return "\n".join([*lines, *(f"C{i} {a} {b} {fF}f" for i, ((a, b), fF) in enumerate(caps.items())), end])


def block_spice(level: str = "nominal") -> str:
    """Subcircuits of all blocks but the sense amplifier. Capacitance on their pins belongs to the lines."""
    v = values(level)
    return "\n".join([
        *(c.spice() for c in (PRECHARGE, READ_MUX, WRITE_MUX)),
        _with_caps(WL_DRIVER, {("WLB", "WL"): v["wlb_wl"], ("WLB", "XA"): v["wlb_in"], ("WLB", "XB"): v["wlb_in"],
                               ("WLB", "VSS"): v["wlb"]}),
        *(_with_caps(circuit, {("DN", "D"): v[f"{kind}dn_d"], ("DN", "WDL"): v[f"{kind}dn_wdl"],
                               ("DN", "VSS"): v[f"{kind}dn"]})
          for circuit, kind in ((WRITE_DRIVER, ""), (MASKED_WRITE_DRIVER, "masked_")))])


def _source(name: str, vdd: float, first: int, *edges: float) -> str:
    """Ramps between 0 and vdd, starting at level `first`, centred on the given times."""
    level, points = first, [(0.0, first)]
    for t in edges:
        points += [(t - EDGE / 2, level), (t + EDGE / 2, 1 - level)]
        level = 1 - level
    if any(b[0] <= a[0] for a, b in zip(points, points[1:])):
        raise ValueError(f"the edges of {name} overlap: {edges}")
    return f"v{name} {name} 0 pwl({' '.join(f'{t}p {vdd * v}' for t, v in points)})\n"


def amp_spice(level: str, offset: float, bit: int) -> str:
    """The sense amplifier, with the NMOS that must win `offset` volts harder to turn on."""
    v = values(level)
    loser = "RDL" if bit == 0 else "RDLB"
    victim = next(m for m in SENSE_AMP.devices if m.model[0] == "n" and m.d == loser)
    devices = tuple(replace(m, g="SHIFTED") if m is victim else m for m in SENSE_AMP.devices)
    *lines, end = _with_caps(Circuit(SENSE_AMP.name, SENSE_AMP.pins, devices), {
        ("TAIL", "SAE"): v["tail_sae"], ("TAIL", "RDL"): v["tail_rdl"], ("TAIL", "RDLB"): v["tail_rdl"],
        ("TAIL", "VSS"): v["tail"]}).splitlines()
    return "\n".join([*lines, f"Voffset {victim.g} SHIFTED {offset}", end])


def sense_lines(name: str, mux: tuple[str, str], amp: tuple[str, str], level: str) -> str:
    """RDL and RDLB between the read mux of the farthest column and the sense amplifier."""
    v = values(level)
    s = "".join(pi(f"{name}{i}", a, b, v["rdl_ohm"], v["rdl"]) for i, (a, b) in enumerate(zip(mux, amp)))
    return s + "".join(f"c{name}x{i} {a} {b} {v['rdl_rdlb'] / 2}f\n" for i, (a, b) in enumerate((mux, amp)))


def _circuit(rows: int, cols: int, fins, stored: int, vdd: float, offset: float, bit: int, level: str,
             masked: bool) -> str:
    """Everything but the control signals. The addressed column is the last one."""
    if rows < 2 or cols < MUX or cols % MUX:
        raise ValueError(f"need at least 2 rows, and columns in multiples of {MUX}")
    v = values(level)
    s = "\n".join([block_spice(level), cell_spice(level, fins), amp_spice(level, offset, bit)])
    s += f"\nvdd vdd 0 {vdd}\nvss vss 0 0\n.option klu\n"
    wl = v["wl"] - 2 * v["q_wl"] - 2 * v["bl_wl"]  # the cells bring the rest

    def cell(name, bl, blb, wl, value):
        return (f"x{name} {bl} {blb} {wl} q{name} qb{name} vdd vss bitcell\n"
                f".ic v(q{name})={vdd * value} v(qb{name})={vdd * (1 - value)}\n")

    s += "xdriver xa vdd wl vdd vss wl_driver\n"
    s += pi("wl0", "wl", "w0", v["wl_lead_ohm"], v["wl_end"] + wl) + cell("d0", "vdd", "vdd", "w0", 0)
    for c in range(cols + 1):
        s += pi(f"wl{c + 1}", f"w{c}", f"w{c + 1}", v["wl_ohm"], wl)
    s += cell("d1", "vdd", "vdd", f"w{cols + 1}", 1)

    for c in range(cols):
        selected = c == cols - 1
        value = stored if selected else c % 2
        s += cell(c, f"bl{c}_0", f"blb{c}_0", f"w{c + 1}", value)
        others = rows - 1 + 2  # one dummy row at each end
        pieces = min(8, others) if selected else 1
        for net, far in (("bl", 1 - value), ("blb", value)):
            for i in range(pieces):
                count = others * (i + 1) // pieces - others * i // pieces
                a, b = f"{net}{c}_{i}", f"{net}{c}_{i + 1}"
                s += pi(f"{net}{c}_{i}", a, b, v["bl_ohm"] * (rows + 2) / pieces, v["bl"] * (rows + 2) / pieces)
                s += f"noff{net}{c}_{i} {b} 0 {'vdd' if far else 0} 0 0 nmos_sram l=20n nfin={count * fins[1]}\n"
            s += f"c{net}{c}_less {net}{c}_0 0 {-v['bl_wl']}f\n"  # the full cell brings this one
            # to the precharge, on to the write mux, where the node has the plain name, and to the read mux
            ohm = [0, v["bl_pre_ohm"], v["bl_wmux_ohm"], v["bl_rmux_ohm"]]
            for i, (a, b) in enumerate(((f"{net}{c}_{pieces}", f"{net}{c}p"), (f"{net}{c}p", f"{net}{c}"),
                                        (f"{net}{c}", f"{net}{c}r"))):
                s += pi(f"{net}{c}_out{i}", a, b, ohm[i + 1] - ohm[i], v["bl_end"] / 3)
            s += f"r{net}{c}_p {net}{c}p {net}{c}ps {v['bl_stub_ohm']}\n"
        s += f"xpre{c} bl{c}ps blb{c}ps pchb vdd vss precharge\n"
        in_bit = c >= cols - MUX
        rdl, wdl = ("rdlm rdlbm", "wdlm wdlbm") if in_bit else ("vdd vdd", "vdd vdd")
        s += f"xrm{c} bl{c}r blb{c}r {'yb' if selected else 'vdd'} {rdl} vdd vss read_mux\n"
        s += f"xwm{c} bl{c} blb{c} {'wy' if selected else 'vss'} {wdl} vdd vss write_mux\n"
        s += f".ic v(bl{c})={vdd} v(blb{c})={vdd}\n"
    s += sense_lines("rdl", ("rdlm", "rdlbm"), ("rdl", "rdlb"), level)
    kind = "masked_" if masked else ""
    for net in ("wdl", "wdlb"):  # wdl_ohm goes to the mux with its contact
        s += pi(net, net, f"{net}m", v[f"{kind}wdl_ohm"], v[f"{kind}wdl"])
    s += "xsense rdl rdlb sae spcb vdd vss sense_amp\n"
    s += f"xwrite d {'wm ' if masked else ''}wdl wdlb vdd vss {kind}write_driver\n"
    return s


class _Waves:
    def __init__(self, rows, nodes, vdd, start):
        self.t = [r[0] * 1e12 - start for r in rows]
        self.v = {n: [r[i + 1] for r in rows] for i, n in enumerate(nodes)}
        self.vdd = vdd

    def split(self, a: str, b: str, t: float) -> float:
        """v(a) - v(b) in mV at time t."""
        i = min(range(len(self.t)), key=lambda i: abs(self.t[i] - t))
        return 1000 * (self.v[a][i] - self.v[b][i])

    def first(self, test, after: float = 0.0) -> float | None:
        return next((t for i, t in enumerate(self.t) if t >= after and test(i)), None)

    def wl_delay(self, node: str) -> float | None:
        return self.first(lambda i: self.v[node][i] > self.vdd / 2, -START)

    def holds(self, cell, value: int, t: float) -> bool:
        return self.split(f"q{cell}", f"qb{cell}", t) * (1 if value else -1) > 900 * self.vdd


def _simulate(rows, cols, corner, fins, stored, vdd, offset, bit, level, controls, stop) -> _Waves:
    nodes = [f"w{cols}", f"bl{cols - 1}", f"blb{cols - 1}", "rdl", "rdlb"]
    nodes += [f"{q}{c}" for c in range(cols) for q in ("q", "qb")]
    circuit = _circuit(rows, cols, fins, stored, vdd, offset, bit, level, "wm" in controls)
    for name, (first, edges) in controls.items():
        circuit += _source(name, vdd, first, *(START + t for t in edges))
    res = ngspice.run(circuit, {"tran": (f"tran 0.5p {START + stop}p", [f"v({n})" for n in nodes])},
                      corner, timeout=300)["tran"]
    waves = _Waves(res, nodes, vdd, START)
    if waves.t[-1] < stop - 1:
        raise RuntimeError(f"the simulation stopped at {waves.t[-1]:.0f} ps of {stop:.0f} ps")
    before = -EDGE
    if not all(waves.holds(c, stored if c == cols - 1 else c % 2, before) for c in range(cols)):
        raise RuntimeError("the cells did not start with the data they should hold")
    return waves


def _neighbours_kept(waves: _Waves, cols: int, t: float) -> bool:
    return all(waves.holds(c, c % 2, t) for c in range(cols - 1))


def _read_controls(sae_delay, wl_width, sense) -> dict:
    close = wl_width + 30  # when the bitlines are precharged again
    off = [sae_delay] if sense else []
    early = min(0.0, sae_delay - 2 * EDGE) if sense else 0.0
    return {"xa": (0, (0, wl_width)), "pchb": (0, (early, close)), "spcb": (0, (early,)), "yb": (1, (early, *off)),
            "sae": (0, off), "wy": (0, ()), "d": (0, ())}


def read(rows: int, cols: int, corner: str = "TT", bit: int = 0, sae_delay: float = 100.0,
         vdd: float = 0.7, fins=(1, 1, 1), offset: float = OFFSET, wl_width: float | None = None,
         level: str = "nominal") -> Read:
    """Read a cell that stores `bit`. SAE rises and the read mux closes `sae_delay` after the address. The
    sense amplifier's offset is always against the right answer."""
    wl_width = max(200.0, sae_delay + 100) if wl_width is None else wl_width
    stop = wl_width + SETTLE
    controls = _read_controls(sae_delay, wl_width, True)
    w = _simulate(rows, cols, corner, fins, bit, vdd, offset, bit, level, controls, stop)
    sign, last = (1 if bit else -1), cols - 1
    return Read(
        wl_delay=w.wl_delay(f"w{cols}"),
        bitline_split=sign * w.split(f"bl{last}", f"blb{last}", sae_delay),
        sense_split=sign * w.split("rdl", "rdlb", sae_delay),
        latched=sign * w.split("rdl", "rdlb", wl_width) > 900 * vdd,
        cell_kept=w.holds(last, bit, stop), neighbours_kept=_neighbours_kept(w, cols, stop))


def sense_delay(rows: int, cols: int, corner: str = "TT", split: float = 100.0, bit: int = 0,
                vdd: float = 0.7, fins=(1, 1, 1), window: float = 300.0,
                level: str = "nominal") -> float | None:
    """ps until the sense lines are `split` mV apart, or None if that takes longer than `window`."""
    w = _simulate(rows, cols, corner, fins, bit, vdd, 0.0, bit, level, _read_controls(0.0, window, False), window)
    sign = 1 if bit else -1
    return w.first(lambda i: sign * 1000 * (w.v["rdl"][i] - w.v["rdlb"][i]) >= split)


def write(rows: int, cols: int, corner: str = "TT", bit: int = 0, vdd: float = 0.7, fins=(1, 1, 1),
          wl_width: float = 200.0, select: bool = True, mask: int | None = None, level: str = "nominal") -> Write:
    """Write `bit` into a cell that stores the opposite. With select=False the write mux stays off. `mask` is the
    level of WM, and takes the write driver that has this input."""
    stop = wl_width + SETTLE
    controls = {"xa": (0, (0, wl_width)), "pchb": (0, (0, wl_width + 30)), "spcb": (0, ()), "yb": (1, ()),
                "sae": (0, ()), "wy": (0, (0, wl_width) if select else ()), "d": (bit, ())}
    if mask is not None:
        controls["wm"] = (mask, ())
    w = _simulate(rows, cols, corner, fins, 1 - bit, vdd, 0.0, bit, level, controls, stop)
    last = cols - 1
    return Write(
        wl_delay=w.wl_delay(f"w{cols}"),
        flip_time=w.first(lambda i: (w.v[f"q{last}"][i] > w.v[f"qb{last}"][i]) == bool(bit)),
        written=w.holds(last, bit, stop), kept=w.holds(last, 1 - bit, stop),
        neighbours_kept=_neighbours_kept(w, cols, stop))


@dataclass(frozen=True)
class Line:
    """ps after the middle of the edge on the input of the line's driver, at half the supply."""
    driver: float  # the driver's output
    far: float  # the gate farthest from it
    off: float  # the same gate at 0.2 V from its supply, which is when a PMOS counts as off


def line_delay(line: str, rows: int, cols: int, cell: str, corner: str = "TT", vdd: float = 0.7,
               level: str = "nominal") -> Line:
    """Rising edge on one of the lines that the time from clock to data depends on: PCHB along the columns, or XA
    along the rows. `cell` is the standard cell that drives it, with its other inputs high."""
    v, far = values(level), (cols // MUX if line == "PCHB" else rows) - 1
    s = "\n".join([block_spice(level), control.extracted_cell(cell)])
    s += f"\nvdd vdd 0 {vdd}\nvss vss 0 0\n.option klu\n"
    pins = {"VDD": "vdd", "VSS": "vss", "A": "in", "Y": "out"}
    s += f"xline {' '.join(pins.get(p, 'vdd') for p in control.library()[cell].pins)} {cell}_ASAP7_75t_R\n"
    if line == "PCHB":
        lead, ohm, fF = v["pchb_lead_ohm"], v["pchb_ohm"], v["pchb"]
        s += f"cend out 0 {v['pchb_end']}f\n"
        s += "".join(f"xp{i}_{c} vdd vdd n{i} vdd vss precharge\n" for i in range(far + 1) for c in range(MUX))
    else:
        fast, every = driver(rows) is LongWlDriver, predecode(rows)[0]
        lead, ohm, fF = 0.01, *((v["xa_m4_ohm"], v["xa_m4"]) if fast else (v["bl_ohm"], v["xa"]))
        if not fast:
            s += f"cend out 0 {v['xa_end']}f\n"
        for i in range(far, -1, -every):  # the other input low, as in all drivers but one
            s += f"xd{i} n{i} vss wl{i} vdd vss wl_driver\n"
            s += "" if fast else f"cd{i} n{i} 0 {v['xa_load']}f\n"
    s += pi("lead", "out", "in_0", lead, 0)
    for i in range(far + 1):
        s += pi(f"line{i}", f"n{i - 1}" if i else "in_0", f"n{i}", ohm, fF)
    s += _source("in", vdd, 0, START)
    res = ngspice.run(s, {"tran": ("tran 0.2p 400p", ["v(out)", f"v(n{far})"])}, corner, timeout=300)["tran"]
    w = _Waves(res, ["out", "far"], vdd, START)

    def reaches(node, volts):
        t = w.first(lambda i: w.v[node][i] > volts, -START)
        if t is None:
            raise RuntimeError(f"{line} does not rise within the simulated time")
        return t

    return Line(reaches("out", vdd / 2), reaches("far", vdd / 2), reaches("far", vdd - 0.2))


def needed_split(corner: str = "TT", offset: float = OFFSET, vdd: float = 0.7, within: float = 100.0,
                 level: str = "nominal") -> int:
    """Smallest split in whole mV from which the sense amplifier alone reaches full swing the right way
    within `within` ps, with the read mux off and the higher sense line at vdd. The lines carry the same load
    as in `read`."""
    tries = range(0, 151)
    s = "\n".join([READ_MUX.spice(), amp_spice(level, offset, 0)]) + f"\nvdd vdd 0 {vdd}\nvss vss 0 0\n.option klu\n"
    s += _source("sae", vdd, 0, 20)
    for mv in tries:
        s += f"xs{mv} a{mv} b{mv} sae vdd vdd vss sense_amp\n"
        s += sense_lines(f"l{mv}_", (f"am{mv}", f"bm{mv}"), (f"a{mv}", f"b{mv}"), level)
        s += "".join(f"xm{mv}_{i} vdd vdd vdd am{mv} bm{mv} vdd vss read_mux\n" for i in range(MUX))
        s += "".join(f".ic v(a{m}{mv})={vdd - mv / 1000} v(b{m}{mv})={vdd}\n" for m in ("", "m"))
    nodes = [f"v({n}{mv})" for mv in tries for n in "ab"]
    last = ngspice.run(s, {"tran": (f"tran 0.5p {20 + within}p", nodes)}, corner, timeout=300)["tran"][-1]
    good = [last[2 + 2 * i] - last[1 + 2 * i] > 0.9 * vdd for i in tries]
    first = next((i for i in tries if all(good[i:])), None)
    if first is None:
        raise RuntimeError(f"even {tries[-1]} mV is not enough")
    return first
