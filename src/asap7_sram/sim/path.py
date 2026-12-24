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

What is not
  * Wires are estimates per length, see WIRES. There is no extraction yet. Contacts, vias and the short
    M1 pieces inside the cells are left out, so real bitlines and wordlines are slower than this.
  * Devices are nominal, because the PDK has no mismatch models. Only the sense amplifier gets a threshold
    difference, OFFSET, which is an assumption. Without it the amplifier is perfectly symmetric, decides
    correctly from microvolts, and a read passes even if SAE comes before the wordline.
  * Control signals are ideal ramps. Nothing here generates or distributes them.

Times are in ps and count from the middle of the edge on the wordline driver's input.
"""
from dataclasses import dataclass, replace

from ..circuits import (MUX, PRECHARGE, READ_MUX, SENSE_AMP, WL_DRIVER, WRITE_DRIVER, WRITE_MUX, Circuit,
                        bitcell)
from . import ngspice

# (ohm per um, fF per um) from flow/platforms/asap7/setRC.tcl in OpenROAD-flow-scripts, which fits them
# to routed standard cell blocks. Its M1 capacitance is a placeholder of zero, so M1 uses the value
# that the same file gives for an average signal wire.
WIRES = {"m1": (70.4175, 0.173323), "m2": (46.2311, 0.184542), "m3": (36.3251, 0.153955),
         "m4": (20.3083, 0.189434)}

# Lengths in um. The blocks are not drawn yet, so the last three are guesses.
ROW, COL = 0.108, 0.216
ROW_END = 0.162
BIT = MUX * COL
TO_READ_MUX = 1.0  # bitline over precharge, write_mux and read_mux
TO_SENSE_AMP = 0.5  # sense lines, after BIT on M3
TO_WRITE_DRIVER = 2.0  # write lines on M4, after BIT on M3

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
    neighbours_kept: bool

    @property
    def ok(self) -> bool:
        return self.written and self.neighbours_kept


def _wire(name: str, a: str, b: str, layer: str, um: float) -> str:
    r, c = WIRES[layer]
    return (f"r{name} {a} {b} {r * um:.6g}\nc{name}a {a} 0 {c * um / 2:.6g}f\n"
            f"c{name}b {b} 0 {c * um / 2:.6g}f\n")


def _source(name: str, vdd: float, first: int, *edges: float) -> str:
    """Ramps between 0 and vdd, starting at level `first`, centred on the given times."""
    level, points = first, [(0.0, first)]
    for t in edges:
        points += [(t - EDGE / 2, level), (t + EDGE / 2, 1 - level)]
        level = 1 - level
    if any(b[0] <= a[0] for a, b in zip(points, points[1:])):
        raise ValueError(f"the edges of {name} overlap: {edges}")
    return f"v{name} {name} 0 pwl({' '.join(f'{t}p {vdd * v}' for t, v in points)})\n"


def _sense_amp(offset: float, bit: int) -> str:
    """The sense amplifier, with the NMOS that must win `offset` volts harder to turn on."""
    loser = "RDL" if bit == 0 else "RDLB"
    victim = next(m for m in SENSE_AMP.devices if m.model[0] == "n" and m.d == loser)
    devices = tuple(replace(m, g="SHIFTED") if m is victim else m for m in SENSE_AMP.devices)
    lines = Circuit(SENSE_AMP.name, SENSE_AMP.pins, devices).spice().splitlines()
    return "\n".join([*lines[:-1], f"Voffset {victim.g} SHIFTED {offset}", lines[-1]])


def _circuit(rows: int, cols: int, fins, stored: int, vdd: float, offset: float, bit: int) -> str:
    """Everything but the control signals. The addressed column is the last one."""
    if rows < 2 or cols < MUX or cols % MUX:
        raise ValueError(f"need at least 2 rows, and columns in multiples of {MUX}")
    s = "\n".join([c.spice() for c in (WL_DRIVER, PRECHARGE, READ_MUX, WRITE_MUX, WRITE_DRIVER, bitcell(fins))]
                  + [_sense_amp(offset, bit)]) + f"\nvdd vdd 0 {vdd}\nvss vss 0 0\n"

    def cell(name, bl, blb, wl, value):
        return (f"x{name} {bl} {blb} {wl} q{name} qb{name} vdd vss bitcell\n"
                f".ic v(q{name})={vdd * value} v(qb{name})={vdd * (1 - value)}\n")

    s += "xdriver xa vdd wl vdd vss wl_driver\n"
    s += _wire("wl0", "wl", "w0", "m1", COL / 2) + cell("d0", "vdd", "vdd", "w0", 0)
    for c in range(cols + 1):
        s += _wire(f"wl{c + 1}", f"w{c}", f"w{c + 1}", "m1", COL)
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
                s += _wire(f"{net}{c}_{i}", a, b, "m2", ROW * (rows + 2) / pieces)
                s += f"noff{net}{c}_{i} {b} 0 {'vdd' if far else 0} 0 0 nmos_sram l=20n nfin={count * fins[1]}\n"
            s += f"c{net}{c}_end {net}{c}_0 0 {WIRES['m2'][1] * ROW_END}f\n"
            s += _wire(f"{net}{c}_out", f"{net}{c}_{pieces}", f"{net}{c}", "m2", ROW_END + TO_READ_MUX)
        s += f"xpre{c} bl{c} blb{c} pchb vdd vss precharge\n"
        in_bit = c >= cols - MUX
        rdl, wdl = ("rdlm rdlbm", "wdlm wdlbm") if in_bit else ("vdd vdd", "vdd vdd")
        s += f"xrm{c} bl{c} blb{c} {'yb' if selected else 'vdd'} {rdl} vdd vss read_mux\n"
        s += f"xwm{c} bl{c} blb{c} {'wy' if selected else 'vss'} {wdl} vdd vss write_mux\n"
        s += f".ic v(bl{c})={vdd} v(blb{c})={vdd}\n"
    for net, layer, um in (("rdl", "m2", TO_SENSE_AMP), ("rdlb", "m2", TO_SENSE_AMP),
                           ("wdl", "m4", TO_WRITE_DRIVER), ("wdlb", "m4", TO_WRITE_DRIVER)):
        s += _wire(f"{net}m", f"{net}m", f"{net}n", "m3", BIT) + _wire(net, f"{net}n", net, layer, um)
    s += "xsense rdl rdlb sae spcb vdd vss sense_amp\nxwrite d wdl wdlb vdd vss write_driver\n"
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


def _simulate(rows, cols, corner, fins, stored, vdd, offset, bit, controls, stop) -> _Waves:
    nodes = [f"w{cols}", f"bl{cols - 1}", f"blb{cols - 1}", "rdl", "rdlb"]
    nodes += [f"{q}{c}" for c in range(cols) for q in ("q", "qb")]
    circuit = _circuit(rows, cols, fins, stored, vdd, offset, bit)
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


def read(rows: int, cols: int, corner: str = "TT", bit: int = 0, sae_delay: float = 60.0,
         vdd: float = 0.7, fins=(1, 1, 1), offset: float = OFFSET, wl_width: float | None = None) -> Read:
    """Read a cell that stores `bit`. SAE rises and the read mux closes `sae_delay` after the address. The
    sense amplifier's offset is always against the right answer."""
    wl_width = max(200.0, sae_delay + 100) if wl_width is None else wl_width
    stop = wl_width + SETTLE
    w = _simulate(rows, cols, corner, fins, bit, vdd, offset, bit, _read_controls(sae_delay, wl_width, True), stop)
    sign, last = (1 if bit else -1), cols - 1
    return Read(
        wl_delay=w.wl_delay(f"w{cols}"),
        bitline_split=sign * w.split(f"bl{last}", f"blb{last}", sae_delay),
        sense_split=sign * w.split("rdl", "rdlb", sae_delay),
        latched=sign * w.split("rdl", "rdlb", wl_width) > 900 * vdd,
        cell_kept=w.holds(last, bit, stop), neighbours_kept=_neighbours_kept(w, cols, stop))


def sense_delay(rows: int, cols: int, corner: str = "TT", split: float = 100.0, bit: int = 0,
                vdd: float = 0.7, fins=(1, 1, 1), window: float = 300.0) -> float | None:
    """ps until the sense lines are `split` mV apart, or None if that takes longer than `window`."""
    w = _simulate(rows, cols, corner, fins, bit, vdd, 0.0, bit, _read_controls(0.0, window, False), window)
    sign = 1 if bit else -1
    return w.first(lambda i: sign * 1000 * (w.v["rdl"][i] - w.v["rdlb"][i]) >= split)


def write(rows: int, cols: int, corner: str = "TT", bit: int = 0, vdd: float = 0.7, fins=(1, 1, 1),
          wl_width: float = 200.0, select: bool = True) -> Write:
    """Write `bit` into a cell that stores the opposite. With select=False the write mux stays off."""
    stop = wl_width + SETTLE
    controls = {"xa": (0, (0, wl_width)), "pchb": (0, (0, wl_width + 30)), "spcb": (0, ()), "yb": (1, ()),
                "sae": (0, ()), "wy": (0, (0, wl_width) if select else ()), "d": (bit, ())}
    w = _simulate(rows, cols, corner, fins, 1 - bit, vdd, 0.0, bit, controls, stop)
    last = cols - 1
    return Write(
        wl_delay=w.wl_delay(f"w{cols}"),
        flip_time=w.first(lambda i: (w.v[f"q{last}"][i] > w.v[f"qb{last}"][i]) == bool(bit)),
        written=w.holds(last, bit, stop), neighbours_kept=_neighbours_kept(w, cols, stop))


def needed_split(corner: str = "TT", offset: float = OFFSET, vdd: float = 0.7, within: float = 100.0) -> int:
    """Smallest split in whole mV from which the sense amplifier alone reaches full swing the right way
    within `within` ps, with the read mux off and the higher sense line at vdd."""
    tries = range(0, 151)
    s = "\n".join([READ_MUX.spice(), _sense_amp(offset, 0)]) + f"\nvdd vdd 0 {vdd}\nvss vss 0 0\n"
    s += _source("sae", vdd, 0, 20)
    um = WIRES["m3"][1] * BIT + WIRES["m2"][1] * TO_SENSE_AMP
    for mv in tries:
        s += f"xs{mv} a{mv} b{mv} sae vdd vdd vss sense_amp\nca{mv} a{mv} 0 {um}f\ncb{mv} b{mv} 0 {um}f\n"
        s += "".join(f"xm{mv}_{i} vdd vdd vdd a{mv} b{mv} vdd vss read_mux\n" for i in range(MUX))
        s += f".ic v(a{mv})={vdd - mv / 1000} v(b{mv})={vdd}\n"
    nodes = [f"v({n}{mv})" for mv in tries for n in "ab"]
    last = ngspice.run(s, {"tran": (f"tran 0.5p {20 + within}p", nodes)}, corner, timeout=300)["tran"][-1]
    good = [last[2 + 2 * i] - last[1 + 2 * i] > 0.9 * vdd for i in tries]
    first = next((i for i in tries if all(good[i:])), None)
    if first is None:
        raise RuntimeError(f"even {tries[-1]} mV is not enough")
    return first
