"""Views of a finished macro for OpenROAD-flow-scripts (ORFS), as a drop-in for its FakeRAM macros.

A `Macro` describes what the layout does not say: size, pins, timing and power. lef.py, liberty.py and
verilog.py turn it into files; `write` makes all of them. Pin names and cycle behaviour are FakeRAM's:
rd_out, wd_in, addr_in, we_in, ce_in and clk, everything on the rising edge of clk. A write mask is
w_mask_in, where 1 means that a bit is written. FakeRAM has a mask bit for every bit; here several can share one.
A macro of several independent copies has all of these pins for each, as c0_rd_out, c1_rd_out and so on.

Lengths are nm, with the lower left corner of the outline at (0, 0). Everything else has the units of
the FakeRAM Liberty files: ns, pF, V, uW and pJ.
"""
import math
import re
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import klayout.db as kdb

M4_TRACK = 48  # pitch; minimum-width wires are centred on 12 + 48 k (M4.AUX.2 and make_tracks.tcl)
M4_OFFSET = 12
M4_WIDTH = 24
M4_WIDE = (120, 216, 312, 408)  # the other widths that M4.W.3 and M4.W.4 leave
M4_SPACE = 24
M4_WIDE_SPACE = 72  # next to a wide wire, from the technology LEF
M4_LENGTH = 84  # 0.002 um2 at minimum width, the area rule of the technology LEF
# The platform's power grid drops M5 stripes over a macro and connects them where they cross its M4 straps
# (openRoad/pdn/grid_strategy-M1-M2-M5-M6.tcl).
PDN_PITCH, PDN_STRIPE = 5400, 120

INPUTS = ("we_in", "ce_in", "addr_in", "wd_in")
CYCLES = {"read": "(ce_in & !we_in)", "write": "(ce_in & we_in)", "idle": "(!ce_in)"}  # kinds, as Liberty conditions
SUPPLIES = {"VDD": "POWER", "VSS": "GROUND"}
Table = tuple[tuple[float, ...], ...]


@dataclass(frozen=True)
class Pin:
    name: str  # with the bus index, as in rd_out[3]
    shapes: tuple[tuple[float, float, float, float], ...]  # M4 rectangles (x0, y0, x1, y1)


@dataclass(frozen=True)
class Timing:
    """Transitions are 10 to 90 % of the supply, as in the ASAP7 standard cell libraries, where FakeRAM has 20 to
    80 %. Delays and constraints count at 50 %. Give the worse of rise and fall."""
    slews: tuple[float, ...]  # ns, input transitions of the tables
    loads: tuple[float, ...]  # pF, output loads of the tables
    clk_to_out: Table  # ns, [slew of clk][load]
    out_slew: tuple[float, ...]  # ns, [load]
    # ns for each of Macro.data_inputs; a table is [slew of clk][slew of the pin]. The lowest bits of a bus can have
    # their own as "addr_in[1:0]", then also in `hold` and Power.input_energy, and the name alone means the other bits
    setup: dict[str, float | Table]
    hold: dict[str, float | Table]
    min_period: float  # ns
    constraint_slews: tuple[float, ...] = ()  # ns, transitions of the tables in setup and hold if not `slews`
    min_high: float | None = None  # ns that clk has to stay high, and low
    min_low: float | None = None

    @property
    def constraint_index(self) -> tuple[float, ...]:
        return self.constraint_slews or self.slews

    def constraint(self, kind: str, pin: str) -> Table:
        value = getattr(self, kind)[pin]
        n = len(self.constraint_index)
        return value if isinstance(value, tuple) else ((value,) * n,) * n


@dataclass(frozen=True)
class Power:
    """Energy is what the supply delivers, without what charges the load on the outputs and without leakage."""
    leakage: float  # uW
    cycle_energy: float | dict[str, float]  # pJ in every clock cycle, all of it at the rising edge; or one per CYCLES
    input_energy: float | dict[str, float]  # pJ for each change of another input; or one for each of data_inputs
    clk_cap: float  # pF
    input_cap: float | dict[str, float]  # pF, the same way

    def of(self, kind: str, pin: str) -> float:
        value = getattr(self, kind)
        return value[pin] if isinstance(value, dict) else value


@dataclass(frozen=True)
class Macro:
    name: str  # also the name of the top cell in the GDS
    words: int
    bits: int
    width: float
    height: float
    pins: tuple[Pin, ...]
    timing: Timing
    power: Power
    process: str = "TT"
    voltage: float = 0.7
    temperature: float = 25.0
    # What rd_out shows after a cycle that writes: the word before the write, as in FakeRAM, or nothing useful
    old_data_on_write: bool = True
    made_up: str | None = None  # what in here is invented; goes into every file and file name
    note: str = ""  # where the numbers come from
    mask: int | None = None  # how many bits share a bit of w_mask_in, or None without one
    copies: int = 1  # independent memories. Words, bits, timing and power are those of each
    inner: tuple[float, ...] = ()  # x of the edges between them, where pins can be too

    @property
    def corner(self) -> str:
        """As the standard cell libraries write it: TT_0P7V_25C."""
        return f"{self.process}_{self.voltage:g}V_{self.temperature:g}C".replace(".", "P")

    @property
    def address_bits(self) -> int:
        return max(1, math.ceil(math.log2(self.words)))

    @property
    def signals(self) -> dict[str, tuple[int | None, str]]:
        """Signal of one copy -> (bits, or None for a single wire; direction), in FakeRAM's order."""
        mask = {"w_mask_in": (self.bits // self.mask, "input")} if self.mask else {}
        return {"rd_out": (self.bits, "output"), "wd_in": (self.bits, "input"), **mask,
                "addr_in": (self.address_bits, "input"), "we_in": (None, "input"),
                "ce_in": (None, "input"), "clk": (None, "input")}

    @property
    def data_inputs(self) -> list[str]:
        """All inputs but clk."""
        return [n for n in self.signals if n in (*INPUTS, "w_mask_in")]

    @property
    def prefixes(self) -> list[str]:
        """Of the pins of every copy."""
        return [f"c{i}_" for i in range(self.copies)] if self.copies > 1 else [""]

    def own_bits(self, name: str) -> int:
        """How many of the lowest bits of an input have their own times and energy, see Timing.setup."""
        found = [re.fullmatch(rf"{name}\[(\d+):0\]", key) for key in self.timing.setup]
        return next((int(match[1]) + 1 for match in found if match), 0)

    @property
    def timed(self) -> list[str]:
        """What `setup`, `hold` and `input_energy` are given for."""
        own = {n: self.own_bits(n) for n in self.data_inputs}
        return [key for n, count in own.items() for key in ([f"{n}[{count - 1}:0]"] if count else []) + [n]]

    def pin_names(self) -> list[str]:
        names = []
        for prefix in self.prefixes:
            for signal, (bits, _) in self.signals.items():
                names += [prefix + signal] if bits is None else [f"{prefix}{signal}[{i}]" for i in range(bits)]
        return [*names, *SUPPLIES]

    def header(self) -> list[str]:
        """Lines for a comment at the top of every view."""
        size = f"{self.words} words of {self.bits} bits"
        if self.copies > 1:
            size = f"{self.copies} independent memories with {size} each"
        lines = [f"{self.name}: {size}, generated by asap7-sram"]
        if self.made_up:
            lines += ["*** NOT A REAL MACRO. ONLY FOR TESTING THE GENERATOR. ***",
                      f"*** Made up: {self.made_up} ***"]
        return lines + ([self.note] if self.note else [])


def name(words: int, bits: int, mask: int | None = None, lvt: bool = True) -> str:
    """How a macro is called. Those with other circuits have other names, so that a design can have both and each keeps
    its own timing in characterized/."""
    return f"asram_{words}x{bits}{f'_m{mask}' if mask else ''}{'' if lvt else '_rvt'}"


def check(macro: Macro) -> None:
    """Raise ValueError with everything that is wrong with the description on its own."""
    bad = _size_errors(macro) + _pin_errors(macro) + _number_errors(macro)
    if bad:
        raise ValueError(f"{macro.name}: " + "; ".join(bad))
    for net in SUPPLIES:
        longest = max(x1 - x0 for p in macro.pins if p.name == net for x0, _, x1, _ in p.shapes)
        if longest < PDN_PITCH + PDN_STRIPE:
            warnings.warn(f"{macro.name}: the longest {net} strap is {longest:g} nm. The M5 stripes of the ORFS "
                          f"power grid are {PDN_PITCH} nm apart, so they can miss the macro and leave it "
                          f"without {net}. pdngen only complains if it misses both supplies")


def _size_errors(m: Macro) -> list[str]:
    bad = []
    if not m.name.isidentifier():
        bad.append("the name must work as a Verilog identifier")
    if m.words < 2 or m.words & (m.words - 1):
        bad.append(f"{m.words} words is not a power of two, so some addresses would lead nowhere")
    if m.bits < 1:
        bad.append(f"{m.bits} bits")
    if m.mask and (m.mask < 1 or m.bits % m.mask):
        bad.append(f"{m.bits} bits cannot share mask bits by {m.mask}")
    if m.width <= 0 or m.height <= 0 or m.width % 1 or m.height % 1:
        bad.append(f"the outline of {m.width} x {m.height} nm is not on the 1 nm grid of the LEF")
    return bad


def _pin_errors(m: Macro) -> list[str]:
    bad = []
    names = [p.name for p in m.pins]
    expected = set(m.pin_names())
    bad += [f"no pin {n}" for n in m.pin_names() if n not in names]
    bad += [f"unknown pin {n}" for n in names if n not in expected]
    bad += [f"pin {n} is given twice" for n in sorted({n for n in names if names.count(n) > 1})]
    shapes = []
    for p in m.pins:
        if not p.shapes:
            bad.append(f"{p.name} has no shape")
        for x0, y0, x1, y1 in p.shapes:
            where = f"{p.name} at ({x0:g}, {y0:g})"
            w, h = x1 - x0, y1 - y0
            if any(v % 1 for v in (x0, y0, x1, y1)):
                bad.append(f"{where} is not on the 1 nm grid of the LEF")
            if w < M4_LENGTH:
                bad.append(f"{where} is shorter than {M4_LENGTH} nm")
            if x0 < 0 or y0 < 0 or x1 > m.width or y1 > m.height:
                bad.append(f"{where} leaves the outline")
            if h == M4_WIDTH:
                if (y0 + h / 2) % M4_TRACK != M4_OFFSET:
                    bad.append(f"{where} is off the M4 tracks, which are at {M4_OFFSET} + {M4_TRACK} k")
            elif h not in M4_WIDE or p.name not in SUPPLIES:
                bad.append(f"{where} is {h:g} nm wide")
            elif y0 % M4_TRACK:
                bad.append(f"{where} must have its lower edge on {M4_TRACK} k, to end between two tracks")
            if p.name not in SUPPLIES and x0 not in (0, *m.inner) and x1 not in (m.width, *m.inner):
                bad.append(f"{where} does not reach the left or right edge")
            shapes.append((p.name, x0, y0, x1, y1))
    for i, (a, ax0, ay0, ax1, ay1) in enumerate(shapes):
        for b, bx0, by0, bx1, by1 in shapes[i + 1:]:
            dx, dy = max(ax0, bx0) - min(ax1, bx1), max(ay0, by0) - min(ay1, by1)
            wide = max(ay1 - ay0, by1 - by0) > M4_WIDTH
            if a != b and max(dx, dy) < (M4_WIDE_SPACE if wide else M4_SPACE):
                bad.append(f"{a} and {b} {'overlap' if max(dx, dy) < 0 else 'are too close'}")
    return bad


def _number_errors(m: Macro) -> list[str]:
    bad = []
    t, p = m.timing, m.power
    for name, index in (("slews", t.slews), ("loads", t.loads), ("constraint_slews", t.constraint_index)):
        if len(index) < 2 or index[0] <= 0 or any(b <= a for a, b in zip(index, index[1:])):
            bad.append(f"{name} must be at least two rising positive numbers")

    def table(name, rows, height, width, negative=False):
        if len(rows) != height or any(len(r) != width for r in rows):
            bad.append(f"{name} must be a table of {height} x {width}")
        elif not all(math.isfinite(v) and (negative or v > 0) for r in rows for v in r):
            bad.append(f"{name} has values that make no sense")
        else:
            return True

    if table("clk_to_out", t.clk_to_out, len(t.slews), len(t.loads)) and any(
            b < a for r in t.clk_to_out for a, b in zip(r, r[1:])):
        bad.append("clk_to_out falls with a rising load")
    table("out_slew", (t.out_slew,), 1, len(t.loads))
    for kind in ("setup", "hold"):
        if set(getattr(t, kind)) != set(m.timed):
            bad.append(f"{kind} must be given for {', '.join(m.timed)}")
        else:
            for pin in m.timed:
                n = len(t.constraint_index)
                table(f"{kind} of {pin}", t.constraint(kind, pin), n, n, negative=True)
    values = {"min_period": t.min_period, "leakage": p.leakage, "clk_cap": p.clk_cap, "voltage": m.voltage}
    values |= {k: v for k, v in (("min_high", t.min_high), ("min_low", t.min_low)) if v is not None}
    bad += [f"{name} has no bits besides the lowest {m.own_bits(name)}" for name in m.data_inputs
            if m.own_bits(name) >= (m.signals[name][0] or 1)]
    for name, keys in (("cycle_energy", CYCLES), ("input_energy", m.timed), ("input_cap", m.data_inputs)):
        value = getattr(p, name)
        if not isinstance(value, dict):
            values[name] = value
        elif set(value) != set(keys):
            bad.append(f"{name} must be given for {', '.join(keys)}")
        else:
            values |= {f"{name} of {k}": v for k, v in value.items()}
    bad += [f"{k} is {v}" for k, v in values.items() if not (math.isfinite(v) and v > 0)]
    return bad


def write(macro: Macro | Sequence[Macro], layout: kdb.Layout, cell: kdb.Cell, directory: Path) -> list[Path]:
    """All views in one directory. A sequence has the same macro at several corners, and gives one Liberty file
    for each, named *_<corner>_sim.lib. If numbers are made up, the names of all files start with MADE_UP_."""
    from . import lef, liberty, verilog

    corners = [macro] if isinstance(macro, Macro) else list(macro)
    first = corners[0]
    texts = {".lef": lef.text(first, layout, cell)}
    texts |= {".lib" if m.made_up else f"_{m.corner}_sim.lib": liberty.text(m) for m in corners}
    texts |= {".v": verilog.model(first), "_blackbox.sv": verilog.blackbox(first)}
    directory.mkdir(parents=True, exist_ok=True)
    prefix = "MADE_UP_" if first.made_up else ""
    out = []
    for suffix, text in texts.items():
        out.append(directory / f"{prefix}{first.name}{suffix}")
        out[-1].write_text(text)
    return out
