"""Timing and power of a finished macro at one corner, from simulations of its extracted layout. Nothing is added to
what they give; see characterized/ for the margins and for the file that keeps the results.

Corners are those of the ASAP7 standard cell libraries that OpenROAD-flow-scripts uses: SS at 0.63 V and 100 C, TT
at 0.7 V and 25 C, FF at 0.77 V and 0 C. The axes of the tables are theirs too: slews from 5 to 320 ps, and the loads
of an INVx3, which drives the outputs. As in those libraries, wires have their nominal values at all three corners.

Clock to output. Every slew of clk is simulated with one load, and every load with one slew. Only the first gate sees
the slew and only the last one the load, so the rest of the table is the sum of both changes. The corner of the table
with the slowest slew and the largest load is simulated as well, to be compared. Each value is the worst over all
bits and over the reads in `_sequence`.

Setup and hold are searched for at every pair of CONSTRAINT_SLEWS, see constraints.py. Here the two slews do not
simply add up: a sum is wrong by up to 12 ps.

The shortest cycle is searched for with the whole macro: a run has to read and write everything right, with the delay
and the split on the sense lines that long cycles give, see `_as_good`. How long clk is high moves the end of an access
a little, so every cycle has to work with clk high for a short time only and with clk low for a short time only. That
time is PULSE of the access time, and the limit for both. Shorter ones are not tried; 50 ps are too short at SS.

Energy is what the supply delivers in a cycle, without leakage, and without the energy that charges the load on the
outputs, which power analysis counts for the net. Each change of an input is measured on its own, in cycles without an
access, and taken out of the energy of reads and writes. Those are averages over random data and addresses, so half
of the outputs switch. Leakage is the current between two cycles, with the cells added that the simulation leaves out.
"""
import random
from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import dataclass, replace

from ..circuits import MUX
from . import constraints, cycles, extracted, ngspice
from .cycles import Op, Result
from .extracted import Model


@dataclass(frozen=True)
class Corner:
    process: str
    voltage: float  # V
    temperature: float  # C


CORNERS = (Corner("SS", 0.63, 100.0), Corner("TT", 0.7, 25.0), Corner("FF", 0.77, 0.0))
SLEWS = (5.0, 10.0, 20.0, 40.0, 80.0, 160.0, 320.0)  # ps, 10 to 90 %
LOADS = (1.44, 2.88, 5.76, 11.52, 23.04, 46.08, 92.16)  # fF
CONSTRAINT_SLEWS = (5.0, 80.0, 320.0)  # ps. At 20 ps, interpolation is within 1.6 ps or on the safe side
SLEW, LOAD = 20.0, 5.76  # where only the other one varies, and for everything that is not a table
SPARE = 10.0  # ps more than the setup time that was found, while the hold time is searched. The views promise more
PULSE = 0.25  # part of the time from clock to output that clk is high or low at least
LONG = 1000.0  # ps, a cycle that is long enough at any corner
_KINDS = ("read", "write", "read", "read", "write", "write", "read", "write", "write", "read", "read", "read", "write",
          "write")  # of cycles for the energy; every order of two is there three times or more


def measure(m: Model, high: Model, c: Corner, job: Callable[..., Future]) -> dict:
    """Everything about one corner, in ps, fF, fJ and uW. `high` is the same macro with the slowest wires of
    pex.process. `job(name, function, *arguments)` starts one simulation, or a search of several, and `urgent=True`
    puts it first."""
    usual = (LOAD,) * m.bits
    delay = _worst(job("first access", _delay, m, c, SLEW, usual, LONG, urgent=True).result())
    cycle, tight, pulse = 2 * delay, 1.6 * delay, PULSE * delay
    by_slew = {s: job(f"clk slew {s}", _delay, m, c, s, usual, cycle) for s in SLEWS}
    by_load = [job(f"loads {loads}", _delay, m, c, SLEW, loads, cycle) for loads in _loads(m.bits)]
    last = job("slowest slew and largest load", _delay, m, c, SLEWS[-1], (LOADS[-1],) * m.bits, cycle)
    slow = job("slow wires", _delay, high, c, SLEW, usual, cycle)
    energy = job("energy", _energy, m, c, 3 * delay)
    searched, at = {}, (CONSTRAINT_SLEWS[1],) * 2

    def search(kind: str, which: str, wires: Model, long: float, *pairs: tuple[float, float]) -> None:
        for names in constraints.GROUPS:
            for a, b in pairs:
                setup = None
                if kind == "hold":
                    setup = {n: x + SPARE for n, x in searched[which, "setup", names, a, b].result().items()}
                searched[which, kind, names, a, b] = job(
                    f"{kind} of {', '.join(names)} at {a} and {b} ps, {which} wires", constraints.search, wires, names,
                    setup, c.process, c.voltage, c.temperature, a, b, long + (3 if setup else 1.6) * max(a, b))

    pairs = [(a, b) for a in CONSTRAINT_SLEWS for b in CONSTRAINT_SLEWS]
    search("setup", "nominal", m, tight, *pairs)
    period = _period(m, c, cycle, delay, pulse, job)
    longer = tight * _worst(slow.result()) / delay  # accesses take longer with slow wires
    search("setup", "high", high, longer, at)
    search("hold", "nominal", m, tight, *pairs)
    search("hold", "high", high, longer, at)
    slews = {s: f.result() for s, f in by_slew.items()}
    table, out_slew = _tables(slews, list(zip(_loads(m.bits), (f.result() for f in by_load))))

    def constraint(kind: str) -> dict[str, list[list[float]]]:
        return {n: [[searched["nominal", kind, names, a, b].result()[n] for b in CONSTRAINT_SLEWS]
                    for a in CONSTRAINT_SLEWS] for names in constraints.GROUPS for n in names}

    out = {"clk_to_out": table, "out_slew": out_slew, "setup": constraint("setup"), "hold": constraint("hold"),
           "min_period": period, "min_high": pulse, "min_low": pulse, **energy.result(),
           "checks": {  # what the tables say, and a direct simulation or one with slow wires
               "slowest slew and largest load": [table[-1][-1], _worst(last.result())],
               "slow wires": [_worst(slews[SLEW]), _worst(slow.result())],
               **{f"{kind} of {n}, slow wires": [searched["nominal", kind, names, *at].result()[n],
                                                 searched["high", kind, names, *at].result()[n]]
                  for kind in ("setup", "hold") for names in constraints.GROUPS for n in names}}}
    return out


# --- one simulation each ---------------------------------------------------------------------------------

def _sequence(m: Model) -> tuple[list[Op], dict[int, int]]:
    """Reads at both ends of the bitlines, also right after a write of the opposite in the same columns. The last row
    has the data that the offset of every amplifier works against. Every bit rises and falls."""
    far, near, full = 0, m.words - 1, (1 << m.bits) - 1
    odd = sum(1 << b for b in range(1, m.bits, 2))
    return ([Op(far), Op(near), Op(far, full, we=True), Op(near), Op(far), Op(far, 0, we=True), Op(near), Op(far)],
            {far: odd, near: full ^ odd})


def _right(r: Result) -> bool:
    return r.kept and r.glitch < cycles.THRESHOLD and all(c.ok for c in r.cycles)


def _settings(c: Corner) -> dict:
    return {"corner": c.process, "vdd": c.voltage, "temperature": c.temperature}


def _delay(m: Model, c: Corner, clk_slew: float, loads: tuple[float, ...], cycle: float) -> dict[str, dict[str, list]]:
    """{edge: {"delay": [...], "slew": [...]}} in ps, the largest per bit. The first cycle does not count, because
    the outputs start in an unknown state."""
    ops, memory = _sequence(m)
    cycle += 2 * clk_slew
    result, w = extracted.measure(m, ops, cycle=cycle, memory=memory, clk_slew=clk_slew, loads=loads,
                                  setup=100 + 0.5 * clk_slew, hold=100 + 0.5 * clk_slew, **_settings(c))
    if not _right(result):
        raise RuntimeError(f"wrong data at {c}, slew {clk_slew} ps, loads {loads} fF: {result}")
    out = {edge: {"delay": [0.0] * m.bits, "slew": [0.0] * m.bits} for edge in ("rise", "fall")}
    for i in range(1, len(ops)):
        edge_time = extracted.first_edge(clk_slew) + i * cycle
        span = edge_time + cycles.KEPT, edge_time + cycle + cycles.KEPT
        for b in range(m.bits):
            for edge, rising in (("rise", True), ("fall", False)):
                at = [w.crossings(f"rd{b}", part * c.voltage, rising, *span) for part in (0.5, 0.1, 0.9)]
                if at[0]:
                    best = out[edge]
                    best["delay"][b] = max(best["delay"][b], at[0][-1] - edge_time)
                    best["slew"][b] = max(best["slew"][b], abs(at[2][-1] - at[1][-1]))
    return out


def _loads(bits: int) -> list[tuple[float, ...]]:
    """Loads for each run, one per bit, so that every one of LOADS is used."""
    runs = -(-len(LOADS) // bits)
    return [tuple(LOADS[(b + k * bits) % len(LOADS)] for b in range(bits)) for k in range(runs)]


def _worst(run: dict[str, dict[str, list]]) -> float:
    return max(max(values["delay"]) for values in run.values())


def _tables(by_slew: dict[float, dict], by_load: list[tuple]) -> tuple[list[list[float]], list[float]]:
    """(clock to output [slew of clk][load], output slew [load]) in ps."""
    more = {edge: {} for edge in ("rise", "fall")}  # delay of a load, compared with LOAD on the same bit
    slews: dict[float, float] = {}
    for loads, run in by_load:
        for b, fF in enumerate(loads):
            for edge in more:
                change = run[edge]["delay"][b] - by_slew[SLEW][edge]["delay"][b]
                more[edge][fF] = max(more[edge].get(fF, float("-inf")), change)
                slews[fF] = max(slews.get(fF, 0.0), run[edge]["slew"][b])
    return ([[max(max(by_slew[s][edge]["delay"]) + more[edge][fF] for edge in more) for fF in LOADS] for s in SLEWS],
            [slews[fF] for fF in LOADS])


def _access(m: Model, c: Corner, cycle: float, high: float) -> dict:
    """What `_as_good` compares, for a run with clk high for the part `high` of each cycle."""
    ops, memory = _sequence(m)
    r = extracted.simulate(m, ops, cycle=cycle, memory=memory, high=high, setup=100, hold=100, **_settings(c))
    return {"right": _right(r), "delay": [x.delay for x in r.cycles], "split": [x.split for x in r.cycles],
            "margins": [r.margins["precharge off before wordline on"],
                        r.margins["read mux off before sense amplifier on"]]}


def _as_good(r: dict, relaxed: dict) -> bool:
    """Everything right, no output more than 3 ps later than with a long cycle, no split on the sense lines more than
    10 mV smaller, and the order of the control lines within 3 ps of what it was."""
    return (r["right"]
            and all(a <= b + 3 for a, b in zip(r["delay"][1:], relaxed["delay"][1:]) if a and b)
            and all(a >= b - 10 for a, b in zip(r["split"][1:], relaxed["split"][1:]) if a is not None)
            and all(a >= b - 3 for a, b in zip(r["margins"], relaxed["margins"])))


def _period(m: Model, c: Corner, relaxed: float, delay: float, pulse: float, job: Callable[..., Future]) -> float:
    """The shortest cycle in ps, up to 4 ps too long, if clk is high or low for `pulse` ps or more."""
    def run(cycle: float) -> list[Future]:
        return [job(f"cycle {cycle:.1f} ps, clk {level} for {pulse:.1f} ps", _access, m, c, cycle, high, urgent=True)
                for level, high in (("high", pulse / cycle), ("low", 1 - pulse / cycle))]

    good, bad, reference = relaxed, delay, [f.result() for f in run(relaxed)]
    if not all(r["right"] for r in reference):
        raise RuntimeError(f"wrong data at {c} if clk is high or low for {pulse:.0f} ps")
    while good - bad > 4:
        tried = [good - (good - bad) * k / 3 for k in (1, 2)]
        runs = [run(x) for x in tried]
        works = [*(all(_as_good(f.result(), r) for f, r in zip(pair, reference)) for pair in runs), False]
        fails = works.index(False)
        xs = [good, *tried, bad]
        good, bad = xs[fails], xs[fails + 1]
    return good


# --- energy, capacitance, leakage ------------------------------------------------------------------------

def _energy(m: Model, c: Corner, cycle: float) -> dict:
    """{"cycle_energy": fJ per kind of cycle, "input_energy": fJ per change, "caps": fF, "leakage": uW}"""
    far, near, full = 0, m.words - 1, (1 << m.bits) - 1
    data, address = full // 3, (m.words - 1).bit_length()  # every other bit is 1
    setup, ramp = 100.0, extracted.SLEW / extracted.FULL
    # cycles start before the inputs change
    starts = [extracted.first_edge() + i * cycle - setup - ramp for i in range(len(_KINDS) + 1)]

    def run(ops: list[Op], memory: dict[int, int]):
        result, w = extracted.measure(m, ops, cycle=cycle, memory=dict(memory), setup=setup, hold=None,
                                      loads=(LOAD,) * m.bits, **_settings(c))
        if not _right(result):
            raise RuntimeError(f"wrong data at {c}: {result}")
        return w, [c.voltage * _integral(w, "i(vdd)", t, t + cycle) for t in starts[:len(ops)]]

    # One input at a time, without an access
    still = Op(far, data, ce=False)
    ops = [Op(far, data), Op(far, data), still, still, replace(still, addr=near), still,
           replace(still, data=full ^ data), still, replace(still, we=True), still, still, Op(far, data), Op(far, data)]
    w, e = run(ops, {far: data, near: data})
    calm = 0.15 * cycle  # before the inputs change, long after clk has fallen
    leak = _integral(w, "i(vdd)", starts[11] - calm, starts[11]) / calm  # fC per ps
    idle = e[10]
    toggles = {"addr_in": (4, 5, address), "wd_in": (6, 7, m.bits), "we_in": (8, 9, 1)}
    inputs = {n: (e[i] + e[j] - 2 * idle) / 2 / pins for n, (i, j, pins) in toggles.items()}
    inputs["ce_in"] = (e[2] - idle + e[11] - e[12]) / 2

    def cap(pin: str, *times: float) -> float:
        return sum(abs(_integral(w, f"i({pin})", t, t + setup)) for t in times) / len(times) / c.voltage

    caps = {n: max(cap(f"{n}[{k}]" if pins > 1 else n, starts[i], starts[j]) for k in range(pins))
            for n, (i, j, pins) in toggles.items()}
    caps |= {"ce_in": cap("ce_in", starts[2], starts[11]),
             "clk": cap("clk", starts[10] + setup, starts[10] + setup + cycle / 2)}

    # Reads and writes, with random data and addresses
    rng = random.Random(1)
    memory = {MUX * r + k: rng.randrange(full + 1) for r in (0, m.rows - 1) for k in range(MUX)}
    ops = [Op(rng.choice(list(memory)), rng.randrange(full + 1), kind == "write") for kind in _KINDS]
    content, shown = dict(memory), []
    for op in ops:
        shown.append(content[op.addr])
        if op.we:
            content[op.addr] = op.data
    _, e = run(ops, memory)
    found: dict[str, list[float]] = {"read": [], "write": []}
    for i in range(1, len(ops)):
        a, b = ops[i - 1], ops[i]
        rising = (shown[i] & ~shown[i - 1]).bit_count()
        found[_KINDS[i]].append(e[i] - rising * LOAD * c.voltage ** 2 - (a.we != b.we) * inputs["we_in"]
                                - (a.addr ^ b.addr).bit_count() * inputs["addr_in"]
                                - (a.data ^ b.data).bit_count() * inputs["wd_in"])
    energy = {kind: sum(v) / len(v) for kind, v in found.items()} | {"idle": idle}
    return {"cycle_energy": {kind: fJ - c.voltage * leak * cycle for kind, fJ in energy.items()},
            "input_energy": inputs, "caps": caps, "leakage": _leakage(m, c, leak / 1000)}


def _integral(w, name: str, start: float, stop: float) -> float:
    """Of a current in A over a time in ps, in fC."""
    i, j, v = w.index(start), w.index(stop), w.v[name]
    return 1000 * sum((v[k] + v[k + 1]) / 2 * (w.t[k + 1] - w.t[k]) for k in range(i, j))


def _leakage(m: Model, c: Corner, quiet: float) -> float:
    """uW, from the current in A that the simulated part of the macro draws while nothing happens. The cells that
    `m` leaves out are added, and the turned-off pass-gates on the bitlines in their place are taken away."""
    supply = [f"vdd vdd 0 {c.voltage}", f"vone one 0 {c.voltage}", *(f".nodeset v({n})={v}" for n, v in (
        ("q", c.voltage), ("qb", 0)))]
    pu, pg, pd = m.fins
    cell = [f"Np0 q qb vdd vdd 0 pmos_sram l=20n nfin={pu}", f"Np1 qb q vdd vdd 0 pmos_sram l=20n nfin={pu}",
            f"Nd0 q qb 0 0 0 nmos_sram l=20n nfin={pd}", f"Nd1 qb q 0 0 0 nmos_sram l=20n nfin={pd}",
            f"Na0 one 0 q 0 0 nmos_sram l=20n nfin={pg}", f"Na1 one 0 qb 0 0 nmos_sram l=20n nfin={pg}"]
    load = ["Noff one 0 0 0 0 nmos_sram l=20n nfin=1"]

    def current(devices: list[str]) -> float:
        row, = ngspice.run("\n".join([*supply, *devices]), {"op": ("op", ["i(vdd)", "i(vone)"])}, c.process,
                           temperature=c.temperature)["op"]
        return -row[1] - row[2]

    fins = sum(d.nfin for d in m.network.devices if d.name.startswith("offBL"))
    return (quiet + (m.cells - 2 * m.bits * MUX) * current(cell) - fins * current(load)) * c.voltage * 1e6
