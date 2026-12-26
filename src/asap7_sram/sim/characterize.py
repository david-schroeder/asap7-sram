"""Timing and power of a finished macro at one corner, from simulations of its extracted layout. Nothing is added to
what they give; see characterized/ for the margins and for the file that keeps the results.

Corners are those of the ASAP7 standard cell libraries that OpenROAD-flow-scripts uses: SS at 0.63 V and 100 C, TT
at 0.7 V and 25 C, FF at 0.77 V and 0 C. The axes of the tables are theirs too: slews from 5 to 320 ps, and the loads
of an INVx3, which drives the outputs. As in those libraries, wires have their nominal values at all corners.

A simulation of all bits of a large array takes hours, and most of what it does is the same for every bit and in
every array. So only what differs is simulated:
  * The control logic, the first and the last row and the columns of one to four bits. All else stays as a load, see
    extracted.few. In a macro of several arrays this is one of them, with the others as loads, see assembled.py.
  * `survey` finds the bits that are the slowest, that leave the least split on the sense lines, and that need the
    longest setup and hold times. It looks at every bit once, at TT. All corners then use these.

Clock to output. One simulation has the reads and writes of `_sequence`. How much later the outputs are with another
slew of clk or another load comes from shorter ones, with one of the two changed. Only the first gate sees the slew
and only the last one the load, so the rest of the table is the sum of both changes. The corner of the table with the
slowest slew and the largest load is simulated as well, to be compared. Each value is the worst over all bits and over
the reads in `_sequence`.

Setup and hold are searched for at every pair of CONSTRAINT_SLEWS, see constraints.py. Here the two slews do not
simply add up: a sum is wrong by up to 12 ps. With several arrays, the one that gets clk first or the one that gets it
last is the worst one, depending on whether clk or the input is faster on the way there. One pair of slews tells which.

The shortest cycle is searched for with whole accesses: a run has to read and write everything right, with the delay
and the split on the sense lines that long cycles give, see `_as_good`. An access ends up to 50 ps later at TT if clk is
still high then, so every cycle has to work with clk high for a short time only and with clk low for a short time only.
The first is HIGH of the access time and the second LOW of the shortest cycle, and both are limits in the views. With
the same low time every longer cycle works, too. Shorter times are not tried.

Energy is what the supply delivers in a cycle, without leakage, and without the energy that charges the load on the
outputs, which power analysis counts for the net. Each change of an input is measured on its own, in cycles without an
access, and taken out of the energy of reads and writes. Those are averages over random data and addresses, so half
of the outputs switch. All bits of a write mask are 1 there, because a write that leaves bits out takes less. Two
simulations, with two and with four bits, give what an array with all its bits takes, because energy grows by the same
amount with every bit. The arrays of a macro add up. With banks, those that are not addressed take what they need for
clk, and an access goes to each bank equally often. That the outputs can change once more when the next access goes to
another bank is not counted. In two banks of 16 x 8 cells it adds up to 5 % to a read.

The capacitance of a pin is that of its wires with all arrays as loads, and for each array what it adds when its first
gates switch. Leakage is the current of an array that has had no access, because after one it takes some ns until the
current is down to that. It also comes from two simulations with a different number of bits, here with the drivers of
all wordlines. The cells that these leave out are added.
"""
import random
from collections import defaultdict
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, replace

from ..circuits import MUX
from . import constraints, cycles, extracted, ngspice
from .assembled import Block
from .cycles import Op, Result
from .extracted import COLUMN, Model


@dataclass(frozen=True)
class Corner:
    process: str
    voltage: float  # V
    temperature: float  # C


CORNERS = (Corner("SS", 0.63, 100.0), Corner("TT", 0.7, 25.0), Corner("FF", 0.77, 0.0))
TYPICAL = CORNERS[1]
SLEWS = (5.0, 10.0, 20.0, 40.0, 80.0, 160.0, 320.0)  # ps, 10 to 90 %
LOADS = (1.44, 2.88, 5.76, 11.52, 23.04, 46.08, 92.16)  # fF
CONSTRAINT_SLEWS = (5.0, 80.0, 320.0)  # ps. At 20 ps, interpolation is within 1.6 ps or on the safe side
AT = 80.0, 80.0  # ps, the pair of them that tells which array is the worst one
NEAR = 2.9  # ps, how far a good guess for a setup or hold time may be off. Then two simulations are enough
CYCLES = ("read", "write", "idle")
EDGES = {"rise": True, "fall": False}
SLEW, LOAD = 20.0, 5.76  # where only the other one varies, and for everything that is not a table
SPARE = 10.0  # ps more than the setup time that was found, while the hold time is searched. The views promise more
SWING = 5.0  # ps per fF of load that an output takes longer to get to its new level, at most. At SS it is 4 to 90 %
HIGH = 0.25  # part of the time from clock to output that clk is high at least
LOW = 0.45  # part of the shortest cycle that clk is low at least. With less, an access ends later, because it waits for
# clk to fall, and the next address has less time to get through the latches to the read mux
LONG = 1500.0  # ps, a cycle that is long enough at any corner, also for four banks of 128 rows
PERIOD = 1.45, 1.35  # the shortest cycle over the time from clock to output is mostly between. The search starts there
_KINDS = ("read", "write", "read", "read", "write", "write", "read", "write", "write", "read", "read", "read", "write",
          "write")  # of cycles for the energy; every order of two is there three times or more


@dataclass(frozen=True)
class Worst:
    """What `survey` finds."""
    block: int  # with the slowest outputs, and
    bits: tuple[int, ...]  # its slowest ones when they rise and when they fall
    split: int  # the bit in there with the smallest split on the sense lines
    data: tuple[dict[str, dict[str, tuple[int, ...]]], ...]  # for each block, {"wd_in": {"setup": the bits for which
    # that is the longest, "hold": the same}}, and with a mask "w_mask_in" with a bit for each of the worst mask bits


Start = Callable[..., Future]  # start(name, function, *arguments) starts a job, and `urgent=True` puts it first


def survey(blocks: list[Block], start: Start) -> Worst:
    # three cycles are enough to compare bits
    runs = {(i, b): start(f"block {i}, bit {b}", _delay, extracted.few(block.far, (b,)), TYPICAL, SLEW, LOAD, LONG, 3)
            for i, block in enumerate(blocks) for b in block.far.bits}
    names = ("wd_in", "w_mask_in") if blocks[0].near.mask else ("wd_in",)
    setup = {(i, n): _search(start, block.near, TYPICAL, n, LONG, *AT, apart=True)
             for i, block in enumerate(blocks) for n in names}
    hold = {(i, n): _search(start, blocks[i].far, TYPICAL, n, LONG, *AT, setup=dict.fromkeys(
        blocks[i].far.pins()[n], max(f.result().values()) + SPARE), apart=True) for (i, n), f in setup.items()}

    def longest(m: Model, name: str, times: dict[str, float]) -> tuple[int, ...]:  # some, as the search has steps
        node = {b: f"wd{b}" if name == "wd_in" else f"mask{cycles.mask_bit(m.mask, b)}" for b in m.bits}
        first = {m.nodes[node[b]]: b for b in reversed(m.bits)}
        return tuple(sorted(first[p] for p in sorted(times, key=times.get)[-3:]))

    data = tuple({n: {"setup": longest(block.near, n, setup[i, n].result()),
                      "hold": longest(block.far, n, hold[i, n].result())} for n in names}
                 for i, block in enumerate(blocks))
    found = {k: f.result() for k, f in runs.items()}
    worst = max(found, key=lambda k: _slowest(found[k]))[0]
    own = {b: r for (i, b), r in found.items() if i == worst}
    bits = {max(own, key=lambda b: own[b][edge]["delay"]) for edge in EDGES}
    return Worst(worst, tuple(sorted(bits)), min(own, key=lambda b: own[b]["split"]), data)


def measure(blocks: list[Block], high: list[Block], worst: Worst, c: Corner, start: Start) -> dict:
    """Everything about one corner, in ps, fF, fJ and uW. `high` is the same macro with the slowest wires of
    pex.process."""
    m, slow = (extracted.few(x[worst.block].far, worst.bits) for x in (blocks, high))
    first, wires = (start(name, _delay, x, c, SLEW, LOAD, LONG, urgent=True)
                    for name, x in (("first access", m), ("slow wires", slow)))
    delay, longer = (_slowest(f.result()) for f in (first, wires))
    pulse, inputs = HIGH * delay, tuple(m.inputs())
    with ThreadPoolExecutor() as pool:
        table = pool.submit(_table, m, c, first.result(), start)
        both = extracted.few(blocks[worst.block].far, tuple(sorted({*worst.bits, worst.split})))
        period = pool.submit(_period, both, c, delay, pulse, start)
        limits: dict = {}
        for n in (*inputs, *((constraints.PICKED,) if m.picked else ())):
            row = limits["addr_in"] if n == COLUMN and not first.result()["open"] else None
            limits[n] = pool.submit(_constraint, blocks, high, worst, c, n, delay, longer, start, row)
        energy = pool.submit(_energy, blocks, c, 3 * delay, start)
        clk_to_out, out_slew, checked = table.result()
        limits, (shortest, order) = {n: f.result() for n, f in limits.items()}, period.result()
        if m.picked:
            limits["addr_in"] = _larger(limits["addr_in"], limits.pop(constraints.PICKED))
        return {"clk_to_out": clk_to_out, "out_slew": out_slew,
                **{kind: {n: limits[n][kind] for n in inputs} for kind in ("setup", "hold")},
                "min_period": shortest, "min_high": pulse, "min_low": LOW * shortest, **energy.result(),
                "checks": {  # what the tables say, and a direct simulation or one with slow wires. Or ps that are left
                    "slowest slew and largest load": [clk_to_out[-1][-1], checked], "slow wires": [delay, longer],
                    "order of the control lines": order,
                    **{f"{kind} of {n}, slow wires": limits[n][f"slow {kind}"] for kind in ("setup", "hold")
                       for n in inputs}}}


# --- clock to output ------------------------------------------------------------------------------------------

def _sequence(m: Model) -> tuple[list[Op], dict[int, int]]:
    """Reads at both ends of the bitlines, also right after a write of the opposite in the same columns. The last row
    has the data that the offset of every amplifier works against. Every bit rises and falls. With a mask, the last read
    is a write that must not change anything, which shows the same word."""
    far, near, full = 0, m.words - 1, m.full
    odd = sum(1 << b for b in m.bits if b % 2)
    last = Op(far, full, we=True, mask=0) if m.mask else Op(far)
    return ([Op(far), Op(near), Op(far, full, we=True), Op(near), Op(far), Op(far, 0, we=True), Op(near), last],
            {far: odd, near: full ^ odd})


def _right(r: Result) -> bool:
    return r.kept and r.glitch < cycles.THRESHOLD and all(c.ok for c in r.cycles)


def _settings(c: Corner) -> dict:
    return {"corner": c.process, "vdd": c.voltage, "temperature": c.temperature}


def _delay(m: Model, c: Corner, clk_slew: float, load: float, cycle: float, count: int | None = None) -> dict:
    """{edge: {"delay": ps, "slew": ps}}, the largest of all bits, for the first `count` cycles of `_sequence` or all of
    them, the smallest "split" in mV, and whether the read mux of the column is "open" when clk rises. The first cycle
    does not count, because the outputs start in an unknown state."""
    ops, memory = _sequence(m)
    ops = ops[:count]
    cycle += 2 * clk_slew + SWING * load
    result, w = extracted.measure(m, ops, cycle=cycle, memory=memory, clk_slew=clk_slew, loads=(load,) * len(m.bits),
                                  setup=100 + 0.5 * clk_slew, hold=100 + 0.5 * clk_slew, **_settings(c))
    if not _right(result):
        raise RuntimeError(f"wrong data at {c}, slew {clk_slew} ps, load {load} fF: {result}")
    out = {edge: {"delay": 0.0, "slew": 0.0} for edge in EDGES}
    for i in range(1, len(ops)):
        edge_time = extracted.first_edge(clk_slew) + i * cycle
        span = edge_time + cycles.KEPT, edge_time + cycle + cycles.KEPT
        for b in m.bits:
            for edge, rising in EDGES.items():
                at = [w.crossings(f"rd{b}", part * c.voltage, rising, *span) for part in (0.5, 0.1, 0.9)]
                if at[0]:
                    out[edge]["delay"] = max(out[edge]["delay"], at[0][-1] - edge_time)
                    out[edge]["slew"] = max(out[edge]["slew"], abs(at[2][-1] - at[1][-1]))
    edge, line = extracted.first_edge(clk_slew) + cycle, f"YB{ops[1].addr % MUX}_{m.bits[0]}"
    return out | {"split": min(x.split for x in result.cycles[1:] if x.split is not None),
                  "open": w.at(line, edge) < c.voltage / 2}


def _slowest(run: dict) -> float:
    return max(run[edge]["delay"] for edge in EDGES)


def _table(m: Model, c: Corner, first: dict, start: Start) -> tuple[list[list[float]], list[float], float]:
    """(clock to output [slew of clk][load], output slew [load], clock to output for the last of both), all in ps. The
    last one is simulated, the rest is `first` and what a slew and a load change."""
    cycle, count = 2 * _slowest(first), 3  # reads that let every output rise and fall
    runs = {(s, fF): start(f"clk slew {s}, load {fF}", _delay, m, c, s, fF, cycle, count)
            for s in SLEWS for fF in LOADS if s == SLEW or fF == LOAD}
    last = start("slowest slew and largest load", _delay, m, c, SLEWS[-1], LOADS[-1], cycle)
    runs = {k: f.result() for k, f in runs.items()}

    def change(edge: str, what: str, s: float, fF: float) -> float:
        return runs[s, fF][edge][what] - runs[SLEW, LOAD][edge][what]

    delay = [[max(first[e]["delay"] + change(e, "delay", s, LOAD) + change(e, "delay", SLEW, fF) for e in EDGES)
              for fF in LOADS] for s in SLEWS]
    slew = [max(first[e]["slew"] + change(e, "slew", SLEW, fF) for e in EDGES) for fF in LOADS]
    return delay, slew, _slowest(last.result())


# --- shortest cycle -------------------------------------------------------------------------------------------

def _access(m: Model, c: Corner, cycle: float, high: float) -> dict:
    """What `_as_good` compares, for a run with clk high for the part `high` of each cycle. If that is short, inputs
    keep their value after the edge. Then an address can stay, and the read mux that opens after an access is the one
    that was open before, which is the fastest."""
    ops, memory = _sequence(m)
    r = extracted.simulate(m, ops, cycle=cycle, memory=memory, high=high, setup=100,
                           hold=None if high < 0.5 else 100, **_settings(c))
    return _seen(r)


def _seen(r: Result) -> dict:
    return {"right": _right(r), "delay": [x.delay for x in r.cycles], "split": [x.split for x in r.cycles],
            "order": r.margins,
            "margins": [r.margins[rule] for rule in (
                "precharge off before wordline on", "read mux off before sense amplifier on", cycles.WRITTEN)]}


def _as_good(r: dict, relaxed: dict) -> bool:
    """Everything right, no output more than 3 ps later than with a long cycle, no split on the sense lines more than
    10 mV smaller, and the order of the control lines and the time that is left after a write within 3 ps of what it
    was."""
    return (r["right"]
            and all(a <= b + 3 for a, b in zip(r["delay"][1:], relaxed["delay"][1:]) if a and b)
            and all(a >= b - 10 for a, b in zip(r["split"][1:], relaxed["split"][1:]) if a is not None)
            and all(a >= b - 3 for a, b in zip(r["margins"], relaxed["margins"])))


def _period(m: Model, c: Corner, delay: float, pulse: float, start: Start) -> tuple[float, dict[str, float]]:
    """The shortest cycle in ps, up to 4 ps too long, both if clk is high for `pulse` ps and if it is low for the part
    LOW of the cycle. And the smallest margins of cycles.Result in that cycle."""
    def run(cycle: float, *parts: float) -> list[Future]:
        return [start(f"cycle {cycle:.1f} ps, clk high for {part * cycle:.1f} ps", _access, m, c, cycle, part,
                      urgent=True) for part in parts]

    good, bad = 2 * delay, delay
    reference = run(good, pulse / good)[0].result()  # writes have the least time if clk is high for a short time
    if not reference["right"]:
        raise RuntimeError(f"wrong data at {c} if clk is high for {pulse:.0f} ps")
    tried, best = [x * delay for x in PERIOD], [reference]
    while good - bad > 4:
        runs = [run(x, pulse / x, 1 - LOW) for x in tried]
        results = [[f.result() for f in pair] for pair in runs]
        fails = [*(all(_as_good(r, reference) for r in pair) for pair in results), False].index(False)
        best = [best, *results][fails]
        xs = [good, *tried, bad]
        good, bad = xs[fails], xs[fails + 1]
        tried = [good - (good - bad) * k / 3 for k in (1, 2)]
    if good == 2 * delay:
        raise RuntimeError(f"no cycle shorter than {good:.0f} ps works at {c}, where the search starts")
    return good, {rule: min(r["order"][rule] for r in best) for rule in reference["order"]}


# --- setup and hold ---------------------------------------------------------------------------------------------

def _search(start: Start, m: Model, c: Corner, name: str, cycle: float, clk_slew: float, slew: float,
            setup: dict[str, float] | None = None, about: str = "", apart: bool = False,
            guess: tuple[float, float] | None = None) -> Future:
    return start(f"{'hold' if setup else 'setup'} of {name} at {clk_slew} and {slew} ps{about}", constraints.search, m,
                 name, setup, c.process, c.voltage, c.temperature, clk_slew, slew,
                 cycle + (3 if setup else 1.6) * max(clk_slew, slew), apart, guess)


def _constraint(blocks: list[Block], high: list[Block], worst: Worst, c: Corner, name: str, delay: float,
                longer: float, start: Start, row: Future | None = None) -> dict:
    """{"setup": [slew of clk][slew of the input], "hold": the same, "slow setup": [ps, ps with the slowest wires] at
    AT, "slow hold": the same}

    `row` is for the bits that pick the column if clk opens the read mux: the result for those that pick the row. The
    column could come later than the row then, even after the edge, but would also have to stay for longer. All bits of
    an address normally come from the same registers. So a shorter setup time than that of the row helps nobody, while
    the longer hold time would cost buffers. The column gets the setup time of the row, and the hold time that goes with
    it."""
    register = name in ("we_in", "wd_in", "w_mask_in")  # these need no whole access
    low, middle, high_slew = CONSTRAINT_SLEWS
    out, found_setup = {}, {}
    if row:
        out = {kind: row.result()[kind] for kind in ("setup", "slow setup")}
        found_setup = {(a, b): ps for a, line in zip(CONSTRAINT_SLEWS, out["setup"])
                       for b, ps in zip(CONSTRAINT_SLEWS, line)}

    def place(group: list[Block], i: int, k: int, kind: str) -> Model:
        m, bits = group[i].places[k], worst.data[i].get(name)
        # the slowest bits come from another array. If they all are spare ones in this array, its others count
        return replace(m, bits=tuple(b for b in bits[kind] if b in m.bits) or m.bits) if bits else m

    for kind in ("hold",) if row else ("setup", "hold"):
        def search(m: Model, pair: tuple[float, float], access: float, guess=None, about: str = "") -> Future:
            # a hold time is the one that is needed together with the setup time in the views
            setup = {name: found_setup[pair] + SPARE} if kind == "hold" else None
            return _search(start, m, c, name, access * (1 if register else 1.6), *pair, setup, about, guess=guess)

        places = [(i, k) for i, block in enumerate(blocks) for k in range(len(block.places))]
        first = {}
        for p in places:
            guess = (first[places[0]], NEAR) if first else None
            first[p] = search(place(blocks, *p, kind), AT, delay, guess, f", array {p}").result()[name]
        at = max(first, key=first.get)
        found = {AT: first[at]}
        slow = search(place(high, *at, kind), AT, longer, (found[AT] + NEAR, NEAR), ", slow wires")
        # one slew that is not that of AT, then two, where both changes about add up
        runs = {(a, b): search(place(blocks, *at, kind), (a, b), delay, (found[AT], 25.0 if low in (a, b) else 50.0))
                for a, b in ((low, middle), (high_slew, middle), (middle, low), (middle, high_slew))}
        found |= {pair: f.result()[name] for pair, f in runs.items()}
        runs = {(a, b): search(place(blocks, *at, kind), (a, b), delay,
                               (found[a, middle] + found[middle, b] - found[AT], NEAR))
                for a in (low, high_slew) for b in (low, high_slew)}
        found |= {pair: f.result()[name] for pair, f in runs.items()}
        out[kind] = [[found[a, b] for b in CONSTRAINT_SLEWS] for a in CONSTRAINT_SLEWS]
        out[f"slow {kind}"] = [first[at], slow.result()[name]]
        found_setup = found
    return out


def _larger(a, b):
    """The larger of any two numbers in the same place."""
    if isinstance(a, dict):
        return {k: _larger(x, b[k]) for k, x in a.items()}
    return [_larger(x, y) for x, y in zip(a, b)] if isinstance(a, list) else max(a, b)


# --- energy, capacitance, leakage -------------------------------------------------------------------------------

def _energy(blocks: list[Block], c: Corner, cycle: float, start: Start) -> dict:
    """{"cycle_energy": fJ per kind of cycle, "input_energy": fJ per change, "caps": fF, "leakage": uW} of the macro"""
    runs, resting = {}, {}
    for i, block in enumerate(blocks):
        m = block.near
        chosen = _alike(m)
        for n in {2, 4} if len(chosen) == 4 else {1, len(chosen)}:
            part, whole = (extracted.few(m, chosen[:n], inputs=True, drivers=drivers) for drivers in (False, True))
            runs[i, n] = start(f"energy of array {i} with {n} bits", _charges, part, c, cycle)
            resting[i, n] = start(f"leakage of array {i} with {n} bits", _leakage, whole, c)
    names = tuple(blocks[0].near.inputs())
    cycle_energy, input_energy = dict.fromkeys(CYCLES, 0.0), dict.fromkeys(names, 0.0)
    abreast = sum(block.count * block.share for block in blocks)  # arrays that share the bits of a word
    leakage, wires, gates, data = 0.0, {}, defaultdict(float), {n: 0.0 for n in names if n in ("wd_in", "w_mask_in")}
    for i, block in enumerate(blocks):
        found, rest = ({n: f.result() for (j, n), f in x.items() if j == i} for x in (runs, resting))
        few, more = min(found), max(found)
        bits = sum(n.startswith("SAE_") for n in block.near.nodes)  # with a spare one, which takes as much

        def with_all(x: dict[int, dict]) -> dict:
            return {k: v + (x[more][k] - v) * (bits - few) / max(more - few, 1) for k, v in x[few].items()}

        r = with_all(found)
        leakage += block.count * sum(with_all(rest).values()) * c.voltage
        for kind in CYCLES:
            other = r["idle"] if kind == "idle" else r.get("other", 0.0)
            fJ = block.share * r[kind] + (1 - block.share) * other
            cycle_energy[kind] += block.count * (fJ - c.voltage * r["quiet"] * cycle)
        # A bit goes to one array of every bank, or to some if it is of a mask. What is simulated of it does not depend
        # on the other bits
        metal = _metal(block.near)
        places = {n: {net: block.registers.get(net, 1) for net in metal if net.startswith(n)} for n in data}
        for name, of in places.items():
            input_energy[name] += (block.count / abreast * sum(of.values()) / len(of)
                                   * found[few][f"energy of {name}"])
        for name in ("we_in", "addr_in", COLUMN):
            input_energy[name] += block.count * r[f"energy of {name}"]
        input_energy["ce_in"] += block.count * (block.share * r["energy of ce_in"]
                                                + (1 - block.share) * r.get("energy of ce_in, other", 0.0))
        for key in (k for k in r if isinstance(k, tuple)):
            kind, name, pin = key
            if name in data:
                if kind == "wires":  # and of all pins the one with the longest wires and the most registers
                    each = ((found[few][key] - metal[pin]) / places[name][pin]
                            + found[few]["gates", name, pin] / block.share)
                    data[name] = max(data[name], *(metal[net] + n * each for net, n in places[name].items()))
            elif kind == "wires":
                wires[name, pin] = r[key]  # the same in every model of the macro
            else:
                gates[name, pin] += block.count * r[key]
    caps = {n: max(fF + gates[k] for k, fF in wires.items() if k[0] == n) for n in ("clk", "we_in", "ce_in", "addr_in")}
    return {"cycle_energy": cycle_energy, "input_energy": input_energy, "caps": caps | data,
            "leakage": leakage}


def _alike(m: Model) -> tuple[int, ...]:
    """Up to four bits, first the one with the most capacitance on wd_in. The third is like the first and the fourth
    like the second: the offsets of their amplifiers work against the same data."""
    metal = _metal(m)
    order = sorted(m.bits, key=lambda b: metal[m.nodes[f"wd{b}"]], reverse=True)
    out = order[:1]
    for odd in (1, 0, 1):
        out += [b for b in order if b not in out and (b - out[0]) % 2 == odd][:1]
    return tuple(out)


def _metal(m: Model) -> dict[str, float]:
    """fF of the wires on each net of the macro."""
    out: dict[str, float] = defaultdict(float)
    for n, near in m.network.c.items():
        out[m.of.get(n)] += sum(fF for other, fF in near.items() if m.of.get(other) != m.of.get(n))
    return out


def _charges(m: Model, c: Corner, cycle: float) -> dict[str, float]:
    """fJ per kind of cycle with leakage, also of an "other" bank than the one that is addressed, "energy of" each input
    in fJ per change, the "quiet" current in fC per ps, and the results of `_pins`. Each bit has the same data as the
    one after the next in `m.bits`."""
    def word(two: int) -> int:
        return sum((two >> i % 2 & 1) << b for i, b in enumerate(m.bits))

    far, near, data, pins = 0, m.words - 1, word(1), m.inputs()
    setup, ramp = 100.0, extracted.SLEW / extracted.FULL

    def starts(count: int) -> list[float]:  # of the first cycles, before the inputs change
        return [extracted.first_edge() + i * cycle - setup - ramp for i in range(count)]

    def run(ops: list[Op], memory: dict[int, int]):
        result, w = extracted.measure(m, ops, cycle=cycle, memory=dict(memory), setup=setup, hold=None,
                                      loads=(LOAD,) * len(m.bits), **_settings(c))
        if not _right(result):
            raise RuntimeError(f"wrong data at {c}: {result}")
        return w, [c.voltage * _integral(w, "i(vdd)", t, t + cycle) for t in starts(len(ops))]

    # One input at a time up and down, without an access
    read, still = Op(far, data), Op(far, data, ce=False)
    toggles = {"addr_in": replace(still, addr=near - MUX + 1), COLUMN: replace(still, addr=1),
               "wd_in": replace(still, data=m.full ^ data), "we_in": replace(still, we=True),
               **({"w_mask_in": replace(still, mask=0)} if m.mask else {})}
    ops = [read, read, still, still, *(op for changed in toggles.values() for op in (changed, still)), still,
           read, read]
    w, e = run(ops, {far: data, near: data})
    calm = 0.15 * cycle  # before the inputs change, long after clk has fallen
    idle = e[-3]
    inputs = {n: (e[i] + e[i + 1] - 2 * idle) / 2 / len(pins[n]) for i, n in zip(range(4, len(ops), 2), toggles)}
    inputs["ce_in"] = (e[2] - idle + e[-2] - e[-1]) / 2
    # Whether one or more of these bits change, one line of the read mux opens and one closes. When the next column is
    # a random one, one bit changes on average, and the column does in all but 1 of MUX cases
    inputs[COLUMN] *= len(pins[COLUMN]) * (1 - 1 / MUX) / (len(pins[COLUMN]) / 2)

    begin = starts(len(ops))[-2]
    quiet = _integral(w, "i(vdd)", begin - calm, begin) / calm

    other = {}
    if m.picked:
        away = replace(m, picked={p: 1 - value for p, value in m.picked.items()})
        ops = [read, read, read, still, still, read, read]
        _, w = extracted.measure(away, ops, cycle=cycle, setup=setup, hold=None, **_settings(c))
        away_e = [c.voltage * _integral(w, "i(vdd)", t, t + cycle) for t in starts(len(ops))]
        other = {"other": away_e[2], "energy of ce_in, other": (away_e[3] - away_e[4] + away_e[5] - away_e[6]) / 2}

    # Reads and writes, with random data and addresses
    rng = random.Random(1)
    memory = {MUX * r + k: word(rng.randrange(4)) for r in (0, m.rows - 1) for k in range(MUX)}
    ops = [Op(rng.choice(list(memory)), word(rng.randrange(4)), kind == "write") for kind in _KINDS]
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
                                - ((a.addr ^ b.addr) // MUX).bit_count() * inputs["addr_in"]
                                - ((a.addr ^ b.addr) % MUX).bit_count() * inputs[COLUMN]
                                - (a.data ^ b.data).bit_count() * inputs["wd_in"])
    return ({kind: sum(v) / len(v) for kind, v in found.items()} | other | {"idle": idle, "quiet": quiet}
            | {f"energy of {n}": fJ for n, fJ in inputs.items()} | _pins(m, c))


def _integral(w, name: str, start: float, stop: float) -> float:
    """Of a current in A over a time in ps, in fC."""
    i, j, v = w.index(start), w.index(stop), w.v[name]
    return 1000 * sum((v[k] + v[k + 1]) / 2 * (w.t[k + 1] - w.t[k]) for k in range(i, j))


def _pins(m: Model, c: Corner) -> dict[tuple[str, str, str], float]:
    """{("wires", input, pin): fF with all arrays as nothing but loads, ("gates", input, pin): fF more with this one in
    full, where the first gates behind a pin switch}. Each input goes up and down once, without an access."""
    groups = {"clk": ("clk",), **m.pins()}
    groups["addr_in"] += tuple(m.picked)
    ramp, apart = extracted.SLEW / extracted.FULL, 200.0  # ps
    at = {name: 100 + 2 * i * apart for i, name in enumerate(groups)}
    stop = 100 + 2 * len(groups) * apart
    sources = [extracted.source(pin, [(0, 0), (at[name], 0), (at[name] + ramp, 1), (at[name] + apart, 1),
                                      (at[name] + apart + ramp, 0)], c.voltage)
               for name, pins in groups.items() for pin in pins]
    pins = [p for group in groups.values() for p in group]
    parts = [[*extracted.supplies(c.voltage), *extracted.cut(m, [], pins).spice()],
             extracted.deck(m, c.voltage, {MUX * r + k: 0 for r in (0, m.rows - 1) for k in range(MUX)})]
    found = []
    for lines in parts:
        w = extracted.transient(lines + sources, {p: f"i(v{p})" for p in pins}, stop, c.process, c.temperature)
        found.append({(name, p): sum(abs(_integral(w, p, at[name] + i * apart, at[name] + (i + 1) * apart))
                                     for i in (0, 1)) / 2 / c.voltage for name, group in groups.items() for p in group})
    loads, full = found
    return {("wires", *k): fF for k, fF in loads.items()} | {("gates", *k): full[k] - fF for k, fF in loads.items()}


def _leakage(m: Model, c: Corner) -> dict[str, float]:
    """uA from the supply before the first access: "simulated", without the cells, and what each of "cells" adds. All
    cells of the array count there, also those that are not simulated."""
    stop = 200.0  # ps, and the first half is there for the voltages to settle
    lines = extracted.deck(m, c.voltage, {MUX * r + k: 0 for r in (0, m.rows - 1) for k in range(MUX)})
    pins = {p: 0 for group in m.pins().values() for p in group} | m.picked | {"clk": 0}
    lines += [extracted.source(pin, [(0, value), (stop, value)], c.voltage) for pin, value in pins.items()]
    gates = {m.of[d.g]: f"v({d.g})" for d in m.network.devices if d.g not in extracted.IDEAL}
    w = extracted.transient(lines, {"i(vdd)": "i(vdd)", **gates}, stop, c.process, c.temperature)
    if halfway := [n for n in gates if any(0.1 < w.at(n, t) / c.voltage < 0.9 for t in (stop / 2, stop))]:
        raise RuntimeError(f"at rest, {', '.join(halfway)} is neither high nor low at {c}")
    quiet = -_integral(w, "i(vdd)", stop / 2, stop) / (stop / 2) * 1000
    supply = [f"vdd vdd 0 {c.voltage}", f"vone one 0 {c.voltage}", *(f".nodeset v({n})={v}" for n, v in (
        ("q", c.voltage), ("qb", 0)))]
    pu, pg, pd = m.fins
    cell = [f"Np0 q qb vdd vdd 0 pmos_sram l=20n nfin={pu}", f"Np1 qb q vdd vdd 0 pmos_sram l=20n nfin={pu}",
            f"Nd0 q qb 0 0 0 nmos_sram l=20n nfin={pd}", f"Nd1 qb q 0 0 0 nmos_sram l=20n nfin={pd}",
            f"Na0 one 0 q 0 0 nmos_sram l=20n nfin={pg}", f"Na1 one 0 qb 0 0 nmos_sram l=20n nfin={pg}"]
    load = ["Noff one 0 0 0 0 nmos_sram l=20n nfin=1"]  # that stands for the cells of the other rows on a bitline

    def current(devices: list[str]) -> float:
        row, = ngspice.run("\n".join([*supply, *devices]), {"op": ("op", ["i(vdd)", "i(vone)"])}, c.process,
                           temperature=c.temperature)["op"]
        return -1e6 * (row[1] + row[2])

    fins = sum(d.nfin for d in m.network.devices if "offBL" in d.name)
    one = current(cell)
    return {"simulated": quiet - 2 * MUX * len(m.bits) * one - fins * current(load), "cells": m.cells * one}
