"""Setup and hold times of a finished macro, found by moving one edge of an input towards the clock until the macro
does something else.

Only the standard cells and wordline drivers that can influence what is watched are simulated, with the extracted
wires between them. All other transistors on their nets stay as loads, with both ends at a supply, in up to LOADS
places along the net.

For the setup time an input changes once per cycle, `x` before the rising edge of clk, and to the other value every
time. For the hold time it is right only from a given setup time before the edge to `x` after it, because a timing
tool grants both at once, and with slow edges the time between can be too short for a latch. A cycle passes if
everything that the input controls does the same as in a cycle where `x` is large: the same edges at half the supply,
none more than LATE later or earlier, and no line that should stay closed gets more than THRESHOLD of gate
drive. What is watched
  * addr_in: all wordlines and the select lines of the read mux
  * ce_in: the same, and the latch ACT that starts an access. Its other value must start nothing
  * we_in, wd_in: the output of their register, and for wd_in the inverter after it
The first cycle of a run only counts as a start, because a register can wake up with either value or between them. The
others go from safe to risky, and only those before the first that fails count. So it does not matter that a failure can
confuse the cycles after it.
"""
import math
from collections import defaultdict
from dataclasses import dataclass, replace

from ..circuits import MUX
from ..pex.extract import GROUND, SUPPLIES, Device
from ..pex.reduce import Network, eliminate, join
from . import cycles, extracted
from .extracted import FULL, TAU, VDD, Model

LATE = 3.0  # ps
STEP = 2.0  # ps, how finely a time is searched for
POINTS = 2  # times tried in one simulation, each for a rising and a falling input. A simulation with n of them takes
# 2 n + 3 cycles and makes the gap n + 1 times smaller, and that is fastest with 2
GROUPS = (("we_in", "wd_in"), ("addr_in",), ("ce_in",))  # tested together. Without ce_in the address does nothing
LOADS = 4  # for each net and model
WRONG = 100.0  # ps for which an input is wrong before its setup time, when a hold time is searched for
SETTLE = 30.0  # ps before a cycle's edge that belong to it. By then the access before it is over


@dataclass(frozen=True)
class Front:
    """What of a macro is needed to test its inputs."""
    network: Network
    pins: dict[str, tuple[str, ...]]
    watched: dict[str, tuple[str, ...]]  # input -> nodes
    start: dict[str, float]


def front(m: Model, names: tuple[str, ...]) -> Front:
    """For the inputs in `names`."""
    wordlines = tuple(m.nodes[f"wl{r}_0"] for r in range(m.rows))
    address = wordlines + tuple(m.nodes[f"YB{c}_0"] for c in range(MUX))

    def gate(net: str) -> str:
        return next(d.g for d in m.network.devices if m.of[d.g] == net)

    watched = {"addr_in": address, "ce_in": (*address, gate(m.hidden["ctl_act"])),
               "we_in": (gate(m.hidden["ctl_wen"]),), "wd_in": tuple(m.nodes[f"D{b}"] for b in range(m.bits))}
    watched = {n: watched[n] for n in names}
    pins = {"addr_in": tuple(f"addr_in[{i}]" for i in range((m.words - 1).bit_length())), "ce_in": ("ce_in",),
            "we_in": ("we_in",), "wd_in": tuple(f"wd_in[{b}]" for b in range(m.bits))}

    logic, others = [d for d in m.network.devices if d.name in m.logic], []
    needed = _cone(logic, m.of, {m.of[n] for group in watched.values() for n in group})
    devices, loads = [], defaultdict(list)
    for d in m.network.devices:
        if d.name in m.logic and {m.of[d.d], m.of[d.s]} & needed:
            devices.append(d)
        else:
            others.append(d)
    alive = {m.of[n] for d in devices for n in (d.d, d.g, d.s)}
    for d in others:
        if m.of[d.g] in alive and d.g not in m.network.fixed:
            loads[m.of[d.g], d.model].append(d)
    for (_, model), group in loads.items():
        rest, count = VDD if model[0] == "p" else GROUND, min(LOADS, len(group))
        group.sort(key=lambda d: (d.x, d.y))
        for i in range(count):
            part = group[len(group) * i // count:len(group) * (i + 1) // count]
            devices.append(replace(part[len(part) // 2], d=rest, s=rest, nfin=sum(d.nfin for d in part)))
    net = replace(m.network, devices=devices)
    alive |= {p for group in pins.values() for p in group}
    dead = {n: GROUND for n in {*net.g, *net.c} - net.fixed if m.of[n] not in alive}
    net = join(net, dead)
    eliminate(net, TAU, [n for group in (*watched.values(), *pins.values(), ("clk",)) for n in group])
    nodes = {n for d in net.devices for n in (d.d, d.g, d.s)}
    return Front(net, pins, watched, {n: v for n, v in m.start.items() if n in nodes})


def _cone(devices: list[Device], of: dict[str, str], nets: set[str]) -> set[str]:
    """All nets that can influence `nets`: those behind a transistor with one end on them, and on its gate."""
    ends = defaultdict(list)
    for d in devices:
        for n in (d.d, d.s):
            ends[of[n]].append(d)
    found, todo = set(), list(nets)
    while todo:
        net = todo.pop()
        if net not in found and net not in (*SUPPLIES, VDD, GROUND):
            found.add(net)
            todo += [of[n] for d in ends[net] for n in (d.d, d.g, d.s)]
    return found


def _run(f: Front, setup: dict[str, float] | None, offsets: dict[str, list[float]], corner: str, vdd: float,
         temperature: float, clk_slew: float, slew: float, cycle: float) -> dict[str, list[bool]]:
    """Whether each of the offsets works, for the inputs that are given: as setup times, or as hold times together with
    `setup`. The first must be a safe one."""
    pairs = range(len(next(iter(offsets.values()))))
    count = 1 + 2 * len(pairs)
    ramp = slew / FULL
    first = (extracted.START + 1.25 * max(clk_slew, slew) + max(x for xs in offsets.values() for x in xs)
             + (max(setup.values()) if setup else 0))
    clock = cycles.clock(count, cycle, 0.5, clk_slew / FULL, first)
    stop = first + count * cycle
    lines = [f"vdd {VDD} 0 {vdd}", *f.network.spice(),
             *(f".ic v({n})={vdd * v:g}" for n, v in f.start.items()),
             extracted.source("clk", clock, vdd)]
    for name, pins in f.pins.items():
        points = [(0.0, 0)]
        if name not in offsets:
            points = [(0.0, int(name == "ce_in"))]  # an access in every cycle
        for i in range(count if name in offsets else 0):
            edge, x, value = first + i * cycle, offsets[name][max(i - 1, 0) // 2], 1 - i % 2
            if setup is None:
                cycles.change(points, edge - x, value, ramp)
            else:
                cycles.change(points, edge - setup[name], value, ramp)
                cycles.change(points, edge + x, 1 - value, ramp)
                cycles.change(points, edge + cycle - setup[name] - ramp - WRONG, value, ramp)
        lines += [extracted.source(pin, points, vdd) for pin in pins]
    nodes = dict.fromkeys(n for name in offsets for n in f.watched[name])
    w = extracted.transient(lines, {n: f"v({n})" for n in nodes}, stop, corner, temperature)

    def events(node: str, i: int) -> list[tuple[bool, float]]:
        edge = first + i * cycle
        span = edge - SETTLE, min(edge + cycle - SETTLE, stop)
        return sorted(((rising, t - edge) for rising in (True, False)
                       for t in w.crossings(node, vdd / 2, rising, *span)), key=lambda e: e[1])

    def same(node: str, i: int) -> bool:
        want, got = events(node, 2 - i % 2), events(node, i)
        if not want:
            a, b = w.index(first + i * cycle - SETTLE), w.index(first + (i + 1) * cycle - SETTLE)
            piece = w.v[node][a:b]
            return not got and max(piece) - piece[0] < cycles.THRESHOLD > piece[0] - min(piece)
        return len(want) == len(got) and all(a[0] == b[0] and abs(a[1] - b[1]) <= LATE for a, b in zip(want, got))

    for name in offsets:
        if not any(events(n, i) for n in f.watched[name] for i in (1, 2)):
            raise RuntimeError(f"nothing happens after {name}, so its times cannot be found")
    return {name: [all(same(n, i) for n in f.watched[name] for i in (2 * k + 1, 2 * k + 2)) for k in pairs]
            for name in offsets}


def search(m: Model, names: tuple[str, ...], setup: dict[str, float] | None, corner: str, vdd: float,
           temperature: float, clk_slew: float, slew: float, cycle: float) -> dict[str, float]:
    """The setup time in ps of the inputs in one of GROUPS, or the hold time that they need together with `setup`. It is
    the worse of a rising and a falling one, and up to STEP too long. Slews are 10 to 90 %, and `cycle` has to be long
    enough for an access after a slow edge."""
    f, reach, kind = front(m, names), max(clk_slew, slew), "hold" if setup else "setup"
    safe, least = 100 + 0.7 * reach, dict.fromkeys(names, -50 - 0.6 * reach)
    if setup:
        least = {n: max(x, -setup[n]) for n, x in least.items()}  # there an input would never be right
    good, bad = dict.fromkeys(names, safe), dict(least)
    while (gap := max(good[n] - bad[n] for n in names)) > STEP:
        points = min(POINTS, math.ceil(gap / STEP) - 1)
        tried = {n: [good[n] - (good[n] - bad[n]) * k / (points + 1) for k in range(1, points + 1)] for n in names}
        works = _run(f, setup, {n: [safe, *xs] for n, xs in tried.items()}, corner, vdd, temperature, clk_slew, slew,
                     cycle)
        for n in names:
            fails = [*works[n], False].index(False)
            if fails == 0:
                raise RuntimeError(f"{n} does not work with a {kind} time of {safe} ps")
            xs = [good[n], *tried[n], bad[n]]
            good[n], bad[n] = xs[fails - 1], xs[fails]
    if any(bad[n] == least[n] for n in names):
        raise RuntimeError(f"an input still works with a {kind} time of about {min(least.values()):.0f} ps")
    if any(good[n] == safe for n in names):
        raise RuntimeError(f"an input only works with a {kind} time of {safe} ps, where the search starts")
    return good
