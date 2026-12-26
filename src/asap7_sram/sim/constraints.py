"""Setup and hold times of a finished macro, found by moving one edge of an input towards the clock until the macro
does something else.

Only the standard cells and wordline drivers that can influence what is watched are simulated, with the extracted
wires between them. All other transistors on their nets stay as loads, see extracted.cut.

For the setup time an input changes once per cycle, `x` before the rising edge of clk, and to the other value every
time. For the hold time it is right only from a given setup time before the edge to `x` after it, because a timing
tool grants both at once, and with slow edges the time between can be too short for a latch. A cycle passes if
everything that the input controls does the same as in a cycle where `x` is large: the same edges at half the supply,
none more than LATE later or earlier, and no line that should stay closed gets more than THRESHOLD of gate
drive. What is watched
  * addr_in, the bits that pick the row, all of which change together: the first and the last wordline, which are
    selected in turn
  * COLUMN, the bits that pick the column, which change together as well: the read mux of all columns. It follows the
    address and not clk, so its edges may move. What counts is the time from there to the wordline, see `column`, and
    that is the wordline of the last row, which opens first. If clk opens the read mux, its edges may not move
  * ce_in: the latch ACT and what it does together with SET, which comes before it: a line of the first decoder, XA0,
    and the precharge. The rest of the access only follows these. SET itself may fall at any time when ACT is there.
    With banks that depends on ce, and so does how soon ACT falls after DONE if clk is still high then. Both times are
    fine, so the last edges of these lines may move, but DONE may not. With banks also whether the flip-flop gets a
    clock that keeps if this bank was the last one read, and what it keeps
  * PICKED, the address bits that pick the bank: the same, but for that clock. They change between this bank and the one
    with the opposite of every bit
  * we_in, wd_in, w_mask_in: the output of their register, and for the last two the inverter after it
The first cycle of a run only counts as a start, because a register can wake up with either value or between them. The
others go from safe to risky, and only those before the first that fails count. So it does not matter that a failure can
confuse the cycles after it.
"""
import math
from dataclasses import dataclass

from ..circuits import MUX
from ..pex.reduce import Network
from . import cycles, extracted
from .extracted import COLUMN, FULL, Model

LATE = 3.0  # ps
STEP = 2.0  # ps, how finely a time is searched for
POINTS = 2  # times tried in one simulation, each for a rising and a falling input. A simulation with n of them takes
# 2 n + 3 cycles and makes the gap n + 1 times smaller, and that is fastest with 2
WRONG = 100.0  # ps for which an input is wrong before its setup time, when a hold time is searched for
PICKED = "bank"
ACCESS = "ctl_act", "ctl_donen", "XA0", "PCHB"  # each has an edge when an access starts, or ends for DONE, and one back
OPEN = 10.0  # ps from the read mux to the wordline, both at half the supply. With less, the split on the sense lines
# gets more than 10 mV smaller than with an early address, which characterize._as_good does not take
EARLY = 1.0  # ps that the read mux may close before the usual time, when a latch loses the address before SENSE closes
# the mux. In a ps the sense lines get about 3 mV further apart
SETTLE = 30.0  # ps before a cycle's edge that belong to it. By then the access before it is over


@dataclass(frozen=True)
class Front:
    """What of a macro is needed to test an input, or several with a time for each."""
    network: Network
    pins: dict[str, tuple[str, ...]]
    watched: dict[str, tuple[str, ...]]  # nodes, for each input
    still: dict[str, int]  # other pins that are connected, and their values
    inverted: tuple[str, ...]  # pins that are 0 when the input is 1
    start: dict[str, float]
    back: frozenset[str]  # watched nodes whose last edge in a cycle may move
    wordline: tuple[str, ...] = ()  # for COLUMN: the wordline at the first and at the last bit, and
    mux: tuple[tuple[str, ...], ...] = ()  # the line of the read mux of each column there


def front(m: Model, name: str, apart: bool = False) -> Front:
    """For one input, or with `apart` for each of its pins on its own."""
    def gate(net: str) -> str:
        return next(d.g for d in m.network.devices if m.of[d.g] == net)

    def ends(line: str) -> tuple[str, ...]:
        return tuple(m.nodes[f"{line}_{b}"] for b in (m.bits[0], m.bits[-1]))

    wordline, mux = (), ()
    if name == COLUMN:
        watched, wordline, mux = (), ends(f"wl{m.rows - 1}"), tuple(ends(f"YB{k}") for k in range(MUX))
    elif name == "addr_in":
        watched = tuple(m.nodes[f"wl{row}_{m.bits[0]}"] for row in (0, m.rows - 1))
    elif name == "wd_in":
        watched = tuple(m.nodes[f"D{b}"] for b in m.bits)
    elif name == "w_mask_in":
        watched = tuple(m.nodes[f"WM{j}"] for j in m.masks)
    else:
        nets = {"we_in": ("ctl_wen",), "ce_in": (*ACCESS, "ctl_bank_clk", "off"), PICKED: (*ACCESS, "off")}[name]
        watched = tuple(gate(m.hidden[n]) for n in nets if n in m.hidden)
    pins = m.inputs() | {PICKED: tuple(m.picked)}
    tested = dict(zip(pins[name], ((p,) for p in pins[name]))) if apart else {name: pins[name]}
    seen = dict(zip(tested, ((n,) for n in watched), strict=True)) if apart else {name: watched}

    logic = [d for d in m.network.devices if d.name in m.logic]
    lines = {*wordline, *(n for line in mux for n in line)}
    needed = extracted.cone(logic, m.of, {m.of[n] for n in (*watched, *lines)})
    devices = [d for d in logic if {m.of[d.d], m.of[d.s]} & needed]
    connected = {m.of[n] for d in devices for n in (d.d, d.g, d.s)}
    high = {"ce_in", "addr_in"} if name == COLUMN else {"ce_in"}  # all address bits of the last row
    still = {p: m.picked.get(p, int(n in high)) for n, group in pins.items() if n != name for p in group}
    still = {p: value for p, value in still.items() if m.of[p] in connected}
    net = extracted.cut(m, devices, [*watched, *sorted(lines), *pins[name], "clk", *still], still)
    nodes = {n for d in net.devices for n in (d.d, d.g, d.s)}
    inverted = tuple(p for p, value in m.picked.items() if not value)
    back = frozenset(gate(m.hidden[n]) for n in ACCESS) if name in ("ce_in", PICKED) else frozenset()
    start = {n: v for n, v in m.start.items() if n in nodes}
    return Front(net, tested, seen, still, inverted, start, back, wordline, mux)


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
    lines = [*extracted.supplies(vdd), *f.network.spice(),
             *(f".ic v({n})={vdd * v:g}" for n, v in f.start.items()),
             extracted.source("clk", clock, vdd)]
    lines += [extracted.source(pin, [(0.0, value), (stop, value)], vdd) for pin, value in f.still.items()]
    for name, pins in f.pins.items():
        points = [(0.0, 0)]
        for i in range(count):
            edge, x, value = first + i * cycle, offsets[name][max(i - 1, 0) // 2], 1 - i % 2
            if setup is None:
                cycles.change(points, edge - x, value, ramp)
            else:
                cycles.change(points, edge - setup[name], value, ramp)
                cycles.change(points, edge + x, 1 - value, ramp)
                cycles.change(points, edge + cycle - setup[name] - ramp - WRONG, value, ramp)
        lines += [extracted.source(pin, [(t, 1 - v) for t, v in points] if pin in f.inverted else points, vdd)
                  for pin in pins]
    nodes = dict.fromkeys(n for line in (*(f.watched[name] for name in offsets), f.wordline, *f.mux) for n in line)
    w = extracted.transient(lines, {n: f"v({n})" for n in nodes}, stop, corner, temperature)

    def events(node: str, i: int) -> list[tuple[bool, float]]:
        edge = first + i * cycle
        span = edge - SETTLE, min(edge + cycle - SETTLE, stop)
        return sorted(((rising, t - edge) for rising in (True, False)
                       for t in w.crossings(node, vdd / 2, rising, *span)), key=lambda e: e[1])

    def same(node: str, i: int) -> bool:
        want, got = events(node, 2 - i % 2), events(node, i)
        if not want:  # it stays quiet, from one edge to the next. Shortly before the first it may still settle
            a, b = w.index(first + i * cycle), w.index(first + (i + 1) * cycle)
            piece = w.v[node][a:b]
            return not got and max(piece) - piece[0] < cycles.THRESHOLD > piece[0] - min(piece)
        fixed = len(want) - (node in f.back)
        return (len(want) == len(got) and all(a[0] == b[0] for a, b in zip(want, got))
                and all(abs(a[1] - b[1]) <= LATE for a, b in zip(want[:fixed], got)))

    def closes(wl: str, yb: str, i: int) -> float | None:
        """When the read mux closes after the wordline has opened, or None if it was not open in time."""
        edge = first + i * cycle
        opened = next(iter(w.crossings(wl, vdd / 2, True, edge, edge + cycle)), None)
        if opened is None or max(w.at(yb, t) for t in (opened - OPEN, opened)) > vdd / 2:
            return None
        return next((t - edge for t in w.crossings(yb, vdd / 2, True, opened, edge + cycle)), None)

    def column(i: int) -> bool:
        """Whether a read gets all of the signal of its column, and none of another. The read mux has to be open before
        the wordline, and until SENSE closes it. As in cycles.judge, no other mux may be on together with it."""
        picked = (len(f.mux) - 1) * (1 - i % 2)
        want, got = ([closes(*pair, k) for pair in zip(f.wordline, f.mux[picked])] for k in (2 - i % 2, i))
        if None in want:  # it is never open that early, because clk opens it
            return all(same(yb, i) for line in f.mux for yb in line)
        if None in got or any(abs(a - b) > EARLY for a, b in zip(want, got)):
            return False
        edge = first + i * cycle
        return all(vdd - min(w.v[yb][w.index(a):w.index(b) + 1]) < cycles.THRESHOLD
                   for k, line in enumerate(f.mux) if k != picked for yb in line
                   for a, b in w.active([*f.wordline], cycles.THRESHOLD, True) if edge < a < edge + cycle)

    for name in offsets:
        if not f.mux and not any(events(n, i) for n in f.watched[name] for i in (1, 2)):
            raise RuntimeError(f"nothing happens after {name}, so its times cannot be found")
    return {name: [all(all(same(n, i) for n in f.watched[name]) and (not f.mux or column(i))
                       for i in (2 * k + 1, 2 * k + 2)) for k in pairs] for name in offsets}


def _between(good: dict[str, float], bad: dict[str, float]) -> dict[str, list[float]]:
    """The next times to try for each input, from safe to risky, all the same distance from each other."""
    points = min(POINTS, math.ceil(max(good[n] - bad[n] for n in good) / STEP) - 1)
    return {n: [good[n] - (good[n] - bad[n]) * k / (points + 1) for k in range(1, points + 1)] for n in good}


def _around(good: float, bad: float, safe: float, least: float, guess: float, off: float) -> list[float] | None:
    """The same near a guess, until one time works and one does not. None if there is nothing left to guess."""
    if good == safe and bad == least:
        xs = [guess + off, guess - off]
    elif good == safe:
        xs = [bad + 10 * off, bad + 3 * off]
    elif bad == least:
        xs = [good - 3 * off, good - 10 * off]
    else:
        return None
    return xs if bad < xs[1] and xs[0] < good else None


def search(m: Model, name: str, setup: dict[str, float] | None, corner: str, vdd: float, temperature: float,
           clk_slew: float, slew: float, cycle: float, apart: bool = False,
           guess: tuple[float, float] | None = None) -> dict[str, float]:
    """{name: ps}, the setup time of an input, or the hold time that it needs together with `setup`; with `apart` for
    each of its pins. It is the worse of a rising and a falling input, and up to STEP too long. Slews are 10 to 90 %,
    and `cycle` has to be long enough for an access after a slow edge. A `guess` as (ps, how far off it may be) makes
    this faster and does not change what is accepted."""
    f, reach, kind = front(m, name, apart), max(clk_slew, slew), "hold" if setup else "setup"
    names = tuple(f.pins)
    safe, least = 100 + 0.7 * reach, dict.fromkeys(names, -50 - 0.6 * reach)
    if setup:
        least = {n: max(x, -setup[n]) for n, x in least.items()}  # there an input would never be right
    good, bad = dict.fromkeys(names, safe), dict(least)
    while max(good[n] - bad[n] for n in names) > STEP:
        tried = _around(good[name], bad[name], safe, least[name], *guess) if guess else None
        tried = {name: tried} if tried else _between(good, bad)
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
