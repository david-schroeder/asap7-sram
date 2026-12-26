"""Make an extracted network small enough to simulate, with the same delays.

  * Fingers of one transistor, those with the same three nets, become one. Their terminals are joined, so the
    resistances to them end up in parallel.
  * A node without a transistor goes if it is fast: its capacitance over its conductance is below `tau`. Its
    neighbours are then joined directly, and share its capacitance in proportion to their conductance (TICER,
    Sheehan 1999). That keeps the resistance between all other nodes, the total capacitance, and the Elmore delays.
    The fastest goes first, which makes its neighbours slower, so long wires stay divided into even pieces.
  * Capacitors below `small` go to ground at both ends.
"""
import heapq
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field, replace

from .extract import GROUND, Device

DEGREE = 5  # nodes with more neighbours stay, because removing them adds more resistors than it saves


@dataclass
class Network:
    """Transistors, conductances and capacitances between nodes. Resistors run in both directions, and `fixed`
    nodes are ideal voltages, which never go."""
    devices: list[Device]
    g: dict[str, dict[str, float]] = field(default_factory=lambda: defaultdict(dict))  # 1/ohm
    c: dict[str, dict[str, float]] = field(default_factory=lambda: defaultdict(dict))  # fF
    fixed: frozenset[str] = frozenset({GROUND})

    def resistor(self, a: str, b: str, ohm: float) -> None:
        _add(self.g, a, b, 1 / ohm)

    def cap(self, a: str, b: str, fF: float) -> None:
        _add(self.c, a, b, fF)

    def total(self) -> float:
        """fF of all capacitors."""
        return sum(sum(near.values()) for near in self.c.values()) / 2

    def spice(self) -> list[str]:
        out = [f"N{d.name} {d.d} {d.g} {d.s} {{}} 0 {d.model} l=20n nfin={d.nfin}".format(
            "vdd" if d.model[0] == "p" else GROUND) for d in self.devices]
        for kind, table in (("R", self.g), ("C", self.c)):
            pairs = [(a, b, v) for a, near in table.items() for b, v in near.items() if a < b]
            out += [f"{kind}{i} {a} {b} {1 / v:.5g}" if kind == "R" else f"{kind}{i} {a} {b} {v:.5g}f"
                    for i, (a, b, v) in enumerate(pairs)]
        return out


def _add(table, a: str, b: str, value: float) -> None:
    if a != b:
        table[a][b] = table[b][a] = table[a].get(b, 0.0) + value


def join(net: Network, same: dict[str, str]) -> Network:
    """Replace every node by its representative."""
    def name(n: str) -> str:
        while n in same:
            n = same[n]
        return n

    out = Network([replace(d, d=name(d.d), g=name(d.g), s=name(d.s)) for d in net.devices], fixed=net.fixed)
    for old, new in ((net.g, out.g), (net.c, out.c)):
        for a, near in old.items():
            for b, v in near.items():
                if a < b:
                    _add(new, name(a), name(b), v)
    return out


def merge_fingers(net: Network, of: dict[str, str]) -> Network:
    """`of` has the net of every node. Fixed nodes are never joined to others."""
    groups = defaultdict(list)
    for dev in net.devices:
        ends = sorted((dev.d, dev.s), key=lambda n: (of.get(n, n), n))
        groups[dev.model, of.get(dev.g, dev.g), *(of.get(n, n) for n in ends)].append((dev, dev.g, *ends))
    same: dict[str, str] = {}
    devices = []

    def find(n: str) -> str:
        while n in same:
            n = same[n]
        return n

    for (*_, a, b), fingers in groups.items():
        first, *nodes = fingers[0]
        if a != b:  # with both ends on one net the order says nothing
            for _, *others in fingers[1:]:
                for x, y in zip(nodes, others):
                    x, y = find(x), find(y)
                    if x != y and x not in net.fixed and y not in net.fixed:
                        same[y] = x
        for dev, g, d, s in fingers:
            devices.append(replace(dev, d=d, g=g, s=s))
    joined = join(replace(net, devices=devices), same)
    merged: dict[tuple, Device] = {}
    for dev in joined.devices:
        key = dev.model, dev.g, dev.d, dev.s
        merged[key] = replace(merged[key], nfin=merged[key].nfin + dev.nfin) if key in merged else dev
    joined.devices = list(merged.values())
    return joined


def eliminate(net: Network, tau: float, keep: Iterable[str] = ()) -> None:
    """Remove fast nodes in place, the fastest first. `tau` is in ps."""
    stay = {n for d in net.devices for n in (d.d, d.g, d.s)} | set(keep) | net.fixed

    def delay(n: str) -> float:  # ps; fF ohm is 1e-3 ps
        return sum(net.c.get(n, {}).values()) / sum(net.g[n].values()) / 1000

    queue = [(delay(n), n) for n, near in net.g.items() if n not in stay and near]
    heapq.heapify(queue)
    while queue:
        before, n = heapq.heappop(queue)
        near = net.g.get(n)
        if before > tau:
            break
        if not near or len(near) > DEGREE or delay(n) != before:  # gone, or in the queue again with its new delay
            continue
        near, caps, total = dict(near), dict(net.c.get(n, {})), sum(near.values())
        for table in (net.g, net.c):
            for m in table.pop(n, {}):
                table[m].pop(n, None)
        nodes = list(near)
        for i, a in enumerate(nodes):
            for b in nodes[i + 1:]:
                _add(net.g, a, b, near[a] * near[b] / total)
            for b, fF in caps.items():
                _add(net.c, a, b, near[a] / total * fF)
        for a in {*nodes, *caps} - stay:
            if net.g.get(a):
                heapq.heappush(queue, (delay(a), a))


def drop_small_caps(net: Network, small: float) -> None:
    for a in list(net.c):
        for b, fF in list(net.c[a].items()):
            if fF < small and GROUND not in (a, b) and a < b:
                del net.c[a][b], net.c[b][a]
                for n in (a, b):
                    if n not in net.fixed:
                        _add(net.c, n, GROUND, fF)


def reduce(net: Network, of: dict[str, str], tau: float = 0.2, small: float = 5e-3,
           keep: Iterable[str] = ()) -> Network:
    net = merge_fingers(net, of)
    eliminate(net, tau, keep)
    drop_small_caps(net, small)
    return net
