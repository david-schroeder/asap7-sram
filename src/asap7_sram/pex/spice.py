"""ngspice netlists from an extraction."""
from collections import defaultdict
from dataclasses import dataclass

from .extract import GROUND, Extraction


def subckt(e: Extraction, name: str | None = None, pins: list[str] | None = None) -> str:
    """The extracted layout with its transistors. A transistor keeps the number it has in the LVS netlist
    (M12 is $12 there), a node starts with the name of its net. Without labels for them, bulks go to VDD and
    VSS, which must then be pins."""
    pins = e.pins if pins is None else pins
    lines = [f".subckt {name or e.name} {' '.join(pins)}"]
    lines += [f"N{m.name} {m.d} {m.g} {m.s} {'VSS' if m.model[0] == 'n' else 'VDD'} 0 {m.model} l=20n nfin={m.nfin}"
              for m in e.devices]
    lines += [f"R{i} {a} {b} {r:.5g}" for i, (a, b, r, _) in enumerate(e.resistors)]
    lines += [f"C{i} {a} {b} {c:.5g}f" for i, ((a, b), c) in enumerate(e.caps.items()) if abs(c) > 1e-7]
    return "\n".join([*lines, f".ends {name or e.name}"])


@dataclass(frozen=True)
class Line:
    """A long wire that repeats every cell, such as a bitline or wordline."""
    net: str
    ohm: float  # along the wire, per cell
    caps: dict[str, float]  # fF per cell to each kind of net
    end_caps: dict[str, float]  # fF of the rest: both ends together

    @property
    def fF(self) -> float:
        return sum(self.caps.values())

    def spice(self, name: str, a: str, b: str, cells: float, others: dict[str, str] | None = None,
              pieces: int = 8) -> str:
        """The wire over `cells` cells as `pieces` pi sections from node a to node b. `others` says which node
        each kind of net is; what it does not name counts as substrate. Transistors are not included."""
        others = others or {}
        load: dict[str, float] = defaultdict(float)
        for kind, c in self.caps.items():
            load[others.get(kind, GROUND)] += c * cells / pieces
        nodes = [a, *(f"{name}_{i}" for i in range(1, pieces)), b]
        ohm = self.ohm * cells / pieces
        out = [f"R{name}_{i} {p} {q} {ohm:.5g}" for i, (p, q) in enumerate(zip(nodes, nodes[1:]))]
        for k, (to, c) in enumerate(load.items()):
            out += [f"C{name}_{i}_{k} {n} {to} {c * (0.5 if n in (a, b) else 1):.5g}f" for i, n in enumerate(nodes)]
        return "\n".join(out)


def _by_kind(e: Extraction, net: str) -> dict[str, float]:
    """Couplings with rows and columns taken out of the names: BL3 is BL, unnamed cell nets are Q."""
    out: dict[str, float] = defaultdict(float)
    for other, c in e.couplings(net).items():
        named = other in e.pins
        out[other.rstrip("0123456789") or GROUND if named else GROUND if other == GROUND else "Q"] += c
    return out


def repeat(net: str, small: Extraction, large: Extraction, cells: int, ohm: float) -> Line:
    """The part of `net` that grows with the array: `large` has `cells` cells more along the wire than
    `small`, and is the same otherwise. `ohm` is the wire's resistance per cell."""
    a, b = _by_kind(small, net), _by_kind(large, net)
    caps = {k: (b[k] - a[k]) / cells for k in sorted(set(a) | set(b))}
    return Line(net, ohm, caps, {k: a[k] for k in a})
