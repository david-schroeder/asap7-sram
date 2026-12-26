"""Models of a macro of several arrays, see macro_layout/assembly.py, to simulate one array at a time with extracted.py.

A model has everything that one array sees from the pins of the macro:
  * That array, from the extraction of its block. Arrays of the same block share the extraction.
  * The wires that the top cell of the macro adds, extracted together with all metal of the blocks near them. What they
    share with other nets goes to ground.
  * All other arrays as loads on these wires: their part of each net up to the gates, and these gates.
  * With banks, the gates in the last bank that put the lines of all banks together, in the array of the same row. The
    lines of banks that are not addressed are at the supply.

Not in a model: the capacitance that a block's own nets have to wires of the macro that cross the block. Compared with
simulations of whole macros, of two arrays and of two banks with 16 x 8 cells each, delays are the same within 0.3 %,
setup and hold within 2.7 ps, and output slews, capacitance, energy and leakage within 3 %. For 16 arrays with 16 x 4
cells each, in two channels, delays are the same within 0.2 %, and so are the transistors on every input.
"""
import pickle
from collections import Counter
from dataclasses import dataclass, field, replace

import klayout.db as kdb

from .. import pex, tech
from ..geom import dbu
from ..macro_layout import MacroLayout
from ..macro_layout.assembly import Assembly, Placed
from ..macro_layout.floorplan import CROSSING
from ..pex.extract import GROUND, METALS, SUPPLIES
from ..pex.reduce import Network, eliminate, join
from . import extracted
from .extracted import IDEAL, TAU, VDD, Model

NEAR = 300.0  # nm around the wires of the macro in which the blocks' metal counts


@dataclass(frozen=True)
class Channel:
    """The wires of the top cell. Nodes at the pins of the macro have their names, and those at the pins of a block the
    name of the pin after the prefix of the array."""
    network: Network
    of: dict[str, str]  # node -> net of the macro
    direct: dict[str, str]  # pins of blocks without a wire -> the pin of the macro in the same place


@dataclass(frozen=True)
class Block:
    """Equal arrays of a macro: of those with bits the one that gets clk first and the one that gets it last, and how
    many there are."""
    near: Model
    far: Model
    count: int = 1
    share: float = 1.0  # of all accesses that go to them, less than 1 with banks
    registers: dict[str, int] = field(default_factory=dict)  # how many of a bank each shared bit of w_mask_in has

    @property
    def places(self) -> tuple[Model, ...]:
        return (self.near,) if self.near is self.far else (self.near, self.far)


def blocks(built: MacroLayout | Assembly, layout: kdb.Layout, level: str = "nominal") -> list[Block]:
    """Everything that is different in a macro."""
    if isinstance(built, MacroLayout):
        m = _checked(extracted.model(built, layout, level=level), built.cell.name)
        return [Block(m, m)]
    kinds: dict[int, list[Placed]] = {}  # by the number of the cell, the first to get clk first
    for a in sorted(built.arrays, key=built.to_clk):
        kinds.setdefault(a.block.cell.cell_index(), []).append(a)
    alone = {}
    for i, same in kinds.items():
        # Only as a copy, or its parts would keep most of the memory that the extraction took from being used again
        copy = pickle.dumps(extracted.model(same[0].block, layout, level=level))
        alone[i] = pickle.loads(copy)
    wires = channel(built, layout, level)
    shared = Counter(f"w_mask_in[{j}]" for a in built.arrays for j in a.masks)
    registers = {net: count // built.banks for net, count in shared.items()}
    out = []
    for same in kinds.values():
        used = [a for a in same if any(bit is not None for bit in a.bits)]  # all bits of an array can be spare
        near = model(built, wires, alone, used[0])
        far = model(built, wires, alone, used[-1]) if len(used) > 1 else near
        out.append(Block(near, far, len(same), 1 / built.banks, registers))
    return out


def model(built: Assembly, wires: Channel, alone: dict[int, Model], chosen: Placed) -> Model:
    """The macro with one array in full. `alone` has the models of all blocks, by the numbers of their cells. Bits are
    numbered as in this array."""
    whole, quiet = Network([], fixed=IDEAL), set()
    of = {**wires.of, **{n: n for n in IDEAL}}
    for a in built.arrays:
        m = alone[a.block.cell.cell_index()]
        pins = [n for n in a.block.pins if a.prefix + n in wires.of]
        gates, last = [], a.bank and a.bank.last and a.row == chosen.row  # then the outputs of `chosen` are here
        if last:
            pins += [n for n in a.block.pins if n.startswith("rd_out") and n not in pins]
            lines = {k: {f"line{k}[{b}]" for b in range(a.block.bits)} for k in range(a.bank.index)}
            lines[a.bank.index] = {net for name, net in m.hidden.items() if "_line" in name}
            quiet |= {a.net(net) for k, group in lines.items() if k != chosen.bank.index for net in group}
            outputs = extracted.cone(m.network.devices, m.of, {f"rd_out[{b}]" for b in range(a.block.bits)},
                                     set().union(*lines.values()))
            gates = [d for d in m.network.devices if {m.of[d.d], m.of[d.s]} & outputs]
        _add(whole, m.network if a is chosen else extracted.cut(m, gates, pins), a.prefix)
        of |= {a.prefix + n: a.net(net) for n, net in m.of.items() if n not in IDEAL}
        if a is chosen or last:
            of |= {n: n for n in wires.direct.values() if n not in IDEAL}
            whole = join(whole, {n: to for n, to in wires.direct.items() if n.startswith(a.prefix)})
    _add(whole, wires.network, "")

    m = alone[chosen.block.cell.cell_index()]
    bits = tuple(i for i, bit in enumerate(chosen.bits) if bit is not None)
    pins = {f"{x}{b}": chosen.net(f"{name}[{b}]") for x, name in (("wd", "wd_in"), ("rd", "rd_out")) for b in bits}
    pins |= {f"mask{j}": chosen.net(f"w_mask_in[{j}]") for j in replace(m, bits=bits).masks}
    # A register without bits has the mask bit of others. If those are not in this array, nobody changes it
    still = dict.fromkeys(quiet, VDD) | {net: GROUND for j in range(len(chosen.masks))
                                         if (net := chosen.net(f"w_mask_in[{j}]")) not in pins.values()}
    whole = join(whole, {n: still[of[n]] for n in {*whole.g, *whole.c} if of[n] in still})

    first = (m.words - 1).bit_length()  # address bit that picks the bank
    picked = {f"addr_in[{first + i}]": chosen.bank.index >> i & 1 for i in range(chosen.bank.address_bits)
              } if chosen.bank else {}

    def own(names: dict[str, str]) -> dict[str, str]:
        return {k: _named(chosen.prefix, n) for k, n in names.items()}

    m = replace(m, network=whole, bits=bits, nodes=own(m.nodes) | pins, amps={b: own(m.amps[b]) for b in bits},
                start={_named(chosen.prefix, n): v for n, v in m.start.items()}, of=of,
                hidden={k: chosen.net(n) for k, n in m.hidden.items()},
                logic=frozenset(chosen.prefix + n for n in m.logic), picked=picked)
    return _checked(m, f"{chosen.prefix[:-1]} of {built.cell.name}")


def _checked(m: Model, about: str) -> Model:
    """The model, if all inputs of its gates and all outputs have something that drives them. Otherwise there would be
    results, but of another circuit than the macro. Transistors that only are loads need no driver."""
    ends = [(m.of[d.g], {m.of[d.d], m.of[d.s]}) for d in m.network.devices]
    driven = {"clk", *m.picked, *IDEAL, *(p for group in m.pins().values() for p in group)}.union(*(x for _, x in ends))
    wanted = {gate for gate, others in ends if not others <= IDEAL} | {m.of[m.nodes[f"rd{b}"]] for b in m.bits}
    if loose := sorted(wanted - driven):
        raise RuntimeError(f"nothing drives {', '.join(loose)} in the model of {about}")
    return m


def _named(prefix: str, node: str) -> str:
    return node if node in IDEAL else prefix + node


def _add(whole: Network, part: Network, prefix: str) -> None:
    """Put a part into the macro, with a prefix before the names of its nodes and transistors."""
    whole.devices += [replace(d, name=prefix + d.name, d=_named(prefix, d.d), g=_named(prefix, d.g),
                              s=_named(prefix, d.s)) for d in part.devices]
    for table, put in ((part.g, lambda a, b, x: whole.resistor(a, b, 1 / x)), (part.c, whole.cap)):
        for a, near in table.items():
            for b, x in near.items():
                if a < b:
                    put(_named(prefix, a), _named(prefix, b), x)


def channel(built: Assembly, layout: kdb.Layout, level: str = "nominal") -> Channel:
    top, work = built.cell, kdb.Layout()
    work.dbu = layout.dbu
    out = work.create_cell("channel")
    own = {m: kdb.Region(top.shapes(layout.layer(*tech.LAYERS[m]))) for m in ("m3", "v3", "m4")}
    straps = kdb.Region([_box(r) for net in SUPPLIES for r in built.pins[net]])
    near = (own["m3"] + (own["m4"] - straps)).sized(dbu(NEAR)).merged()

    pins = {net: (built.pins[net][0], "m4", net) for net in built.pins if net not in SUPPLIES}
    direct, labels = {}, {}
    for a in built.arrays:
        for name in (n for n in a.block.pins if n not in SUPPLIES):
            crossing = name.startswith((*CROSSING, "line")) and not (name.startswith("w_mask") and a.block.mask != 1)
            metal = "m4" if crossing else "m3"
            pins[a.prefix + name] = a.rect(a.block.pins[name][0]), metal, a.net(name)
    for name, (rect, metal, _) in pins.items():  # wires can run across a pin of an array. What is on it belongs to that
        if name not in built.pins:
            own[metal] -= kdb.Region(_box(rect))
    more = {}  # further pieces of wire that end at a pin -> that pin
    for name, (rect, metal, net) in pins.items():
        touching = (own[metal] & kdb.Region(_box(rect).enlarged(1, 1))).merged()
        if net == "VSS":  # the input of a spare bit
            direct[name] = GROUND
        elif touching.is_empty():
            if name != net:
                direct[name] = net
        for i, piece in enumerate(touching.each() if net != "VSS" else ()):
            text, at = f"{name}~{i}" if i else name, piece.bbox().center()
            labels[text] = net
            more |= {text: name} if i else {}
            label = work.layer(tech.LAYERS[metal][0], tech.LABEL_DATATYPE)
            out.shapes(label).insert(kdb.Text(text, kdb.Trans(kdb.Vector(at.x, at.y))))
    if lost := [n for n in pins if n in built.pins and n not in labels and n not in direct.values()]:
        raise RuntimeError(f"no wires found at {', '.join(sorted(lost))}")

    ends = {m: kdb.Region([_box(rect).enlarged(1, 1) for rect, metal, _ in pins.values() if metal == m])
            for m in ("m3", "m4")}
    for metal in METALS:
        shapes = kdb.RecursiveShapeIterator(layout, top, layout.layer(*tech.LAYERS[metal]), near.bbox(), True)
        shapes.min_depth = 1
        around = kdb.Region(shapes) & near
        if metal in ends:  # what continues the wires belongs to the blocks
            around = around.merged().not_interacting(ends[metal] & own[metal].sized(1))
        out.shapes(work.layer(*tech.LAYERS[metal])).insert(around + own.get(metal, kdb.Region()))
    out.shapes(work.layer(*tech.LAYERS["v3"])).insert(own["v3"])

    e = pex.extract(work, out, pex.process(level), contacts=False)
    net = Network([])
    for a, b, ohm, _ in e.resistors:
        if GROUND not in (e.net[a], e.net[b]):
            net.resistor(a, b, ohm)
    for (a, b), fF in e.caps.items():
        net.cap(*(n if e.net[n] != GROUND else GROUND for n in (a, b)), fF)
    if missing := labels.keys() - e.net.keys():
        raise RuntimeError(f"no wires found at {', '.join(sorted(missing))}")
    net = join(net, more)
    eliminate(net, TAU, labels.keys() - more.keys())
    return Channel(net, {n: labels[own_net] for n, own_net in e.net.items() if own_net != GROUND}, direct)


def _box(rect) -> kdb.Box:
    return kdb.Box(*map(dbu, rect))
