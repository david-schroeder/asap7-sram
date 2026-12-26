"""Device extraction and netlist comparison for ASAP7, on klayout's Python API.

With bulk=True devices have four terminals, and wells and substrate must reach the right supply
through taps. Standard cells and bare bitcell tiles have no taps, so they are compared with three.
Either way NMOS is only recognised outside WELL under NSELECT, and PMOS inside WELL under PSELECT.
"""
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import klayout.db as kdb

from .. import tech

VTS = ("sram", "rvt", "lvt", "slvt")
MODELS = [f"{t}mos_{vt}" for t in "np" for vt in VTS]


@dataclass(frozen=True)
class Mos:
    model: str
    d: str
    g: str
    s: str
    nfin: int


@dataclass
class Result:
    match: bool
    layout: kdb.Netlist
    reference: kdb.Netlist
    log: list[str]


class _Log(kdb.GenericNetlistCompareLogger):
    def __init__(self):
        super().__init__()
        self.lines: list[str] = []

    def net_mismatch(self, a, b, msg=""):
        self.lines.append(f"net: layout {a and a.expanded_name()} / reference {b and b.expanded_name()} {msg}")

    def device_mismatch(self, a, b, msg=""):
        self.lines.append(f"device: layout {a and a.expanded_name()} / reference {b and b.expanded_name()} {msg}")

    def device_match_with_different_parameters(self, a, b):
        self.lines.append(f"device size: layout W={a.parameter('W'):.3f} / reference W={b.parameter('W'):.3f}")

    def device_match_with_different_device_classes(self, a, b):
        self.lines.append(f"device type: layout {a.device_class().name} / reference {b.device_class().name}")


def flat_copy(layout: kdb.Layout, top: kdb.Cell) -> tuple[kdb.Layout, kdb.Cell]:
    """Flattened copy that keeps only the labels drawn in `top` itself. A label inside a leaf
    cell names that cell's net, not one net of the block."""
    work = kdb.Layout()
    work.dbu = layout.dbu
    cell = work.create_cell(top.name)
    cell.copy_tree(top)
    for child in cell.called_cells():
        for li in work.layer_indexes():
            shapes = work.cell(child).shapes(li)
            for text in [s for s in shapes.each(kdb.Shapes.STexts)]:
                shapes.erase(text)
    cell.flatten(-1, True)
    return work, cell


def extract(layout: kdb.Layout, top: kdb.Cell, join: Iterable[str] = (),
            bulk: bool = False) -> kdb.Netlist:
    """Flat extraction. Nets labelled with a name in `join` count as connected; use that only for
    supplies that a later level straps together."""
    layout, top = flat_copy(layout, top)
    l2n = kdb.LayoutToNetlist(kdb.RecursiveShapeIterator(layout, top, []))
    lay = {n: l2n.make_layer(layout.layer(*ld), n) for n, ld in tech.LAYERS.items()}
    text = {}
    for m in ("m1", "m2", "m3", "m4"):
        gds = tech.LAYERS[m][0]
        # our own labels sit on the label datatype, the standard cells' on the pin datatype
        text[m] = [l2n.make_text_layer(layout.layer(gds, dt), f"{m}_text{dt}")
                   for dt in (tech.LABEL_DATATYPE, 251)]

    gate = lay["gate"] - lay["gcut"]
    l2n.register(gate, "gate_net")
    nact = (lay["active"] & lay["nselect"]) - lay["well"]
    pact = lay["active"] & lay["pselect"] & lay["well"]
    vt = {"sram": lay["sramvt"], "lvt": lay["lvt"], "slvt": lay["slvt"]}
    marked = lay["sramvt"] + lay["lvt"] + lay["slvt"]

    ntap = lay["active"] & lay["nselect"] & lay["well"]
    ptap = (lay["active"] & lay["pselect"]) - lay["well"]
    substrate = lay["boundary"] - lay["well"]
    for region, name in ((ntap, "ntap"), (ptap, "ptap"), (substrate, "substrate")):
        l2n.register(region, name)

    sds = []
    for t, act in (("n", nact), ("p", pact)):
        # Only real channels split the diffusion; a cut gate leaves nothing over the fin.
        sd = act - gate
        l2n.register(sd, f"{t}sd")
        sds.append(sd)
        for name in VTS:
            chan = act & gate
            chan = chan - marked if name == "rvt" else chan & vt[name]
            layers = {"SD": sd, "G": chan, "P": gate}
            if bulk:
                layers["W"] = substrate if t == "n" else lay["well"]
            extractor = kdb.DeviceExtractorMOS4Transistor if bulk else kdb.DeviceExtractorMOS3Transistor
            l2n.extract_devices(extractor(f"{t}mos_{name}"), layers)

    for layer in [*sds, gate, *(lay[n] for n in ("sdt", "lisd", "lig", "v0", "m1", "v1", "m2", "v2", "m3", "v3", "m4"))]:
        l2n.connect(layer)
    pairs = [(sd, lay["sdt"]) for sd in sds]
    if bulk:
        for layer in (lay["well"], substrate, ntap, ptap):
            l2n.connect(layer)
        pairs += [(ntap, lay["sdt"]), (ptap, lay["sdt"]), (ntap, lay["well"])]
        l2n.connect_global(substrate, "SUBSTRATE")
        l2n.connect_global(ptap, "SUBSTRATE")
    pairs += [(lay[a], lay[b]) for a, b in (
        ("sdt", "lisd"), ("lisd", "lig"), ("lisd", "v0"), ("lig", "v0"), ("v0", "m1"),
        ("m1", "v1"), ("v1", "m2"), ("m2", "v2"), ("v2", "m3"),
        ("m3", "v3"), ("v3", "m4"))]
    pairs.append((gate, lay["lig"]))
    pairs += [(lay[m], t) for m, ts in text.items() for t in ts]
    for a, b in pairs:
        l2n.connect(a, b)
    for name in join:
        l2n.join_net_names(name)
    l2n.extract_netlist()
    return l2n.netlist().dup()


def check(layout: kdb.Layout, top: kdb.Cell, devices: Iterable[Mos], pins: Iterable[str]) -> Result:
    """Full LVS of a finished block: metal alone first, then with wells and substrate. In the second
    comparison supply rails also count as joined if only the substrate or a well connects them."""
    devices, pins = list(devices), list(pins)
    for bulk in (False, True):
        res = None  # frees the netlists of the first comparison, which are hundreds of MB for a large macro
        res = compare(extract(layout, top, bulk=bulk), reference(top.name, devices, pins, bulk=bulk))
        if not res.match:
            res.log.insert(0, "with wells and substrate:" if bulk else "metal alone:")
            break
    return res


def reference(name: str, devices: Iterable[Mos], pins: Iterable[str], bulk: bool = False) -> kdb.Netlist:
    nl = kdb.Netlist()
    classes = {}
    for model in MODELS:
        classes[model] = kdb.DeviceClassMOS4Transistor() if bulk else kdb.DeviceClassMOS3Transistor()
        classes[model].name = model
        nl.add(classes[model])
    ckt = kdb.Circuit()
    ckt.name = name
    nl.add(ckt)
    nets: dict[str, kdb.Net] = {}

    def net(n):
        if n not in nets:
            nets[n] = ckt.create_net(n)
        return nets[n]

    for i, m in enumerate(devices):
        dev = ckt.create_device(classes[m.model], f"M{i}")
        terminals = [("D", m.d), ("G", m.g), ("S", m.s)]
        if bulk:
            terminals.append(("B", "VSS" if m.model.startswith("n") else "VDD"))
        for term, n in terminals:
            dev.connect_terminal(term, net(n))
        dev.set_parameter("L", tech.GATE_W / 1000)
        dev.set_parameter("W", m.nfin * tech.FIN_PITCH / 1000)
    for p in pins:
        ckt.connect_pin(ckt.create_pin(p), net(p))
    return nl


def read_cdl(path: Path) -> dict[str, tuple[list[Mos], list[str]]]:
    """Subcircuits of a flat transistor-level CDL file as name -> (devices, pins)."""
    cells: dict[str, tuple[list[Mos], list[str]]] = {}
    current = None
    for line in re.sub(r"\n\+", " ", path.read_text()).splitlines():
        tok = line.split()
        if not tok or tok[0].startswith("*"):
            continue
        if tok[0].upper() == ".SUBCKT":
            current = cells.setdefault(tok[1], ([], tok[2:]))
        elif tok[0].upper() == ".ENDS":
            current = None
        elif current is not None and tok[0].upper().startswith("M"):
            nfin = next(int(t.split("=")[1]) for t in tok if t.startswith("nfin="))
            current[0].append(Mos(tok[5], tok[1], tok[2], tok[3], nfin))
    return cells


def _merge_folded_stacks(ckt: kdb.Circuit, pins: set[str]) -> None:
    """Join internal nets that must sit at the same voltage because they connect to the same
    gates and nets through equally proportioned devices. A wide series stack drawn as several
    legs then compares equal to the single stack in the netlist.

    Nets named in `pins` are not internal, even if they drive no gate. In a netlist from a layout
    only their names tell. Without that, an output cut off from half of its transistors would match."""
    def signature(net):
        if net.pin_count() or net.subcircuit_pin_count() or not pins.isdisjoint(net.name.split(",")):
            return None
        parts: dict[tuple, float] = {}
        for ref in net.each_terminal():
            dev, term = ref.device(), ref.terminal_def().name
            if term == "G":
                return None
            other = dev.net_for_terminal("S" if term == "D" else "D")
            if other is None or other.cluster_id == net.cluster_id and other.name == net.name:
                return None
            key = (dev.device_class().name, dev.net_for_terminal("G").expanded_name(),
                   other.expanded_name(), round(dev.parameter("L"), 6))
            parts[key] = parts.get(key, 0) + dev.parameter("W")
        if len(parts) < 2:
            return None
        total = sum(parts.values())
        return tuple(sorted((k, round(w / total, 4)) for k, w in parts.items()))

    while True:
        ckt.combine_devices()
        same: dict[tuple, list[kdb.Net]] = {}
        for net in ckt.each_net():
            sig = signature(net)
            if sig is not None:
                same.setdefault(sig, []).append(net)
        same = {sig: nets for sig, nets in same.items() if len(nets) > 1}
        # All at once, because a large macro has thousands of them. Joining some can make others equal
        for first, *others in same.values():
            for net in others:
                ckt.join_nets(first, net)
        if not same:
            return


def compare(layout_nl: kdb.Netlist, ref: kdb.Netlist, pins: bool = True) -> Result:
    """With pins=True every pin of the reference must be the net labelled with that name."""
    if not any(next(ckt.each_device(), None) for ckt in layout_nl.each_circuit()):
        return Result(False, layout_nl, ref, ["no devices found in the layout"])
    a, b = layout_nl.dup(), ref.dup()
    outside = {pin.name() for ckt in ref.each_circuit() for pin in ckt.each_pin()}
    for nl in (a, b):
        nl.combine_devices()
        nl.purge()
        for ckt in nl.each_circuit():
            _merge_folded_stacks(ckt, outside)
        nl.purge()
    ca, cb = (nl.circuit_by_name(next(iter(nl.each_circuit_top_down())).name) for nl in (a, b))
    log = _Log()
    cmp = kdb.NetlistComparer(log)
    cmp.max_depth = 50
    cmp.max_branch_complexity = 500
    for model in MODELS:
        da, db = a.device_class_by_name(model), b.device_class_by_name(model)
        if da and db:
            da.equal_parameters = (kdb.EqualDeviceParameters(da.parameter_id("W"), 0.0005, 0)
                                   + kdb.EqualDeviceParameters(da.parameter_id("L"), 0.0005, 0))
            cmp.same_device_classes(da, db)
    cmp.same_circuits(ca, cb)
    # Without this a layout with BL and BLB swapped would match, because the circuit is symmetric.
    named = {n: net for net in ca.each_net() for n in net.name.split(",") if n}
    missing = []
    for pin in cb.each_pin():
        net = cb.net_for_pin(pin.id())
        if not pins:
            break
        if pin.name() in named:
            cmp.same_nets(ca, cb, named[pin.name()], net, True)
        elif net is not None:
            missing.append(pin.name())
    ok = cmp.compare(a, b) and not missing
    log.lines += [f"pin: no net in the layout is labelled {n}" for n in missing]
    return Result(ok, a, b, log.lines)
