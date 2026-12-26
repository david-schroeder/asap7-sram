"""Extraction on structures with a known answer, against OpenRCX and xACT, and on damaged layouts."""
import re
import shutil
import subprocess
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import klayout.db as kdb
import pytest
from conftest import needs_pdk, needs_sim, without

from asap7_sram import array, config, control, geom, macro, pex
from asap7_sram.cells import BITCELLS, load_block
from asap7_sram.pex import process, spice, tables
from asap7_sram.pex.extract import GROUND
from asap7_sram.pex.process import EPS0, EPS_METAL, LEVELS, Z, per_um
from asap7_sram.pex.values import measure, values
from asap7_sram.pex.wires import LENGTHS, LENGTHS_64, LENGTHS_128
from asap7_sram.pex.wires import measure as measure_wires
from asap7_sram.sim import ngspice
from asap7_sram.verify import lvs

pytestmark = pytest.mark.skipif(not tables.available(), reason="rcx_patterns.rules not found, set ORFS")
CELL = BITCELLS["111"]
RAW = replace(process(), metal_cap=1.0)  # the tables as they are


def draw(rects, labels):
    """A cell from (layer, x0, y0, x1, y1) in nm and (layer, x, y, text)."""
    ly = geom.new_layout()
    c = geom.Canvas(ly, "drawn")
    for r in rects:
        c.rect(*r)
    for label in labels:
        c.label(*label)
    return ly, c.cell


def wires(ys, layer="m2", length=10000, width=18):
    return draw([(layer, 0, y - width / 2, length, y + width / 2) for y in ys],
                [(layer, 0, y, f"N{i}") for i, y in enumerate(ys)])


@pytest.fixture(scope="module")
def tile():
    ly = geom.new_layout()
    top = array.tile(ly, CELL, 4, 4)
    return ly, top, pex.extract(ly, top)


@pytest.fixture(scope="module")
def sense():
    ly = geom.new_layout()
    top = load_block("sense_amp").build(ly, 4)
    return ly, top, pex.extract(ly, top)


# --- known answers --------------------------------------------------------------------

def test_single_wire():
    e = pex.extract(*wires([0]), RAW)
    assert e.span("N0") == pytest.approx(10 * per_um(process().m123, 18))
    assert e.total("N0") == pytest.approx(10 * 2 * tables.side(2, 0, None, None)[1], rel=0.005)  # plus the ends


def test_via_chain():
    """M1, V1, M2, V2, M3 in a row: 100 nm of M1 from the label to V1, 100 nm of M2, and two vias."""
    ly, top = draw([("m1", 0, 0, 118, 18), ("v1", 100, 0, 118, 18), ("m2", 100, 0, 218, 18),
                    ("v2", 200, 0, 218, 18), ("m3", 200, 0, 318, 18)], [("m1", 9, 9, "A")])
    e = pex.extract(ly, top)
    p = process()
    assert e.span("A") == pytest.approx(0.2 * per_um(p.m123, 18) + 2 * p.via / 0.018 ** 2)


def test_plate_over_plate():
    """Large plates one on the other: mostly a plate capacitor, plus something for the edges."""
    ly, top = draw([("m1", 0, 0, 3000, 3000), ("m2", 0, 0, 3000, 3000)], [("m1", 9, 9, "A"), ("m2", 9, 9, "B")])
    c = pex.extract(ly, top, RAW).couplings("A")["B"]
    plate = EPS0 * EPS_METAL * 9 / ((Z["m2"][0] - Z["m1"][1]) / 1000)
    assert plate < c < 1.1 * plate


@pytest.mark.skipif(shutil.which("openroad") is None, reason="openroad not found")
@pytest.mark.parametrize("pitch", [36, 54, 72])
def test_parallel_wires_against_openrcx(pitch, tmp_path):
    """Coupling and ground of three parallel 10 um wires on M2."""
    pdk = tables.RULES.parent
    ys = [i * pitch for i in range(3)]
    pins = [f"- P{i}{e} + NET N{i} + DIRECTION INOUT + USE SIGNAL + LAYER M2 ( -9 -9 ) ( 9 9 ) + FIXED ( {x} {y} ) N ;"
            for i, y in enumerate(ys) for e, x in enumerate((0, 10000))]
    nets = [f"- N{i} ( PIN P{i}0 ) ( PIN P{i}1 ) + USE SIGNAL + ROUTED M2 ( 0 {y} 0 ) ( 10000 {y} 0 ) ;"
            for i, y in enumerate(ys)]
    (tmp_path / "w.def").write_text("\n".join([
        "VERSION 5.8 ;", 'DIVIDERCHAR "/" ;', 'BUSBITCHARS "[]" ;', "DESIGN w ;", "UNITS DISTANCE MICRONS 1000 ;",
        "DIEAREA ( -20000 -20000 ) ( 20000 20000 ) ;", f"PINS {len(pins)} ;", *pins, "END PINS",
        f"NETS {len(nets)} ;", *nets, "END NETS", "END DESIGN", ""]))
    (tmp_path / "w.tcl").write_text(
        f"read_lef {pdk}/lef/asap7_tech_1x_201209.lef\nread_def w.def\ndefine_process_corner -ext_model_index 0 X\n"
        f"extract_parasitics -ext_model_file {tables.RULES} -coupling_threshold 0\nwrite_spef w.spef\nexit\n")
    subprocess.run(["openroad", "-no_splash", "-exit", "w.tcl"], cwd=tmp_path, capture_output=True, timeout=60)
    spef = (tmp_path / "w.spef").read_text()
    ids = {name: n for n, name in re.findall(r"^\*(\d+) (N\d)$", spef, re.M)}
    e = pex.extract(*wires(ys), RAW)
    for net in ("N0", "N1"):
        total = float(re.search(rf"\*D_NET \*{ids[net]} (\S+)", spef)[1]) * 1000
        assert e.total(net) == pytest.approx(total, rel=0.01)


def test_floating_and_foreign_shapes_are_reported():
    ly, top = draw([("m1", 0, 0, 100, 18)], [])
    assert pex.extract(ly, top).nets() == []
    ly, top = wires([0])
    top.shapes(ly.layer(20, 0)).insert(kdb.Polygon([kdb.Point(0, 4000), kdb.Point(400, 4000), kdb.Point(0, 4400)]))
    with pytest.raises(ValueError, match="not made of rectangles"):
        pex.extract(ly, top)


# --- on cells -------------------------------------------------------------------------

def test_splitting_changes_nothing(tile):
    """Finer nodes move charge along the wires, but every coupling and resistance stays."""
    ly, top, coarse = tile
    fine = pex.extract(ly, top, step=20)
    assert len(fine.resistors) > 1.5 * len(coarse.resistors)
    for net in ("WL1", "BL1", "BLB2", "VDD"):
        assert fine.total(net) == pytest.approx(coarse.total(net))
        a, b = fine.couplings(net), coarse.couplings(net)
        assert all(a[k] == pytest.approx(b[k], abs=1e-9) for k in b)
    assert fine.span("WL1") == pytest.approx(coarse.span("WL1"))


def test_mirrored_nets_are_equal(tile):
    """The array maps onto itself when turned by 180 degrees, so these nets are the same."""
    _, _, e = tile
    for a, b in (("WL1", "WL2"), ("WL0", "WL3"), ("BL1", "BL2"), ("BLB0", "BLB3")):
        assert e.total(a) == pytest.approx(e.total(b), rel=1e-6)
    inner = [n for n in e.nets() if n not in e.pins]
    assert len(inner) == 2 * 16


def test_devices_match_lvs():
    """The extracted netlist, wires removed, is the circuit that was meant."""
    ly = geom.new_layout()
    top = macro.datapath(ly, CELL, 4, 4)
    e = pex.extract(ly, top)
    devices = [lvs.Mos(m.model, *(e.net[n] for n in (m.d, m.g, m.s)), m.nfin) for m in e.devices]
    want, pins = macro.reference(CELL, 4, 4)
    res = lvs.compare(lvs.reference(top.name, devices, pins), lvs.reference(top.name, want, pins))
    assert res.match, res.log[:20]
    netlist = lvs.extract(ly, top)
    numbers = {d.id() for c in netlist.each_circuit() for d in c.each_device()}
    assert {int(m.name[1:]) for m in e.devices} == numbers


def test_levels_are_ordered(tile):
    ly, top, nominal = tile
    low, high = (pex.extract(ly, top, process(x)) for x in ("low", "high"))
    for net in ("WL1", "BL1"):
        assert low.total(net) < nominal.total(net) < high.total(net)
        assert low.span(net) < nominal.span(net) <= high.span(net)
    with pytest.raises(ValueError):
        process(no_such_value="low")


def test_repeated_line(tile):
    ly, _, small = tile
    large = pex.extract(ly, array.tile(ly, CELL, 6, 4))
    line = spice.repeat("BL1", small, large, 2, 25.0)
    assert line.fF * 2 == pytest.approx(large.total("BL1") - small.total("BL1"))
    text = line.spice("BL", "a", "b", cells=64)
    ohm = sum(float(x.split()[3]) for x in text.splitlines() if x[0] == "R")
    fF = sum(float(x.split()[3][:-1]) for x in text.splitlines() if x[0] == "C")
    assert ohm == pytest.approx(64 * 25, rel=1e-3) and fF == pytest.approx(64 * line.fF, rel=1e-3)


def test_a_hidden_net_counts_as_substrate(tile):
    """Nets inside some of the cells. All others keep their capacitance, and see the substrate in place of these."""
    ly, top, full = tile
    hidden = set()

    def choose(devices):
        hidden.update(n for _, *nets in devices if "WL1" in nets for n in nets if n.startswith("x"))
        return hidden

    e = pex.extract(ly, top, hide=choose)
    assert len(hidden) >= 4 and set(e.nets()) == set(full.nets()) - hidden
    for net in e.nets():
        want = full.couplings(net)
        substrate = sum(want.pop(n, 0.0) for n in (GROUND, *hidden))
        got = e.couplings(net)
        assert got.pop(GROUND, 0.0) == pytest.approx(substrate, abs=1e-9) and got == pytest.approx(want), net


# --- damage ---------------------------------------------------------------------------

def test_a_notched_wordline(tile):
    """A wordline thinned from 18 to 14 nm over 100 nm: more resistance, and less coupling to the metal on
    that side. The untouched copy stays the same, and so does the next wordline."""
    ly, top, e = tile
    copy, notched = (pex.extract(*without(ly, top, "m1", *cut)) for cut in ((), ((153, 300, 157, 400),)))
    more = 0.1 * (per_um(process().m123, 14) - per_um(process().m123, 18))
    assert copy.span("WL1") == pytest.approx(e.span("WL1"))
    assert notched.span("WL1") == pytest.approx(e.span("WL1") + more, rel=0.01)
    assert copy.total("WL1") == pytest.approx(e.total("WL1"))
    assert 0.95 * e.total("WL1") < notched.total("WL1") < 0.9999 * e.total("WL1")
    assert notched.span("WL3") == pytest.approx(e.span("WL3"))


def test_half_a_via_costs_resistance(tile):
    """Halve the via between BL1 and the pass-gate of row 0."""
    ly, top, e = tile
    x, y = 108, 216 + 162
    half = without(ly, top, "v1", (x - 9, y - 9, x, y + 9))
    damaged = pex.extract(*half)
    copy = pex.extract(*without(ly, top, "v1"))

    def to_cell(e):
        m = min((m for m in e.devices if "BL1" in (e.net[m.d], e.net[m.s])), key=lambda m: m.x)
        return e.resistance("BL1", m.d if e.net[m.d] == "BL1" else m.s)

    assert to_cell(copy) == pytest.approx(to_cell(e))
    moved = 0.0045 * per_um(process().m123, 18)  # the middle of the via is 4.5 nm further away
    assert to_cell(damaged) - to_cell(e) == pytest.approx(process().via / 0.018 ** 2 + moved)


def test_a_missing_neighbour_lowers_coupling():
    three, two = pex.extract(*wires([0, 36, 72])), pex.extract(*wires([0, 36]))
    assert two.total("N1") < three.total("N1")
    assert two.couplings("N1")["N0"] == pytest.approx(three.couplings("N1")["N0"])


def test_a_different_net_is_noticed(tile, monkeypatch):
    """If LVS saw another connection than the extraction, it must not go unnoticed."""
    ly, top, _ = tile
    broken = without(ly, top, "v0", (45, -9, 63, 9))
    real = lvs.extract
    monkeypatch.setattr(lvs, "extract", lambda *a, **k: real(*broken, **k))
    with pytest.raises(RuntimeError, match="differs from the LVS"):
        pex.extract(ly, top)


# --- against xACT and in ngspice ------------------------------------------------------

def test_source_and_drain_on_either_side(monkeypatch):
    """LVS puts the source on either side. In a stack of transistors the inner nets are only known once the outer
    ones are, whichever transistor comes first and however it is turned."""
    ly = geom.new_layout()
    top = load_block("wl_driver").build(ly, 4, (2, 2))
    extractor = pex.extract.__globals__["_Extractor"]
    find = extractor._devices

    def nets(change):
        def devices(self):
            find(self)
            self.devices = change(self.devices)
        monkeypatch.setattr(extractor, "_devices", devices)
        e = pex.extract(ly, top)
        return sorted((d.name, e.net[d.d], e.net[d.g], e.net[d.s]) for d in e.devices)

    def turned(devices, every):
        return [(ch, x, y, c, g, a) if i % every == 0 else (ch, x, y, a, g, c)
                for i, (ch, x, y, a, g, c) in enumerate(devices)]

    first = nets(list)
    for every in (1, 2, 3):
        assert nets(lambda d: turned(d, every)) == nets(lambda d: turned(d, every)[::-1]) == first


@needs_pdk
def test_standard_cells_against_xact():
    """Net totals of cells that were not used to fit process.py."""
    cells = ("INVx2", "NOR3xp33", "AND2x2", "AOI21xp5", "NAND4xp25", "XNOR2xp5")
    text = (config.STDCELL / "CDL/xAct3D_extracted/asap7sc7p5t_28_SRAM.sp").read_text().replace("\n+", " ")
    ly = kdb.Layout()
    ly.read(str(config.STDCELL / "GDS/asap7sc7p5t_28_SRAM_220121a.gds"))
    ratios = []
    for cell in cells:
        name = f"{cell}_ASAP7_75t_SRAM"
        e = pex.extract(ly, ly.cell(name))
        want, owner = {}, {}
        for net, body in re.findall(rf"^\.subckt PM_{name}%(\S+) (.*?)^\.ends", text, re.S | re.M):
            want[net] = sum(float(c) for c in re.findall(r"^c\S+ \S+ \S+ (\S+)f", body, re.M))
        body = re.search(rf"^\.subckt {name} (.*?)^\.ends", text, re.S | re.M)[1]
        for net, nodes in re.findall(r"^x_PM_\S+%(\S+) (.*?) PM_\S+$", body, re.M):
            owner |= {n: net for n in nodes.split()}
        for a, b, c in re.findall(r"^cc_\S+ (\S+) (\S+) (\S+)f", body, re.M):
            for n in (a, b):
                net = owner.get(n) or re.sub(r"^N_(.*)_[^_]+$", r"\1", n)
                want[net] = want.get(net, 0) + float(c)
        ratios += [e.total(n) / c for n, c in want.items() if n in e.pins and n not in ("VDD", "VSS")]
    assert len(ratios) >= 15
    assert 0.9 < sum(ratios) / len(ratios) < 1.1
    assert all(0.75 < r < 1.25 for r in ratios), ratios


@needs_sim
def test_netlist_runs_in_ngspice(sense):
    """The extracted sense amplifier decides, for either sign of a 60 mV split."""
    _, _, e = sense
    circuit = spice.subckt(e, "amp", ["RDL0", "RDLB0", "SAE", "SPCB", "VDD", "VSS"])
    circuit += "\nvdd vdd 0 0.7\nvs sae 0 pwl(0 0 20p 0 28p 0.7)\n"
    for i, (a, b) in enumerate(((0.64, 0.7), (0.7, 0.64))):
        circuit += f"x{i} a{i} b{i} sae vdd vdd 0 amp\n.ic v(a{i})={a} v(b{i})={b}\n"
    last = ngspice.run(circuit, {"tran": ("tran 0.5p 120p", ["v(a0)", "v(b0)", "v(a1)", "v(b1)"])})["tran"][-1]
    assert last[1] < 0.07 and last[2] > 0.63 and last[3] > 0.63 and last[4] < 0.07


@pytest.fixture(scope="module")
def measured():
    with ProcessPoolExecutor(len(LEVELS)) as pool:
        return dict(zip(LEVELS, pool.map(measure, LEVELS)))


@pytest.mark.parametrize("level", LEVELS)
def test_the_constants_for_simulations_are_up_to_date(measured, level):
    """If this fails after a change to a cell or to process.py, see pex/values.py."""
    assert measured[level] == pytest.approx(values(level), rel=2e-3, abs=1e-5)
    other = LEVELS[LEVELS.index(level) - 1]
    assert measured[level] != pytest.approx(values(other), rel=2e-3, abs=1e-5)


@needs_pdk
def test_every_wire_of_the_control_logic_has_a_length():
    """After a change to the control logic run `python -m asap7_sram.pex.wires`."""
    def nets(*netlists):
        return {net for n in netlists for g in n.gates for net in g.nets.values()}

    assert nets(control.control(16), control.bit_slice()) == LENGTHS.keys()
    longer = control.Timing(sense=("AND2x2",) * 2)
    assert nets(control.control(16, longer), control.bit_slice()) - LENGTHS.keys() == {"s1"}
    for rows, lengths in ((64, LENGTHS_64), (128, LENGTHS_128)):
        logic = control.control(rows, control.timing(rows, 72), cols=72)
        assert nets(logic, control.bit_slice()) == lengths.keys()


@needs_pdk
@pytest.mark.skipif(shutil.which("openroad") is None, reason="openroad not found")
@pytest.mark.parametrize("size,lengths", [((16, 32), LENGTHS), ((64, 72, True), LENGTHS_64),
                                          ((128, 72, True), LENGTHS_128)])
def test_the_wire_lengths_are_up_to_date(size, lengths):
    """Another version of OpenROAD places the cells differently, so only the sum has to be close."""
    now = measure_wires(*size)
    assert now.keys() == lengths.keys()
    assert sum(now.values()) == pytest.approx(sum(lengths.values()), rel=0.15)
