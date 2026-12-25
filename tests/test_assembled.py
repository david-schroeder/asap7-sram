"""A macro of several arrays is simulated in parts: one array in full, with the others and the wires between them as
loads. The small macros here can also be simulated as a whole, from one extraction, and both have to agree."""
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest
from conftest import needs_pdk, needs_sim

from asap7_sram import geom, pex
from asap7_sram.cells import BITCELLS
from asap7_sram.circuits import MUX
from asap7_sram.macro_layout import assembly, openroad
from asap7_sram.pex import tables
from asap7_sram.pex.extract import SUPPLIES
from asap7_sram.pex.reduce import Network, reduce
from asap7_sram.sim import assembled, cycles, extracted
from asap7_sram.sim.cycles import Op

pytestmark = [needs_pdk, pytest.mark.skipif(not openroad.available(), reason="openroad not on PATH"),
              pytest.mark.skipif(not tables.available(), reason="capacitance tables not found, set ORFS")]
TOLERANCE = 0.01
ROWS, COLS, CYCLE = 16, 8, 600.0


@pytest.fixture(scope="module", params=[(64, 4, 2, 1, None), (64, 4, 2, 1, 4), (128, 2, 1, 2, 1)],
                ids=["two arrays", "two arrays with one mask bit", "two banks with a mask"])
def macro(request):
    words, bits, count, number, mask = request.param
    ly = geom.new_layout()
    built = assembly.build(ly, BITCELLS["111"], words, bits, count=count, number=number, mask=mask)
    return ly, built, assembled.blocks(built, ly)


def whole(ly, built) -> tuple[Network, dict[str, str]]:
    """The extraction of the whole macro, with the same rows as in the parts, and the net of each node."""
    def name(net: str) -> str:
        found = re.fullmatch(r"a(\d+)_(WL|BLB|BL)(\d+)", net)
        if not found:
            return net
        return f"{found[2]}{int(found[3]) + int(found[1]) * (ROWS if found[2] == 'WL' else COLS)}"

    e = pex.extract(ly, built.cell)
    e = replace(e, net={n: name(net) for n, net in e.net.items()})
    arrays = range(len(built.arrays))
    net, loads = extracted._network(e, tuple(ROWS * i + r for i in arrays for r in (0, ROWS - 1)), COLS * len(arrays))
    of = {n: e.net.get(n, n) for n in {*net.g, *net.c, *(x for d in net.devices for x in (d.d, d.g, d.s))}}
    pins = [p for p in built.pins if p not in SUPPLIES]
    small = reduce(net, of, extracted.TAU, keep=[*pins, *(d.g for d in loads), *(d.d for d in loads)])
    small.devices += loads
    return small, of


def drive(built, net: Network, of: dict[str, str], ops: list[Op]) -> cycles.Waves:
    """Simulate `ops`, only through the pins of the macro."""
    first = extracted.first_edge()
    lines = [*extracted.supplies(0.7), *net.spice(),
             *(f".ic v({n})=0.7" for n in sorted(net.g.keys() | net.c.keys()) if of.get(n, "").startswith("BL")),
             extracted.source("clk", cycles.clock(len(ops), CYCLE, 0.5, 25, first), 0.7)]
    values = {"ce_in": lambda op, i: 1, "we_in": lambda op, i: int(op.we), "addr_in": lambda op, i: op.addr >> i & 1,
              "wd_in": lambda op, i: op.data >> i & 1, "w_mask_in": lambda op, i: op.mask >> i & 1}
    outputs = []
    for pin in (p for p in built.pins if p not in (*SUPPLIES, "clk")):
        kind, _, i = pin.rstrip("]").partition("[")
        if kind == "rd_out":
            outputs.append(pin)
            lines.append(f"C{pin} {pin} 0 {cycles.RD_LOAD}f")
        else:
            points = cycles.wave(ops, lambda op: values[kind](op, int(i or 0)), CYCLE, 100, 100, 25, first)
            lines.append(extracted.source(pin, points, 0.7))
    return extracted.transient(lines, {p: f"v({p})" for p in outputs}, first + len(ops) * CYCLE + 100, "TT", 25)


def test_loads_are_those_of_the_whole_macro(macro):
    """An input has the same wires and transistors on it, whether they are of the array that is simulated or not."""
    ly, built, blocks = macro
    full, of = whole(ly, built)

    def on(net: Network, of: dict[str, str], name: str) -> tuple[float, int]:
        fF = sum(x for n, near in net.c.items() if of.get(n) == name for m, x in near.items() if of.get(m) != name)
        return fF, sum(d.nfin for d in net.devices if of[d.g] == name)

    ideal = dict.fromkeys(extracted.IDEAL, "")
    for m in (blocks[0].near, blocks[-1].far):
        for pin in ("clk", "ce_in", "we_in", "addr_in[0]", "addr_in[5]", m.nodes["wd0"],
                    *([m.nodes["mask0"]] if built.mask else [])):
            (fF, fins), (part, part_fins) = on(full, of | ideal, pin), on(m.network, m.of | ideal, pin)
            assert part_fins == fins > 0, pin
            assert part == pytest.approx(fF, rel=0.03), pin


@needs_sim
def test_parts_are_as_fast_as_the_whole_macro(macro, monkeypatch):
    """Also when the other bank was read just before. Then a bank first shows what it has read the last time, so that
    has to be the opposite. With a mask, a write that leaves all bits out must not change a word."""
    monkeypatch.setattr(extracted.path, "OFFSET", 0.0)  # the whole macro has none
    ly, built, blocks = macro
    last, full = ROWS * MUX * built.banks - 1, (1 << len([p for p in built.pins if p.startswith("rd_out")])) - 1
    ops = [Op(0, full, we=True), Op(1, 0, we=True), Op(last, 0, we=True), Op(last - 1, full, we=True),
           *([Op(0, 0, we=True, mask=0), Op(last, full, we=True, mask=0)] if built.mask else []),
           Op(1), *([Op(last - 1)] if built.banks > 1 else []), Op(0), Op(last)]
    settings = {"cycle": CYCLE, "setup": 100, "hold": 100, "temperature": 25, "clk_slew": 20, "slew": 20}

    with ThreadPoolExecutor(3) as pool:
        run = pool.submit(drive, built, *whole(ly, built), ops)
        parts = [(m, pool.submit(extracted.measure, m, [Op(1), Op(0), Op(m.words - 1)], memory={0: m.full}, **settings))
                 for block in blocks for m in block.places]
        w = run.result()
        parts = [(m, *f.result()) for m, f in parts]

    def delay(w: cycles.Waves, node: str, rising: bool, i: int, first: float) -> float:
        edge = first + i * CYCLE
        at, = w.crossings(node, 0.35, rising, edge, edge + CYCLE)
        return at - edge

    for m, r, own in parts:
        assert r.ok, r
        bank = sum(value << i for i, value in enumerate(m.picked.values()))
        for rising, i, in_bank in ((True, 2, 0), (False, 1, built.banks - 1)):  # i cycles before the end
            if bank == in_bank:
                for b in m.bits:
                    direct = delay(w, m.nodes[f"rd{b}"], rising, len(ops) - i, extracted.first_edge())
                    part = delay(own, f"rd{b}", rising, 3 - i, extracted.first_edge(20, 20))
                    assert part == pytest.approx(direct, rel=TOLERANCE), (m.nodes[f"rd{b}"], rising)
