"""A macro of several arrays is simulated in parts: one array in full, with the others and the wires between them as
loads. The small macros here can also be simulated as a whole, from one extraction, and both have to agree."""
import re
from concurrent.futures import Future, ThreadPoolExecutor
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
from asap7_sram.sim import assembled, characterize, cycles, extracted
from asap7_sram.sim.cycles import Op

pytestmark = [needs_pdk, pytest.mark.skipif(not openroad.available(), reason="openroad not on PATH"),
              pytest.mark.skipif(not tables.available(), reason="capacitance tables not found, set ORFS")]
TOLERANCE = 0.01
ROWS, CYCLE = 16, 400.0
# (words, bits, arrays of a bank, banks, bits per mask bit)
MACROS = {
    "two arrays": (64, 4, 2, 1, None),
    "two arrays with one mask bit": (64, 4, 2, 1, 4),
    "two arrays with two and one bit of a mask bit": (64, 6, 2, 1, 2),
    "two banks with a mask": (128, 2, 1, 2, 1),
    "two banks of three arrays with one mask bit": (128, 3, 3, 2, 3),
}
UNEVEN = "two arrays with two and one bit of a mask bit"


@pytest.fixture(scope="module")
def build():
    """Every macro once, as (layout, macro, models)."""
    done = {}

    def get(name):
        if name not in done:
            words, bits, count, number, mask = MACROS[name]
            ly = geom.new_layout()
            built = assembly.build(ly, BITCELLS["111"], words, bits, count=count, number=number, mask=mask)
            done[name] = ly, built, assembled.blocks(built, ly)
        return done[name]

    return get


def whole(ly, built) -> tuple[Network, dict[str, str]]:
    """The extraction of the whole macro, with the same rows as in the parts, and the net of each node."""
    cols = built.arrays[0].block.plan.cols

    def name(net: str) -> str:
        found = re.fullmatch(r"a(\d+)_(WL|BLB|BL)(\d+)", net)
        if not found:
            return net
        return f"{found[2]}{int(found[3]) + int(found[1]) * (ROWS if found[2] == 'WL' else cols)}"

    e = pex.extract(ly, built.cell)
    e = replace(e, net={n: name(net) for n, net in e.net.items()})
    arrays = range(len(built.arrays))
    net, loads = extracted._network(e, tuple(ROWS * i + r for i in arrays for r in (0, ROWS - 1)), cols * len(arrays))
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


def on(net: Network, of: dict[str, str], name: str) -> tuple[float, int]:
    """fF of the wires on a net, and the fins of the gates."""
    of = of | dict.fromkeys(extracted.IDEAL, "")
    fF = sum(x for n, near in net.c.items() if of.get(n) == name for m, x in near.items() if of.get(m) != name)
    return fF, sum(d.nfin for d in net.devices if of[d.g] == name)


@pytest.mark.parametrize("name", MACROS)
def test_loads_are_those_of_the_whole_macro(build, name):
    """An input has the same wires and transistors on it, whether they are of the array that is simulated or not."""
    ly, built, blocks = build(name)
    full, of = whole(ly, built)
    for m in (blocks[0].near, blocks[-1].far):
        for pin in ("clk", "ce_in", "we_in", "addr_in[0]", "addr_in[5]", m.nodes["wd0"],
                    *([m.nodes["mask0"]] if built.mask else [])):
            (fF, fins), (part, part_fins) = on(full, of, pin), on(m.network, m.of, pin)
            assert part_fins == fins > 0, pin
            assert part == pytest.approx(fF, rel=0.03), pin
    if name == UNEVEN:  # a pin has as many transistors on it as registers
        fins = {net: on(full, of, net)[1] for net in blocks[0].registers}
        assert fins == {net: count * min(fins.values()) for net, count in blocks[0].registers.items()}
        assert sorted(blocks[0].registers.values()) == [1, 1, 2]


@needs_sim
def test_capacitance_of_a_mask_bit_counts_all_its_registers(build):
    """The views have one number for all mask bits, so it has to be that of the largest."""
    ly, built, blocks = build(UNEVEN)
    full, of = whole(ly, built)

    def start(_, function, m, c, *__, **___) -> Future:
        out: Future = Future()  # energy and leakage do not matter here
        out.set_result({k: 0.0 for k in ("read", "write", "idle", "quiet", *(f"energy of {n}" for n in m.inputs()))}
                       | characterize._pins(m, c) if function is characterize._charges else {})
        return out

    caps = characterize._energy(blocks, characterize.TYPICAL, CYCLE, start)["caps"]
    data, masks = ([on(full, of, p) for p in built.pins if p.startswith(n)] for n in ("wd_in", "w_mask_in"))
    fF = (caps["wd_in"] - max(data)[0]) / data[0][1]  # of a fin
    assert caps["w_mask_in"] == pytest.approx(max(wires + fins * fF for wires, fins in masks), rel=0.03)
    assert max(fins for _, fins in masks) == 2 * data[0][1]


@needs_sim
@pytest.mark.parametrize("name", [n for n in MACROS if n != UNEVEN])
def test_parts_are_as_fast_as_the_whole_macro(build, name, monkeypatch):
    """Also when the other bank was read just before. Then a bank first shows what it has read the last time, so that
    has to be the opposite. With a mask, a write that leaves all bits out must not change a word."""
    monkeypatch.setattr(extracted.path, "OFFSET", 0.0)  # the whole macro has none
    ly, built, blocks = build(name)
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


@needs_sim
def test_mask_bits_that_arrays_share_unevenly(build):
    """One bit of the write mask has two bits in one array, or one in each. A write with only that bit must leave what
    it should in the simulation of an array, and for the bit that both arrays share also in that of the whole macro.
    What an array does must not fit to registers in another order."""
    ly, built, blocks = build(UNEVEN)
    assert built.arrays[0].block.mask == (2, 1)
    settings = {"cycle": CYCLE, "setup": 100, "hold": 100, "temperature": 25, "clk_slew": 20, "slew": 20}
    shared, = set(built.arrays[0].masks) & set(built.arrays[1].masks)

    def ops(full: int, mask: int) -> list[Op]:
        return [Op(1, full, we=True), Op(1, 0, we=True, mask=mask), Op(1)]

    with ThreadPoolExecutor(3) as pool:
        direct = pool.submit(drive, built, *whole(ly, built), ops(0b111111, 1 << shared))
        for m in (m for block in blocks for m in block.places):
            for j in range(3):
                own = sum(1 << k for k in m.masks if m.nodes[f"mask{k}"] == f"w_mask_in[{j}]")
                good, other = (pool.submit(extracted.measure, x, ops(m.full, own), **settings)
                               for x in (m, replace(m, mask=(1, 2))))
                assert good.result()[0].ok, good.result()[0]
                assert good.result()[0].cycles[-1].output == sum(
                    (int(m.nodes[f"rd{b}"][7:-1]) // 2 != j) << b for b in m.bits)
                assert own == 0 or not other.result()[0].ok
        w, end = direct.result(), extracted.first_edge() + 3 * CYCLE
    assert [w.at(f"rd_out[{b}]", end) > 0.35 for b in range(6)] == [b // 2 != shared for b in range(6)]


def test_array_that_is_taken_for_one_of_another_row(build):
    """The outputs of the third row come from the last bank's third array. With those of the second row there would be
    delays as well, but of nothing."""
    ly, built, _ = build("two banks of three arrays with one mask bit")
    wires = assembled.channel(built, ly)
    alone = {a.block.cell.cell_index(): extracted.model(a.block, ly) for a in built.arrays[:2]}
    first, second = (next(a for a in built.arrays if a.row == row and not a.bank.last) for row in (1, 2))
    for a in (first, second):
        assert assembled.model(built, wires, alone, a).nodes["rd0"] == a.net("rd_out[0]")
    wrong = replace(second, row=1)
    mixed = replace(built, arrays=tuple(wrong if a is second else a for a in built.arrays))
    with pytest.raises(RuntimeError, match="nothing drives"):
        assembled.model(mixed, wires, alone, wrong)


def test_array_without_bits_is_not_simulated(build, monkeypatch):
    """All bits of an array can be spare. It still counts for the energy."""
    ly, built, _ = build("two arrays")
    monkeypatch.setattr(extracted, "model", lambda *_, **__: None)
    monkeypatch.setattr(assembled, "channel", lambda *_: None)
    monkeypatch.setattr(assembled, "model", lambda built, wires, alone, chosen: chosen)
    near, far = sorted(built.arrays, key=built.to_clk)
    block, = assembled.blocks(built, ly)
    assert (block.near, block.far, block.count) == (near, far, 2)
    for spare, used in ((near, far), (far, near)):
        arrays = tuple(replace(a, bits=(None,) * len(a.bits)) if a is spare else a for a in built.arrays)
        block, = assembled.blocks(replace(built, arrays=arrays), ly)
        assert (block.near, block.far, block.count) == (used, used, 2) and len(block.places) == 1
