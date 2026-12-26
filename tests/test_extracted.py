"""The simulation of the macro as it is drawn: the smaller network behaves like the full one, whole accesses agree
with sim/access.py, and a damaged layout or a design that cannot work is noticed. The macro has two bits only, which
is faster; for eight bits see tests/test_characterized.py."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import replace

import pytest
from conftest import needs_pdk, needs_sim, without

from asap7_sram import geom, macro_layout
from asap7_sram.cells import BITCELLS
from asap7_sram.control import Timing
from asap7_sram.macro_layout import openroad
from asap7_sram.pex import tables
from asap7_sram.pex.extract import GROUND, Device
from asap7_sram.pex.reduce import Network, drop_small_caps, eliminate, merge_fingers
from asap7_sram.pex.wires import measure
from asap7_sram.sim import access, characterize, cycles, extracted
from asap7_sram.sim.cycles import Op
from asap7_sram.sim.extracted import VDD

TOLERANCE = 0.03  # between the delays of both simulations. With eight bits they are less than 2 % apart
SPLIT = 20  # mV between those on the sense lines, which get about 2.5 mV further apart in a ps. In access.py a net of
# the control logic has the same delay to all its gates, so SAE comes 6 ps later there
CYCLE = 400
FAR, NEAR = 3, 63
MEMORY = {FAR: 0b10, NEAR: 0b10}
OPS = [Op(FAR, 0b01, we=True), Op(FAR), Op(NEAR)]  # both outputs rise and fall, else a cut RDLB1 is not noticed


# --- the smaller network ---------------------------------------------------------------------------------

def line(pieces: int) -> Network:
    """A wire of 1 kohm and 10 fF between two transistors."""
    dev = Device("a", "nmos_rvt", GROUND, "n0", GROUND, 2, 0, 0)
    net = Network([dev, replace(dev, name="b", g=f"n{pieces}")])
    for i in range(pieces):
        net.resistor(f"n{i}", f"n{i + 1}", 1000 / pieces)
        for n in (i, i + 1):
            net.cap(f"n{n}", GROUND, 10 / pieces / 2)
    return net


def elmore(net: Network) -> float:
    """ps from n0 to the other end."""
    chain = sorted(net.g, key=lambda n: int(n[1:]))
    return sum(sum(net.c[m][GROUND] for m in chain[i:]) / net.g[chain[i - 1]][chain[i]] / 1000
               for i in range(1, len(chain)))


def test_fast_nodes_go_and_the_delay_stays():
    net, full = line(100), line(100)
    eliminate(net, 0.2)
    assert 5 <= len(net.g) < 20
    assert max(1 / g for near in net.g.values() for g in near.values()) < 1000 / 3  # not all in one piece
    assert net.total() == pytest.approx(10)
    assert sum(1 / net.g[a][b] for a in net.g for b in net.g[a]) / 2 == pytest.approx(1000)
    assert elmore(net) == pytest.approx(elmore(full), rel=1e-6)


def test_transistors_and_kept_nodes_stay():
    net = line(100)
    eliminate(net, 1e9, keep=["n30"])
    assert net.g.keys() == {"n0", "n30", "n100"}


def test_fingers_are_joined():
    of = {"d0": "D", "d1": "D", "g0": "G", "g1": "G", GROUND: GROUND}
    net = Network([Device("a", "nmos_rvt", "d0", "g0", GROUND, 2, 0, 0),
                   Device("b", "nmos_rvt", GROUND, "g1", "d1", 3, 0, 0)])
    net.resistor("d0", "x", 100)
    net.resistor("d1", "x", 100)
    merged = merge_fingers(net, of)
    dev, = merged.devices
    assert dev.nfin == 5 and {dev.d, dev.s} & {GROUND}
    assert 1 / merged.g["x"][({dev.d, dev.s} - {GROUND}).pop()] == pytest.approx(50)


def test_small_capacitors_go_to_ground():
    net = Network([])
    net.cap("a", "b", 0.001)
    net.cap("a", "c", 1)
    drop_small_caps(net, 0.005)
    assert net.c["b"] == {GROUND: 0.001} and net.c["a"] == {"c": 1, GROUND: 0.001}


# --- whole accesses --------------------------------------------------------------------------------------

simulated = [needs_pdk, needs_sim, pytest.mark.skipif(not openroad.available(), reason="openroad not on PATH"),
             pytest.mark.skipif(not tables.available(), reason="capacitance tables not found, set ORFS")]


def build(timing: Timing = Timing()):
    ly = geom.new_layout()
    return ly, macro_layout.build(ly, BITCELLS["111"], 16, 8, timing)


def simulate(m: extracted.Model, **settings) -> cycles.Result:
    return extracted.simulate(m, OPS, **{"cycle": CYCLE, "memory": dict(MEMORY)} | settings)


@pytest.fixture(scope="module")
def macro():
    ly, built = build()
    return ly, built, extracted.model(built, ly)


@pytest.fixture(scope="module")
def result(macro):
    return simulate(macro[2])


class TestAccess:
    pytestmark = simulated

    def test_agrees_with_the_other_simulation(self, result):
        """The first cycle does not count: nobody knows what the output latches start with."""
        other = access.simulate(OPS, cycle=CYCLE, cols=8, memory=dict(MEMORY), wires=measure(16, 8))
        assert result.ok and other.ok, (result, other)
        for a, b in zip(result.cycles[1:], other.cycles[1:]):
            assert a.output == b.output
            assert a.delay == pytest.approx(b.delay, rel=TOLERANCE)
            assert a.split == pytest.approx(b.split, abs=SPLIT)

    def test_one_bit_is_as_fast_as_all(self, macro):
        """If the transistors that are left out stay as loads."""
        few = extracted.few(macro[2], (0,))
        real = [d for d in few.network.devices if not {d.d, d.s} <= extracted.IDEAL]
        bare = replace(few, network=replace(few.network, devices=real))
        assert len(real) < len(few.network.devices) < len(macro[2].network.devices)

        def edges(m: extracted.Model) -> list[float]:
            """When the first output rises and falls. The first cycle does not count."""
            r, w = extracted.measure(m, OPS, cycle=CYCLE, memory=dict(MEMORY))
            first = extracted.first_edge() + CYCLE
            return [t - first for rising in (True, False)
                    for t in w.crossings("rd0", 0.35, rising, first, first + 2 * CYCLE)]

        with ThreadPoolExecutor(3) as pool:
            whole, right, wrong = pool.map(edges, (macro[2], few, bare))
        assert len(whole) == 2
        assert right == pytest.approx(whole, abs=1)
        assert wrong != pytest.approx(whole, abs=2)  # of 235 ps; there is only one other bit

    def test_leakage_needs_the_drivers_of_all_wordlines(self, macro):
        """Then nothing is missing with all bits, and every bit adds the same."""
        models = [macro[2], *(extracted.few(macro[2], bits, inputs=True, drivers=drivers)
                              for bits, drivers in (((0, 1), True), ((0, 1), False), ((0,), True), ((1,), True)))]
        with ThreadPoolExecutor(3) as pool:
            whole, both, without_drivers, first, second = (sum(x.values()) for x in pool.map(
                lambda m: characterize._leakage(m, characterize.TYPICAL), models))
        assert both == pytest.approx(whole, rel=1e-3) and first == pytest.approx(second, rel=0.01)
        assert first < 0.97 * whole and without_drivers < 0.97 * whole

    def test_a_latch_between_0_and_1_is_not_taken_for_leakage(self, macro):
        """The one after the first amplifier, with a short between its two nodes. The test above has it undamaged."""
        m, net = macro[2], deepcopy(macro[2].network)
        latch = {m.of[n]: n for d in net.devices if m.of[d.g] in ("RDL0", "RDLB0") and d.model.startswith("pmos")
                 for n in (d.d, d.s) if m.of[n] not in ("VDD", VDD, "RDL0", "RDLB0")}
        assert len(latch) == 2
        net.resistor(*latch.values(), 1.0)
        with pytest.raises(RuntimeError, match="neither high nor low"):
            characterize._leakage(replace(m, network=net), characterize.TYPICAL)

    def test_a_cut_wire_is_noticed(self, macro, result):
        ly, built, _ = macro

        def cut(net: str | None) -> cycles.Result:
            via = [rect for layer, rect in built.routes[net].shapes if layer == "v1"][:1] if net else []
            return simulate(extracted.model(built, *without(ly, built.cell, "v1", *via)))

        with ThreadPoolExecutor(4) as pool:
            copy, *damaged = pool.map(cut, (None, "RDLB1", "bit0_dn", "YB3"))
        assert copy.ok and [c.delay for c in copy.cycles[1:]] == pytest.approx([c.delay for c in result.cycles[1:]])
        assert not any(r.ok for r in damaged), damaged

    def test_a_sense_amplifier_that_starts_too_early_is_noticed(self, macro):
        """At SS and 0.63 V, where the cell is slowest. Elsewhere the read mux is open early enough even then."""
        ly, built = build(Timing(sense=()))
        slow = {"cycle": 650, "corner": "SS", "vdd": 0.63}
        assert simulate(macro[2], **slow).ok
        assert not simulate(extracted.model(built, ly), **slow).ok

    def test_only_addresses_with_real_cells(self, macro):
        with pytest.raises(ValueError, match="rows 0 and 15"):
            extracted.measure(macro[2], [Op(4)])
