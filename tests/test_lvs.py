"""The netlist comparison itself, without a layout."""
import pytest

from asap7_sram.verify import lvs
from asap7_sram.verify.lvs import Mos


def inverter(out: str, nfin: int) -> list[Mos]:
    return [Mos("pmos_lvt", out, "Z", "VDD", nfin), Mos("nmos_lvt", out, "Z", "VSS", nfin)]


def nand(inner: str, nfin: int) -> list[Mos]:
    """The output drives an inverter, and `inner` lies between the two transistors in series."""
    return [Mos("pmos_lvt", "Z", "A", "VDD", nfin), Mos("pmos_lvt", "Z", "B", "VDD", nfin),
            Mos("nmos_lvt", "Z", "A", inner, nfin), Mos("nmos_lvt", inner, "B", "VSS", nfin)]


def drawn(devices: list[Mos]):
    """As extracted from a layout: the nets have names, but the circuit has no pins."""
    return lvs.reference("top", devices, [])


@pytest.mark.parametrize("name", ["Q", "Q,Q2"])  # KLayout lists all labels of a net
def test_output_without_a_load_must_reach_all_its_transistors(name):
    want = lvs.reference("top", inverter("Q", 16), ["Z", "Q", "VDD", "VSS"])
    assert lvs.compare(drawn(inverter(name, 8) + inverter(name, 8)), want).match
    assert not lvs.compare(drawn(inverter(name, 8) + inverter("$1", 8)), want).match


def test_output_cut_in_two_is_noticed_if_both_halves_have_the_label():
    want = lvs.reference("top", inverter("Q", 16), ["Z", "Q", "VDD", "VSS"])
    halves = drawn(inverter("Q", 8) + inverter("other", 8))
    next(n for n in halves.circuit_by_name("top").each_net() if n.name == "other").name = "Q"
    assert not lvs.compare(halves, want).match


def test_legs_of_a_stack_still_equal_one_stack():
    """Their inner nets are at the same voltage and nothing else hangs on them, so nobody has to connect them."""
    pins = ["A", "B", "Q", "VDD", "VSS"]
    want = lvs.reference("top", nand("x", 8) + inverter("Q", 4), pins)
    assert lvs.compare(drawn(nand("$1", 4) + nand("$2", 4) + inverter("Q", 4)), want).match
    assert not lvs.compare(drawn(nand("$1", 4) + nand("$2", 3) + inverter("Q", 4)), want).match
