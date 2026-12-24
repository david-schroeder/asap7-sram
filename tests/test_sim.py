import pytest
from conftest import needs_sim

from asap7_sram.cells import BITCELLS
from asap7_sram.sim import margins, models, ngspice


def test_snm_of_ideal_inverters_is_half_the_supply():
    step = [(x / 100, 1.0 if x < 50 else 0.0) for x in range(101)]
    assert margins.snm(step) == pytest.approx(0.5, abs=0.02)


@needs_sim
def test_on_current_is_close_to_the_asap7_paper():
    # uA per fin at 0.7 V, TT: Clark et al. 2016, tables 3 and 4
    paper = {"nmos_sram": 28.57, "nmos_rvt": 37.85, "pmos_sram": 26.90, "pmos_rvt": 32.88}
    circuit = ""
    for name in paper:
        v = 0.7 if name[0] == "n" else -0.7
        circuit += f"vd_{name} d_{name} 0 {v}\nvg_{name} g_{name} 0 {v}\n"
        circuit += f"n_{name} d_{name} g_{name} 0 0 0 {name} l=20n nfin=1\n"
    circuit += "vdummy x 0 0"
    res = ngspice.run(circuit, {"on": ("dc vdummy 0 1 1", [f"i(vd_{n})" for n in paper])})
    for name, current in zip(paper, res["on"][0][1:]):
        assert abs(current) * 1e6 == pytest.approx(paper[name], rel=0.10), name


@needs_sim
@pytest.mark.parametrize("corner", ["TT", "FF", "SS"])
def test_bitcell_holds_reads_and_writes(corner):
    for cell in BITCELLS.values():
        m = margins.analyse(cell.FINS, corner)
        assert m.hold_snm > m.read_snm > 100
        assert m.write_trip is not None and m.write_trip > 100


@needs_sim
def test_model_file_is_left_alone_when_it_is_right():
    """Simulations run side by side, so rewriting it would pull it out from under another one."""
    before = models.cards("TT").stat()
    after = models.cards("TT").stat()
    assert (after.st_ino, after.st_mtime_ns) == (before.st_ino, before.st_mtime_ns)
