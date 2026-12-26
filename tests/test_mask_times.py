"""Setup and hold times of the write mask, from the layout of a small macro in which two bits share a mask bit. A
masked write works with exactly the times that the views would have, and with less the wrong bits are written."""
from concurrent.futures import ThreadPoolExecutor

import pytest
from conftest import needs_pdk, needs_sim

from asap7_sram import characterized, geom, macro_layout
from asap7_sram.cells import BITCELLS
from asap7_sram.macro_layout import openroad
from asap7_sram.pex import tables
from asap7_sram.sim import characterize, constraints, cycles, extracted
from asap7_sram.sim.characterize import CORNERS, SPARE, TYPICAL
from asap7_sram.sim.cycles import Op

pytestmark = [needs_pdk, needs_sim, pytest.mark.skipif(not openroad.available(), reason="openroad not on PATH"),
              pytest.mark.skipif(not tables.available(), reason="capacitance tables not found, set ORFS")]
CYCLE, SLEW = 900, 80.0
FAR, NEAR = 0, 63
MEMORY = {FAR: 0b0101, NEAR: 0b0110}
# (address, data, mask) of three writes, each followed by a read
WRITES = (FAR, 0b1010, 0b01), (NEAR, 0b1001, 0b10), (FAR, 0b1100, 0b00)
EDGE = characterized.CONSTRAINT + 15  # ps less than in the views


@pytest.fixture(scope="module")
def model():
    ly = geom.new_layout()
    built = macro_layout.build(ly, BITCELLS["111"], 16, 16, mask=2)
    return extracted.model(built, ly)


def written(old: int, data: int, mask: int) -> int:
    picked = sum(0b11 << 2 * j for j in (0, 1) if mask >> j & 1)
    return data & picked | old & ~picked


def masks(r: cycles.Result) -> list[set[int]]:
    """For each write, the masks that explain what the read after it shows."""
    memory, out = dict(MEMORY), []
    for (address, data, _), read in zip(WRITES, r.cycles[1::2], strict=True):
        out.append({mask for mask in range(4) if written(memory[address], data, mask) == read.output})
        memory[address] = read.output
    return out


@pytest.fixture(scope="module")
def runs(model):
    """{(corner, less): result}, with `EDGE` less than the setup or the hold time in the views, or with nothing less"""
    def search(c, setup=None) -> float:
        return constraints.search(model, "w_mask_in", setup, c.process, c.voltage, c.temperature, SLEW, SLEW,
                                  CYCLE)["w_mask_in"]

    def simulate(c, times: dict[str, float], less: str) -> cycles.Result:
        times = {kind: {n: 100 if n != "w_mask_in" else x + characterized.CONSTRAINT - EDGE * (kind == less)
                        for n in model.pins()} for kind, x in times.items()}
        ops = [op for address, data, mask in WRITES for op in (Op(address, data, we=True, mask=mask), Op(address))]
        return extracted.simulate(model, ops, cycle=CYCLE, memory=dict(MEMORY), clk_slew=SLEW, slew=SLEW, **times,
                                  **characterize._settings(c))

    with ThreadPoolExecutor(characterized.JOBS) as pool:
        setup = dict(zip(CORNERS, pool.map(search, CORNERS)))
        hold = dict(zip(CORNERS, pool.map(lambda c: search(c, {"w_mask_in": setup[c] + SPARE}), CORNERS)))
        jobs = {(c.process, less): pool.submit(simulate, c, {"setup": setup[c], "hold": hold[c]}, less)
                for c in CORNERS for less in ("", "setup", "hold")}
        return {k: f.result() for k, f in jobs.items()}


@pytest.mark.parametrize("corner", [c.process for c in CORNERS])
def test_a_masked_write_works_with_the_times_in_the_views(runs, corner):
    r = runs[corner, ""]
    assert r.ok and masks(r) == [{mask} for *_, mask in WRITES], r


@pytest.mark.parametrize("less", ["setup", "hold"])
@pytest.mark.parametrize("corner", [c.process for c in CORNERS])
def test_a_mask_at_the_wrong_time_writes_the_wrong_bits(runs, corner, less):
    """And nothing else goes wrong: there is always a mask that would have done the same. It need not be the opposite of
    the right one, because a rising input can need more time than a falling one."""
    r = runs[corner, less]
    assert not r.ok and all(masks(r)) and masks(r) != [{mask} for *_, mask in WRITES], r


def test_a_change_of_a_mask_bit_takes_a_little_more_energy_than_one_of_a_data_bit(model):
    """Both have the same register, but that of a mask bit has the write drivers of two bits after it, 4 columns apart.
    In a cycle without an access nothing else moves."""
    r = characterize._charges(extracted.few(model, (0, 2), inputs=True), TYPICAL, 600)
    assert r["energy of wd_in"] < r["energy of w_mask_in"] < 1.5 * r["energy of wd_in"]
    assert 0 < r["energy of w_mask_in"] < r["idle"] < r["read"] < r["write"]
