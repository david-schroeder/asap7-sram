"""Reads and writes through the circuits around the array, and the same with something broken."""
from concurrent.futures import ThreadPoolExecutor

import pytest
from conftest import needs_sim

from asap7_sram.sim import models, path

SIZE = (8, 4)
CASES = {
    "read": lambda corner, bit: path.read(*SIZE, corner, bit),
    "write": lambda corner, bit: path.write(*SIZE, corner, bit),
    "SAE before the wordline": lambda corner, bit: path.read(*SIZE, corner, bit, sae_delay=-20),
    "write mux off": lambda corner, bit: path.write(*SIZE, corner, bit, select=False),
}


@pytest.fixture(scope="module")
def results():
    # Corners run side by side, but only one simulation each: ngspice.run rewrites the corner's model file.
    models.osdi()

    def corner(name):
        return {(case, name, bit): run(name, bit) for case, run in CASES.items() for bit in (0, 1)}

    with ThreadPoolExecutor(3) as pool:
        return {k: v for part in pool.map(corner, models.CORNERS) for k, v in part.items()}


each = pytest.mark.parametrize("corner,bit", [(c, b) for c in models.CORNERS for b in (0, 1)])


@needs_sim
@each
def test_read(results, corner, bit):
    r = results["read", corner, bit]
    assert r.ok, r
    assert 0 < r.wl_delay < 60 and r.sense_split > 100


@needs_sim
@each
def test_write(results, corner, bit):
    w = results["write", corner, bit]
    assert w.ok, w
    assert w.wl_delay < w.flip_time < 100


@needs_sim
@each
def test_read_fails_when_sensed_before_the_wordline_opens(results, corner, bit):
    r = results["SAE before the wordline", corner, bit]
    assert not r.latched and not r.ok
    assert r.cell_kept and r.neighbours_kept


@needs_sim
@each
def test_write_fails_with_the_write_mux_off(results, corner, bit):
    w = results["write mux off", corner, bit]
    assert not w.written and w.flip_time is None and not w.ok


@needs_sim
def test_overwritten_neighbour_is_noticed(monkeypatch):
    """Column 2 stores 0. Opening its write mux together with column 3's must overwrite it with 1."""
    circuit = path._circuit

    def both_selected(*args):
        before = circuit(*args)
        after = before.replace("xwm2 bl2 blb2 vss", "xwm2 bl2 blb2 wy")
        assert after != before
        return after

    monkeypatch.setattr(path, "_circuit", both_selected)
    w = path.write(*SIZE, bit=1)
    assert w.written and not w.neighbours_kept and not w.ok


@needs_sim
def test_sense_amplifier_needs_about_its_offset():
    assert path.needed_split(offset=0) <= 2
    assert 20 <= path.needed_split(offset=0.03) <= 40


@pytest.mark.parametrize("rows,cols", [(16, 6), (16, 0), (1, 4)])
def test_impossible_sizes_are_rejected(rows, cols):
    with pytest.raises(ValueError):
        path.read(rows, cols)
