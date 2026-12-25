"""The timing and power in the views: they belong to the macro that is built, a change of anything they depend on is
noticed, and the whole macro works with exactly the times that the views promise, but not with shorter ones."""
import json
from concurrent.futures import ThreadPoolExecutor

import pytest
from conftest import needs_pdk, needs_sim, without

from asap7_sram import characterized, geom, macro_layout, views
from asap7_sram.cells import BITCELLS
from asap7_sram.macro_layout import openroad
from asap7_sram.pex import tables
from asap7_sram.sim import access, characterize, constraints, extracted
from asap7_sram.sim.characterize import CONSTRAINT_SLEWS, CORNERS, LOAD, SLEWS

pytestmark = [needs_pdk, pytest.mark.skipif(not openroad.available(), reason="openroad not on PATH"),
              pytest.mark.skipif(not tables.available(), reason="capacitance tables not found, set ORFS")]
AT = CONSTRAINT_SLEWS.index(80.0)
INPUTS = views.INPUTS


@pytest.fixture(scope="module")
def macro():
    ly = geom.new_layout()
    return ly, macro_layout.build(ly, BITCELLS["111"], 16, 32)


@pytest.fixture(scope="module")
def results(macro):
    return json.loads(characterized.file(macro[1]).read_text())["corners"]


@pytest.fixture(scope="module")
def described(macro, results):
    return {c.process: characterized.describe(macro_layout.description(macro[1]), c, results[c.process])
            for c in CORNERS}


def test_results_belong_to_the_macro_that_is_built(macro, described):
    """If this fails, run `asram characterize`. Until then `asram macro` writes views with made-up numbers."""
    ly, built = macro
    assert characterized.views_of(built, ly) == list(described.values())


def test_stale_results_are_refused(macro, tmp_path, monkeypatch):
    ly, built = macro
    prints = characterized.fingerprint(built, ly)
    assert characterized.fingerprint(built, ly) == prints

    damaged, cell = without(ly, built.cell, "m2", built.routes["YB3"].shapes[0][1])
    for shapes, same in ((without(ly, built.cell, "m2"), True), ((damaged, cell), False)):
        assert (characterized.digest(characterized._shapes(*shapes)) == prints["layout"]) == same

    code = "def f():\n    return 1\n"
    assert characterized._code('def f():\n    """One."""\n    return 1  # really\n') == characterized._code(code)
    assert characterized._code(code.replace("1", "2")) != characterized._code(code)

    path = tmp_path / "x.json"
    monkeypatch.setattr(characterized, "file", lambda _: path)
    with pytest.raises(characterized.Stale, match="has not been characterized"):
        characterized.views_of(built, ly)
    path.write_text(json.dumps({"fingerprint": prints | {"layout": "", "sim/access.py": ""}, "corners": {}}))
    with pytest.raises(characterized.Stale, match="another layout, sim/access.py$"):
        characterized.views_of(built, ly)


def test_views_have_no_made_up_numbers(macro, described, tmp_path):
    ly, built = macro
    files = views.write(list(described.values()), ly, built.cell, tmp_path)
    assert sum(p.name.endswith("_sim.lib") for p in files) == len(CORNERS)
    assert not any("MADE" in p.name or "Made up" in p.read_text() for p in files)


@pytest.mark.parametrize("setup, hold, top", [(80, 60, 1), (60, 40, 1), (78, -4, 0.87), (30, 20, 0.75)])
def test_short_inputs_turn_back_before_the_supply(setup, hold, top):
    """With slow edges an input can be right for less time than an edge takes. It still passes half the supply at the
    times that are asked for."""
    points = access._wave([access.Op(0)] * 3, lambda op: 1, 700, setup, hold, slew=100, first=400)
    times, levels = zip(*points)
    assert list(times) == sorted(times) and max(levels) == pytest.approx(top)
    w = access._Waves([[t * 1e-12, v] for t, v in points], ["in"])
    for rising, x in ((True, -setup), (False, hold)):
        assert w.crossings("in", 0.5, rising, 0, 3000) == pytest.approx([400 + 700 * i + x for i in range(3)])


def test_search_finds_the_shortest_time_that_works(monkeypatch):
    """Or says that there is none in its range, instead of returning where it started."""
    monkeypatch.setattr(constraints, "front", lambda m, names: None)

    def search(shortest: float) -> float:
        monkeypatch.setattr(constraints, "_run", lambda f, setup, offsets, *_: {
            n: [i == 0 or x >= shortest for i, x in enumerate(xs)] for n, xs in offsets.items()})
        return constraints.search(None, ("we_in",), None, "TT", 0.7, 25, 80, 80, 600)["we_in"]

    assert 20 <= search(20) <= 20 + constraints.STEP
    for shortest, complaint in ((1000, "where the search starts"), (-1000, "still works")):
        with pytest.raises(RuntimeError, match=complaint):
            search(shortest)


def test_corners_are_in_order(results):
    ss, tt, ff = (results[c.process] for c in CORNERS)
    for a, b in ((ss, tt), (tt, ff)):
        assert all(x > y for r, s in zip(a["clk_to_out"], b["clk_to_out"]) for x, y in zip(r, s))
        assert a["min_period"] > b["min_period"]
        assert all(a["cycle_energy"][k] < b["cycle_energy"][k] for k in views.CYCLES)
    assert min(ss["leakage"], ff["leakage"]) > tt["leakage"]


def test_margins_cover_what_they_are_for(results):
    for corner, r in results.items():
        table, direct = r["checks"]["slowest slew and largest load"]
        assert table == pytest.approx(direct, abs=3), corner  # the table is a sum of two changes
        nominal, slow = r["checks"]["slow wires"]
        assert nominal < slow < characterized.DELAY * nominal, corner
        assert characterized.CONSTRAINT >= characterize.SPARE
        for kind in ("setup", "hold"):
            for pin in INPUTS:
                nominal, slow = r["checks"][f"{kind} of {pin}, slow wires"]
                assert slow < nominal + characterized.CONSTRAINT, (corner, kind, pin)


@needs_sim
def test_macro_works_with_the_times_in_the_views(macro, described):
    """All inputs are right only from their setup time before to their hold time after an edge, and the cycle is the
    shortest one. That works even with the slowest wires. With 15 ps or 12 % less than what the search found, something
    has to go wrong."""
    ly, built = macro
    models = {level: extracted.model(built, ly, level=level) for level in ("nominal", "high")}
    ops, memory = characterize._sequence(models["nominal"])

    def run(process: str, level: str, less: str) -> tuple[access.Result, float]:
        c, t = next(c for c in CORNERS if c.process == process), described[process].timing
        times = {kind: {n: 1000 * t.constraint(kind, n)[AT][AT] - (characterized.CONSTRAINT + 15) * (less == kind)
                        for n in INPUTS} for kind in ("setup", "hold")}
        cycle = 1000 * t.min_period * (0.88 / characterized.PERIOD if less == "period" else 1)
        r = extracted.simulate(models[level], ops, cycle=cycle, memory=dict(memory), clk_slew=80, slew=80,
                               loads=(LOAD,) * 8, **times, **characterize._settings(c))
        return r, 1000 * t.clk_to_out[SLEWS.index(80.0)][characterize.LOADS.index(LOAD)]

    cases = [*((c.process, "high", "") for c in CORNERS), ("TT", "nominal", ""),
             *(("TT", "nominal", less) for less in ("setup", "hold", "period"))]
    with ThreadPoolExecutor(characterized.JOBS) as pool:
        found = dict(zip(cases, pool.map(lambda case: run(*case), cases)))
    for case, (r, promised) in found.items():
        slowest = max((c.delay for c in r.cycles[1:] if c.delay), default=0.0)
        good = characterize._right(r) and slowest < promised
        assert good == (not case[2]), (case, promised, r)
        if case == ("TT", "nominal", ""):
            assert slowest == pytest.approx(promised / characterized.DELAY, rel=0.03)
