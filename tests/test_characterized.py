"""The timing and power in the views: they belong to the macro that is built, a change of anything they depend on is
noticed, and the whole macro works with exactly the times that the views promise, but not with shorter ones. All
macros that have results are tested."""
import json
import re
from argparse import Namespace
from concurrent.futures import ThreadPoolExecutor

import pytest
from conftest import needs_pdk, needs_sim, without

from asap7_sram import characterized, cli, geom, macro_layout, views
from asap7_sram.macro_layout import openroad
from asap7_sram.pex import tables
from asap7_sram.sim import assembled, characterize, constraints, cycles, extracted
from asap7_sram.sim.characterize import CONSTRAINT_SLEWS, CORNERS, LOAD, SLEWS

pytestmark = [needs_pdk, pytest.mark.skipif(not openroad.available(), reason="openroad not on PATH"),
              pytest.mark.skipif(not tables.available(), reason="capacitance tables not found, set ORFS")]
AT = CONSTRAINT_SLEWS.index(80.0)


@pytest.fixture(scope="module", params=sorted(p.stem for p in characterized.FOLDER.glob("*.json")))
def macro(request):
    """As `asram macro` builds it, by its name."""
    words, bits, _, mask, rvt = re.fullmatch(r"asram_(\d+)x(\d+)(_m(\d+))?(_rvt)?", request.param).groups()
    ly = geom.new_layout()
    args = cli.parser().parse_args(["macro", "--words", words, "--bits", bits, *(["--mask", mask] if mask else []),
                                    *(["--rvt"] if rvt else [])])
    built = cli._build_macro(ly, args)
    assert built.cell.name == request.param
    return ly, built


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

    for shapes, same in ((without(ly, built.cell, "m4"), True),
                         (without(ly, built.cell, "m4", built.pins["clk"][0]), False)):
        assert (characterized.digest(characterized._shapes(*shapes)) == prints["layout"]) == same

    code = "def f():\n    return 1\n"
    assert characterized._code('def f():\n    """One."""\n    return 1  # really\n') == characterized._code(code)
    assert characterized._code(code.replace("1", "2")) != characterized._code(code)

    path = tmp_path / "x.json"
    monkeypatch.setattr(characterized, "file", lambda _: path)
    with pytest.raises(characterized.Stale, match="has not been characterized"):
        characterized.views_of(built, ly)
    path.write_text(json.dumps({"fingerprint": prints | {"layout": "", "sim/cycles.py": ""}, "corners": {}}))
    with pytest.raises(characterized.Stale, match="another layout, sim/cycles.py$"):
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
    points = cycles.wave([cycles.Op(0)] * 3, lambda op: 1, 700, setup, hold, slew=100, first=400)
    times, levels = zip(*points)
    assert list(times) == sorted(times) and max(levels) == pytest.approx(top)
    w = cycles.Waves([[t * 1e-12, v] for t, v in points], ["in"])
    for rising, x in ((True, -setup), (False, hold)):
        assert w.crossings("in", 0.5, rising, 0, 3000) == pytest.approx([400 + 700 * i + x for i in range(3)])


def test_search_finds_the_shortest_time_that_works(monkeypatch):
    """Or says that there is none in its range, instead of returning where it started."""
    monkeypatch.setattr(constraints, "front", lambda m, name, apart: Namespace(pins={name: ()}))

    def search(shortest: float, guess: tuple[float, float] | None = None) -> float:
        monkeypatch.setattr(constraints, "_run", lambda f, setup, offsets, *_: {
            n: [i == 0 or x >= shortest for i, x in enumerate(xs)] for n, xs in offsets.items()})
        return constraints.search(None, "we_in", None, "TT", 0.7, 25, 80, 80, 600, guess=guess)["we_in"]

    for guess in (None, *((x, off) for x in (20, 23, 10, 70, -90, 500) for off in (characterize.NEAR, 50))):
        assert 20 <= search(20, guess) <= 20 + constraints.STEP, guess  # also with a wrong guess
        for shortest, complaint in ((1000, "where the search starts"), (-1000, "still works")):
            with pytest.raises(RuntimeError, match=complaint):
                search(shortest, guess)


def test_corners_are_in_order(results):
    ss, tt, ff = (results[c.process] for c in CORNERS)
    for a, b in ((ss, tt), (tt, ff)):
        assert all(x > y for r, s in zip(a["clk_to_out"], b["clk_to_out"]) for x, y in zip(r, s))
        assert a["min_period"] > b["min_period"]
        assert all(a["cycle_energy"][k] < b["cycle_energy"][k] for k in views.CYCLES)
    # At 100 °C everything leaks most. FF is colder than TT and has a higher voltage. For LVT transistors the first
    # counts more, for those of the cells it can be the second: in the libraries of the standard cells, inverters leak
    # 0.45 (LVT) to 1.7 times (SRAM) as much at FF as at TT
    assert ss["leakage"] > max(tt["leakage"], ff["leakage"])
    assert 0.45 < ff["leakage"] / tt["leakage"] < 1.7


def test_margins_and_slow_wires_are_as_described(macro, results):
    """The margin on delays does not cover the slowest wires, and that on setup and hold does, except for the hold time
    of wd_in in macros of several arrays. characterized/ and the README say by how much they exceed it."""
    large = not isinstance(macro[1], macro_layout.MacroLayout)
    for corner, r in results.items():
        table, direct = r["checks"]["slowest slew and largest load"]
        assert table == pytest.approx(direct, abs=3), corner  # the table is a sum of two changes
        nominal, slow = r["checks"]["slow wires"]
        assert slow > characterized.DELAY * nominal, corner
        assert slow / nominal == pytest.approx(1.145, abs=0.015), corner
        assert characterized.CONSTRAINT >= characterize.SPARE
        order = dict(r["checks"]["order of the control lines"])
        # In the extracted layout the precharge starts up to 4 ps before the write mux is off at FF. The cell has been
        # written and its wordline closed long before, so this only costs some current
        assert order.pop("write mux off before precharge on") > -5, corner
        assert min(order.values()) > 0, corner
        for kind in ("setup", "hold"):
            for pin in r["setup"]:
                nominal, slow = r["checks"][f"{kind} of {pin}, slow wires"]
                more = 16 if large and (kind, pin) == ("hold", "wd_in") else characterized.CONSTRAINT
                assert slow < nominal + more, (corner, kind, pin)


@needs_sim
def test_macro_works_with_the_times_in_the_views(macro, described, results):
    """All inputs are right only from their setup time before to their hold time after an edge, and the cycle is the
    shortest one. That works at every corner, in the array that gets clk first and in the one that gets it last. With
    15 ps or 12 % less than what the search found, something has to go wrong.

    With the slowest wires the cycle and the delay have to be longer than in the views, by what "slow wires" in the
    results says, and setup and hold as long as they say there if that is more. Large arrays are simulated with their
    first and last bit."""
    ly, built = macro
    models = {}
    for level in ("nominal", "high"):
        blocks = assembled.blocks(built, ly, level)
        for place, m in (("first", blocks[0].near), ("last", blocks[-1].far)):
            models[level, place] = m if len(m.bits) <= 8 else extracted.few(m, (m.bits[0], m.bits[-1]))

    def longer(process: str, level: str) -> float:
        nominal, slow = results[process]["checks"]["slow wires"]
        return slow / nominal if level == "high" else 1.0

    def run(process: str, level: str, less: str, place: str) -> tuple[bool, float, cycles.Result]:
        c, t = next(c for c in CORNERS if c.process == process), described[process].timing
        times = {kind: {n: 1000 * t.constraint(kind, n)[AT][AT] - (characterized.CONSTRAINT + 15) * (less == kind)
                        for n in t.setup} for kind in ("setup", "hold")}
        if level == "high":
            checks = results[process]["checks"]
            times = {kind: {n: max(x, checks[f"{kind} of {n}, slow wires"][1]) for n, x in of.items()}
                     for kind, of in times.items()}
        cycle = 1000 * t.min_period * longer(process, level) * (0.88 / characterized.PERIOD if less == "period" else 1)
        m = models[level, place]
        ops, memory = characterize._sequence(m)
        r = extracted.simulate(m, ops, cycle=cycle, memory=memory, clk_slew=80, slew=80, loads=(LOAD,) * len(m.bits),
                               **times, **characterize._settings(c))
        slowest = max((c.delay for c in r.cycles[1:] if c.delay), default=0.0)
        return characterize._right(r), slowest, r

    cases = [*((c.process, level, "") for level in ("nominal", "high") for c in CORNERS),
             *(("TT", "nominal", less) for less in ("setup", "hold", "period"))]
    places = ("first",) if isinstance(built, macro_layout.MacroLayout) else ("first", "last")
    with ThreadPoolExecutor(characterized.JOBS) as pool:
        jobs = {(case, place): pool.submit(run, *case, place) for case in cases for place in places}
        found = {k: f.result() for k, f in jobs.items()}
    for case in cases:
        process, level, less = case
        outcomes = [found[case, place] for place in places]
        clk_to_out = described[process].timing.clk_to_out
        promised = 1000 * clk_to_out[SLEWS.index(80.0)][characterize.LOADS.index(LOAD)] * longer(process, level)
        slowest = max(delay for _, delay, _ in outcomes)
        good = all(right for right, *_ in outcomes) and slowest < promised
        assert good == (not less), (case, promised, outcomes)
        if not less:
            assert slowest == pytest.approx(promised / characterized.DELAY, rel=0.03), case
