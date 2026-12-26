"""What the views say about the timing and power of a macro: the results of sim/characterize.py from the file that
keeps them, with margins on top.

There is one file for each macro, next to this one. It also has a fingerprint of everything that the results depend
on, part by part: the shapes of the layout, the transistor cards, the capacitance tables, the offset of the sense
amplifiers, and the code that extracts and simulates. `views_of` refuses results with another fingerprint. Margins are
not part of it, because the file has the results without them.
"""
import ast
import hashlib
import json
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

import klayout.db as kdb

from .. import config, macro_layout, tech, views
from ..macro_layout import MacroLayout
from ..macro_layout.assembly import Assembly
from ..pex import tables
from ..sim import characterize, models
from ..sim.path import OFFSET
from ..verify import lvs
from .jobs import Jobs

FOLDER = Path(__file__).parent
JOBS = 3  # simulations at a time, so that the machine stays usable

# --- margins ------------------------------------------------------------------------------------------------
# Already in the simulations: the sense amplifiers have an offset of path.OFFSET against them, the worst data and
# bits count, and what is searched for errs on the safe side by the step of the search. Wires are nominal, like those in
# the libraries of the standard cells, which have no margin for them either.
#
# DELAY and PERIOD are a judgement. They are meant to cover the error of the extraction and of the simulation, such as
# that of simulating only some of the bits: with all 14 bits of an array with 64 rows an access takes 0.8 % longer than
# with one of them and the others as loads. They do not cover
#   * the slowest wires, with every value in pex/process.py at its high setting at once. Several of these settings are
#     assumptions of this project. An access then takes 13 % (SS) to 16 % (FF) longer. "checks" in each file has this.
#   * the drop on the supply wires
#   * mismatch besides path.OFFSET
# CONSTRAINT covers the interpolation between CONSTRAINT_SLEWS and, in 64 x 8, the slowest wires at the same time. For
# slews of 20 and 40 ps the interpolated times there are up to 1.9 ps too short, for 160 ps up to 5.8 ps. The slowest
# wires make setup and hold up to 8.7 ps longer, and in 256 x 23 up to 10.2 ps. In larger macros CONSTRAINT may not
# cover them for the hold time of wd_in, where clk has much longer wires than the input: with the control logic before
# this one that was 14.5 ps in 256 x 57 at SS. Nor does it cover supply drop and mismatch.
DELAY = 1.05  # times the delay and slew of the outputs
PERIOD = 1.05  # times the shortest cycle and the shortest time that clk is high or low
CONSTRAINT = 12.0  # ps on every setup and hold time


class Stale(Exception):
    """There are no results that belong to this macro."""


def views_of(built: MacroLayout | Assembly, layout: kdb.Layout) -> list[views.Macro]:
    """A description of the macro at each corner that is complete. Raises Stale without up-to-date results."""
    path = file(built)
    if not path.exists():
        raise Stale(f"{built.cell.name} has not been characterized")
    if not tables.available():
        raise Stale(f"{tables.RULES} is missing, so nobody knows whether the results are up to date")
    data = json.loads(path.read_text())
    now, then = fingerprint(built, layout), data["fingerprint"]
    changed = [part for part in now | then if now.get(part) != then.get(part)]
    if changed:
        raise Stale(f"{built.cell.name} was characterized with another {', '.join(changed)}")
    return [describe(macro_layout.description(built), c, data["corners"][c.process]) for c in characterize.CORNERS
            if c.process in data["corners"]]


def describe(macro: views.Macro, c: characterize.Corner, r: dict) -> views.Macro:
    """The macro with the results `r` of one corner, in the units of the views and with margins."""
    def ns(ps: float) -> float:
        return round(ps / 1000, 5)

    def constraint(kind: str) -> dict[str, views.Table]:
        return {n: tuple(tuple(ns(x + CONSTRAINT) for x in row) for row in table) for n, table in r[kind].items()}

    def scaled(values: dict[str, float]) -> dict[str, float]:
        return {k: round(v / 1000, 8) for k, v in values.items()}

    caps = scaled(r["caps"])
    timing = views.Timing(
        slews=tuple(map(ns, characterize.SLEWS)), loads=tuple(round(x / 1000, 8) for x in characterize.LOADS),
        clk_to_out=tuple(tuple(ns(DELAY * x) for x in row) for row in r["clk_to_out"]),
        out_slew=tuple(ns(DELAY * x) for x in r["out_slew"]), setup=constraint("setup"), hold=constraint("hold"),
        min_period=ns(PERIOD * r["min_period"]), constraint_slews=tuple(map(ns, characterize.CONSTRAINT_SLEWS)),
        min_high=ns(PERIOD * r["min_high"]), min_low=ns(PERIOD * r["min_low"]))
    power = views.Power(r["leakage"], scaled(r["cycle_energy"]), scaled(r["input_energy"]), caps.pop("clk"), caps)
    return replace(macro, timing=timing, power=power, process=c.process, voltage=c.voltage,
                   temperature=c.temperature, made_up=None,
                   note=f"Simulated with extracted wires at {c.process}, {c.voltage:g} V, {c.temperature:g} C, "
                        f"transistor models of a predictive PDK, never measured on silicon")


def run(built: MacroLayout | Assembly, layout: kdb.Layout, log: Callable[[str], None] = print) -> Path:
    """Characterize the macro and write its file, which has every corner as soon as it is complete, TT first. This runs
    the steps of steps.py and keeps their files in the build folder. After an interruption, a second call only does
    the steps that are not finished. In these, and after a change of the code that leaves the circuits as they were,
    finished simulations are not repeated either, see sim/ngspice.py."""
    from .. import steps  # which needs this module

    folder, prints = config.BUILD / "characterize" / built.cell.name, fingerprint(built, layout)
    models, worst, path = folder / "models.pickle", folder / "worst.json", file(built)
    jobs, writing = Jobs(JOBS, log), threading.Lock()
    if not steps.belongs(models, prints):
        steps.extract(built, layout, models)
    if not steps.belongs(worst, prints):
        steps.survey(models, worst, jobs, log)
    order = sorted((c.process for c in characterize.CORNERS), key=lambda process: process != "TT")
    parts = {process: folder / f"{process}.json" for process in order}

    def corner(rank: int) -> None:
        process = order[rank]
        if not steps.belongs(parts[process], prints):
            steps.corner(models, worst, process, parts[process], jobs, log, rank)
        with writing:
            steps.combine([part for part in parts.values() if steps.belongs(part, prints)], path)

    with ThreadPoolExecutor(len(order)) as pool:
        for done in [pool.submit(corner, rank) for rank in range(len(order))]:
            done.result()
    return path


def file(built: MacroLayout | Assembly) -> Path:
    return FOLDER / f"{built.cell.name}.json"


def result(c: characterize.Corner, measured: dict) -> dict:
    """What the file of the macro has of one corner, from what characterize.measure says."""
    return {"conditions": asdict(c), **_rounded(measured)}


def _rounded(x):
    if isinstance(x, dict):
        return {k: _rounded(v) for k, v in x.items()}
    return [_rounded(v) for v in x] if isinstance(x, list) else float(f"{x:.4g}")


def text(x, indent: int = 0) -> str:
    """JSON with one line for each row of a table."""
    if not isinstance(x, dict) or not x:
        return json.dumps(x)
    pad = " " * (indent + 1)
    lines = ",\n".join(f"{pad}{json.dumps(k)}: {text(v, indent + 1)}" for k, v in x.items())
    return f"{{\n{lines}\n{' ' * indent}}}"


# --- fingerprint --------------------------------------------------------------------------------------------

_CODE = ("pex/extract.py", "pex/process.py", "pex/reduce.py", "pex/tables.py", "sim/assembled.py",
         "sim/characterize.py", "sim/constraints.py", "sim/cycles.py", "sim/extracted.py", "sim/ngspice.py")


def fingerprint(built: MacroLayout | Assembly, layout: kdb.Layout) -> dict[str, str]:
    return {"layout": digest(_shapes(layout, built.cell)), **surroundings()}


def surroundings() -> dict[str, str]:
    """The fingerprint without the layout, which is the same for all macros."""
    parts = {"transistor cards": "".join(models.cards(c.process).read_text() for c in characterize.CORNERS),
             "capacitance table": tables.RULES.read_text(), "sense amplifier offset": str(OFFSET)}
    parts |= {name: _code((FOLDER.parent / name).read_text()) for name in _CODE}
    return {part: digest(text) for part, text in parts.items()}


def digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def _shapes(layout: kdb.Layout, top: kdb.Cell) -> str:
    """All polygons of each layer, merged and sorted, whatever the hierarchy."""
    copy, cell = lvs.flat_copy(layout, top)
    regions = {name: kdb.Region(cell.shapes(copy.layer(*layer))).merged() for name, layer in tech.LAYERS.items()}
    return "\n".join(f"{name} " + " ".join(sorted(map(str, region.each()))) for name, region in regions.items())


def _code(text: str) -> str:
    """Python without comments and docstrings, which change nothing."""
    tree = ast.parse(text)
    for node in ast.walk(tree):
        if (isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef)) and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)):
            node.body = node.body[1:]
    return ast.dump(tree)
