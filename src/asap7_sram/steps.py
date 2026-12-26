"""Timing and power of a macro in four steps with files in between:

    extract   the layout -> the models of its arrays
    survey    the models -> which array, bits and wires are the worst
    corner    the models and the survey -> all results of one corner
    combine   the corners -> the file in characterized/

`asram characterize` runs them all, see characterized.run. Each can also run in a process of its own, because it takes
nothing from the others but their files. A file appears only when its step is complete, so after an interruption
what is there is valid, and only the rest has to run.

Every file has the fingerprint of characterized/: the layout, and the code, models and tables that the results depend
on. A step raises Stale if its input was made with others than those of today. Whether a file belongs to the layout of
today is what `belongs` tells. The files with models are pickled, so do not open any from somebody else.
"""
import json
import os
import pickle
from collections.abc import Callable, Sequence
from dataclasses import asdict
from pathlib import Path

import klayout.db as kdb

from . import characterized
from .characterized import Stale
from .characterized.jobs import Jobs
from .macro_layout import MacroLayout
from .macro_layout.assembly import Assembly
from .sim import assembled, characterize
from .sim.assembled import Block
from .sim.characterize import CORNERS, Worst

Log = Callable[[str], None]


def extract(built: MacroLayout | Assembly, layout: kdb.Layout, out: Path) -> None:
    """The models of all arrays that differ, with nominal and with the slowest wires."""
    prints = characterized.fingerprint(built, layout)
    models = [assembled.blocks(built, layout, level) for level in ("nominal", "high")]
    _write(out, pickle.dumps(prints) + pickle.dumps(models))


def survey(models: Path, out: Path, jobs: int | Jobs, log: Log = print) -> None:
    """`jobs` is how many simulations run at a time, or who runs them."""
    prints, (nominal, _) = _models(models)
    worst = characterize.survey(nominal, _start(jobs, log, 0, "survey"))
    log(f"{worst}")
    _write(out, _json({"fingerprint": prints, "worst": asdict(worst)}))


def corner(models: Path, worst: Path, process: str, out: Path, jobs: int | Jobs, log: Log = print,
           rank: int = 0) -> None:
    """Everything about the corner "SS", "TT" or "FF". Its simulations wait for those with a lower `rank`, if `jobs` has
    some."""
    c = next(c for c in CORNERS if c.process == process)
    prints, (nominal, high) = _models(models)
    known = _read(worst)
    if known["fingerprint"] != prints:
        raise Stale(f"{worst} belongs to other models than {models}")
    result = characterize.measure(nominal, high, _worst(known["worst"]), c, _start(jobs, log, rank, process))
    _write(out, _json({"fingerprint": prints, "corners": {process: characterized.result(c, result)}}))
    log(f"{process} is complete")


def combine(corners: Sequence[Path], out: Path) -> None:
    """One file with the corners that are given, TT first."""
    parts = [_read(path) for path in corners]
    prints = parts[0]["fingerprint"]
    if any(part["fingerprint"] != prints for part in parts):
        raise Stale(f"{', '.join(map(str, corners))} do not belong together")
    found = {process: r for part in parts for process, r in part["corners"].items()}
    order = sorted((c.process for c in CORNERS if c.process in found), key=lambda process: process != "TT")
    text = characterized.text({"fingerprint": prints, "corners": {process: found[process] for process in order}})
    _write(out, f"{text}\n".encode())


def belongs(path: Path, prints: dict[str, str]) -> bool:
    """Whether there is such a file, made from what has this fingerprint."""
    return path.exists() and _prints(path) == prints


def _start(jobs: int | Jobs, log: Log, rank: int, about: str) -> characterize.Start:
    pool = jobs if isinstance(jobs, Jobs) else Jobs(jobs, log)
    return lambda name, function, *arguments, urgent=False: pool.submit(
        (rank, not urgent), f"{about}, {name}", function, *arguments)


def _prints(path: Path) -> dict[str, str]:
    if path.suffix == ".json":
        return json.loads(path.read_text())["fingerprint"]
    with open(path, "rb") as file:
        return pickle.load(file)


def _check(path: Path) -> dict[str, str]:
    """The fingerprint of a file, if only the layout in it could be another one."""
    prints = _prints(path)
    changed = [part for part, now in characterized.surroundings().items() if prints.get(part) != now]
    if changed:
        raise Stale(f"{path} was made with another {', '.join(changed)}")
    return prints


def _models(path: Path) -> tuple[dict[str, str], list[list[Block]]]:
    prints = _check(path)
    with open(path, "rb") as file:
        pickle.load(file)  # the fingerprint
        return prints, pickle.load(file)


def _read(path: Path) -> dict:
    _check(path)
    return json.loads(path.read_text())


def _worst(data: dict) -> Worst:
    return Worst(data["block"], tuple(data["bits"]), data["split"], tuple(
        {name: {kind: tuple(bits) for kind, bits in kinds.items()} for name, kinds in block.items()}
        for block in data["data"]))


def _json(data: dict) -> bytes:
    return (json.dumps(data, indent=1) + "\n").encode()


def _write(path: Path, data: bytes) -> None:
    """All of it or nothing, also if the process is killed on the way."""
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(f"{path.name}.{os.getpid()}.part")
    part.write_bytes(data)
    part.replace(path)
