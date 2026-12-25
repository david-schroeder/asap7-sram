"""Run an ngspice deck and return the columns written by wrdata.

Runs that take long can be kept in build/, under a hash of all that goes into them: the circuit, the analysis, the
transistor cards and the compiled transistor model. Another version of ngspice is not noticed.
"""
import gzip
import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path

from .. import config
from . import models

ROOM = 27.0  # C, where the transistor cards are nominal and ngspice simulates without being told
FOLDER = config.BUILD / "ngspice"  # of the runs that are kept
MOST = 2e9  # bytes in there. The runs that have not been used for the longest time go first


def run(circuit: str, sweeps: dict[str, tuple[str, list[str]]], corner: str = "TT",
        timeout: float = 60, temperature: float = ROOM, keep: bool = False) -> dict[str, list[list[float]]]:
    """`sweeps` maps a result name to (analysis command, vectors to save). Each result is a list
    of rows [sweep value, vector 0, vector 1, ...]. With `keep` the same run does not take place twice."""
    # ngspice's own start file may ask for 8 threads, which only slows down several runs at the same time
    control = [f"pre_osdi {models.osdi()}", "pre_set num_threads=1"]
    for name, (analysis, vectors) in sweeps.items():
        control += [analysis, f"wrdata {name}.txt {' '.join(vectors)}"]
    deck = "\n".join(["* asap7-sram", f".include {models.cards(corner)}", f".temp {temperature}", circuit,
                      ".control", *control, "quit", ".endc", ".end", ""])
    if not keep:
        return _run(deck, list(sweeps), timeout)
    parts = deck.encode(), models.cards(corner).read_bytes(), Path(models.osdi()).read_bytes()
    kept = FOLDER / f"{hashlib.sha256(b''.join(hashlib.sha256(x).digest() for x in parts)).hexdigest()[:32]}.json.gz"
    try:
        with gzip.open(kept, "rt") as file:
            out = json.load(file)
        os.utime(kept)
    except FileNotFoundError:
        out = _run(deck, list(sweeps), timeout)
        _keep(kept, out)
    return out


def _run(deck: str, names: list[str], timeout: float) -> dict[str, list[list[float]]]:
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "deck.cir").write_text(deck)
        proc = subprocess.run([config.tool("ngspice"), "-b", "deck.cir"], cwd=tmp,
                              capture_output=True, text=True, timeout=timeout)
        out = {}
        for name in names:
            path = Path(tmp) / f"{name}.txt"
            if not path.exists():
                raise RuntimeError(f"ngspice wrote no {name}:\n{proc.stdout[-2000:]}\n{proc.stderr[-2000:]}")
            rows = [[float(x) for x in ln.split()] for ln in path.read_text().splitlines()]
            # wrdata repeats the sweep column before every vector
            out[name] = [[r[0], *r[1::2]] for r in rows]
        return out


def _keep(path: Path, out: dict[str, list[list[float]]]) -> None:
    """Write a result, and remove old ones if there are too many."""
    FOLDER.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=FOLDER, delete=False) as file:
        file.write(gzip.compress(json.dumps(out).encode(), 1))
    os.replace(file.name, path)
    size = 0
    try:
        for old in sorted(FOLDER.glob("*.json.gz"), key=lambda p: p.stat().st_mtime, reverse=True):
            size += old.stat().st_size
            if size > MOST:
                old.unlink()
    except FileNotFoundError:
        pass  # someone else is removing them already
