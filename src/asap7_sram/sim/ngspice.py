"""Run an ngspice deck and return the columns written by wrdata."""
import subprocess
import tempfile
from pathlib import Path

from .. import config
from . import models


ROOM = 27.0  # C, where the transistor cards are nominal and ngspice simulates without being told


def run(circuit: str, sweeps: dict[str, tuple[str, list[str]]], corner: str = "TT",
        timeout: float = 60, temperature: float = ROOM) -> dict[str, list[list[float]]]:
    """`sweeps` maps a result name to (analysis command, vectors to save). Each result is a list
    of rows [sweep value, vector 0, vector 1, ...]."""
    # ngspice's own start file may ask for 8 threads, which only slows down several runs at the same time
    control = [f"pre_osdi {models.osdi()}", "pre_set num_threads=1"]
    for name, (analysis, vectors) in sweeps.items():
        control += [analysis, f"wrdata {name}.txt {' '.join(vectors)}"]
    deck = "\n".join(["* asap7-sram", f".include {models.cards(corner)}", f".temp {temperature}", circuit,
                      ".control", *control, "quit", ".endc", ".end", ""])
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "deck.cir").write_text(deck)
        proc = subprocess.run([config.tool("ngspice"), "-b", "deck.cir"], cwd=tmp,
                              capture_output=True, text=True, timeout=timeout)
        out = {}
        for name in sweeps:
            path = Path(tmp) / f"{name}.txt"
            if not path.exists():
                raise RuntimeError(f"ngspice wrote no {name}:\n{proc.stdout[-2000:]}\n{proc.stderr[-2000:]}")
            rows = [[float(x) for x in ln.split()] for ln in path.read_text().splitlines()]
            # wrdata repeats the sweep column before every vector
            out[name] = [[r[0], *r[1::2]] for r in rows]
        return out
