"""Where external files and tools live. Everything can be overridden by environment variable."""
import os
import shutil
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
BUILD = Path(os.environ.get("ASRAM_BUILD", REPO / "build"))
DRC_DECK = REPO / "decks" / "asap7.drc"

ASAP7 = Path(os.environ.get("ASAP7_ROOT", Path.home() / "asap7"))
PDK = ASAP7 / "asap7_pdk_r1p7"
STDCELL = ASAP7 / "asap7sc7p5t_28"
# OpenROAD-flow-scripts: wire capacitance tables for pex/, and the views of a macro are checked against it
ORFS = Path(os.environ.get("ORFS") or next(
    (p for p in (Path.home() / "OpenROAD-flow-scripts", Path.home() / "work" / "tools" / "ORFS") if p.exists()),
    Path.home() / "OpenROAD-flow-scripts"))

_TOOLS = {
    "klayout": ("KLAYOUT", []),
    "ngspice": ("NGSPICE", []),
    "openvaf": ("OPENVAF", ["openvaf-r", str(Path.home() / "openvaf" / "openvaf-r")]),
}


def find_tool(name: str) -> str | None:
    env, extra = _TOOLS[name]
    for cand in [os.environ.get(env), name, *extra]:
        if cand and (path := shutil.which(cand)):
            return path
    return None


def tool(name: str) -> str:
    path = find_tool(name)
    if path is None:
        raise FileNotFoundError(f"{name} not found; put it on PATH or set {_TOOLS[name][0]}")
    return path
