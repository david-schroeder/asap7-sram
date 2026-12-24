"""Wire capacitance tables from OpenROAD-flow-scripts, flow/platforms/asap7/rcx_patterns.rules.

A row is `spacing  coupling  ground  resistance`, in um, pF/um and kohm/um, and each value counts for one
side of a wire of minimum width. `OVER n` means a plane on metal n below (0 is the substrate), `UNDER n` a
plane on metal n above with the substrate below, `OVER n UNDER m` both. OpenRCX run on wires drawn for the
purpose reproduces this reading, see tests/test_pex.py. A last row with zero coupling is a wire
without a neighbour. The resistance column is not used: 30 ohm/um is close to bulk copper, which an 18 x 36 nm
wire cannot have.
"""
import os
from bisect import bisect_left
from functools import lru_cache
from pathlib import Path

ORFS = Path(os.environ.get("ORFS_ROOT", Path.home() / "work" / "tools" / "ORFS"))
RULES = Path(os.environ.get("ASRAM_RCX_RULES", ORFS / "flow" / "platforms" / "asap7" / "rcx_patterns.rules"))
WIDTH = {1: 18, 2: 18, 3: 18, 4: 24}  # nm, the only width in the tables


def available() -> bool:
    return RULES.exists()


@lru_cache
def _load() -> dict[tuple[int, int, int | None], list[tuple[float, float, float]]]:
    """(metal, metal below, metal above) -> [(spacing nm, coupling, ground)] with fF/um, per side."""
    if not available():
        raise FileNotFoundError(f"{RULES} not found; set ORFS_ROOT or ASRAM_RCX_RULES")
    tables, rows = {}, None
    for line in RULES.read_text().splitlines():
        tok = line.split()
        if tok[:1] == ["Metal"] and "RESOVER" not in line and "DIAG" not in line:
            words = tok[2:]
            rows = None
            if len(words) in (2, 4) and words[0] in ("OVER", "UNDER"):
                pairs = dict(zip(words[::2], map(int, words[1::2])))
                rows = tables.setdefault((int(tok[1]), pairs.get("OVER", 0), pairs.get("UNDER")), [])
        elif tok[:1] == ["Metal"]:
            rows = None
        elif rows is not None and len(tok) == 4 and tok[0][0].isdigit():
            rows.append((float(tok[0]) * 1000, float(tok[1]) * 1000, float(tok[2]) * 1000))
    return tables


def side(metal: int, below: int, above: int | None, spacing: float | None) -> tuple[float, float]:
    """(coupling, ground) in fF/um for one side of a wire whose neighbour is `spacing` nm away."""
    rows = _load()[metal, below, above]
    if spacing is None or spacing >= rows[-1][0]:
        return 0.0, rows[-1][2]
    if spacing <= rows[0][0]:
        return rows[0][1] * rows[0][0] / max(spacing, 1.0), rows[0][2]
    i = bisect_left(rows, (spacing,))
    (s0, c0, g0), (s1, c1, g1) = rows[i - 1], rows[i]
    t = (spacing - s0) / (s1 - s0)
    return c0 + t * (c1 - c0), g0 + t * (g1 - g0)


def share_below(metal: int, below: int, above: int | None, spacing: float | None) -> float:
    """Part of the ground value that goes down; the rest goes to the plane above."""
    if above is None:
        return 1.0
    down = side(metal, below, None, spacing)[1]
    up = max(side(metal, 0, above, spacing)[1] - side(metal, 0, None, spacing)[1], 0.0)
    return down / (down + up)


def reach(metal: int) -> float:
    """nm from which a wire still counts as covered by another."""
    return _load()[metal, 0, None][-1][0]
