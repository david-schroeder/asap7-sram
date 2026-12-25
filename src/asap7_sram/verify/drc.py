"""Run the DRC deck and read back its markers."""
import re
import subprocess
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from .. import config


@dataclass(frozen=True)
class Marker:
    rule: str
    bbox: tuple[float, float, float, float]  # nm


def run(gds: Path, timeout: float = 3600) -> list[Marker]:  # a macro of 43 x 34 um can take over ten minutes
    gds = gds.resolve()  # klayout takes relative paths from the input file's folder
    report = gds.with_suffix(".lyrdb")
    report.unlink(missing_ok=True)
    proc = subprocess.run(
        [config.tool("klayout"), "-b", "-r", str(config.DRC_DECK),
         "-rd", f"in_gds={gds}", "-rd", f"report_file={report}"],
        capture_output=True, text=True, timeout=timeout)
    if proc.returncode or not report.exists():
        raise RuntimeError(f"DRC failed on {gds}:\n{proc.stdout[-2000:]}\n{proc.stderr[-2000:]}")
    return _parse(report)


def _parse(report: Path) -> list[Marker]:
    out = []
    root = ET.parse(report).getroot()
    top = root.findtext("top-cell")
    for item in root.iter("item"):
        if item.findtext("cell") != top:
            # its coordinates would be the leaf cell's, and `interior` would misplace it
            raise ValueError(f"marker in cell {item.findtext('cell')}, expected only {top}")
        kind, _, coords = item.find("values/value").text.partition(":")
        if kind.strip() not in ("polygon", "edge", "edge-pair", "box"):
            raise ValueError(f"unexpected marker type {kind!r} in {report}")
        v = [1000 * float(x) for x in re.findall(r"-?\d+(?:\.\d+)?(?:e-?\d+)?", coords)]
        xs, ys = v[0::2], v[1::2]
        out.append(Marker(item.findtext("category").strip("'"),
                          (min(xs), min(ys), max(xs), max(ys))))
    return out


def interior(markers: list[Marker], width: float, height: float, margin: float) -> list[Marker]:
    """Markers that reach into the core of a (0, 0, width, height) block, `margin` nm in."""
    return [m for m in markers
            if m.bbox[2] > margin and m.bbox[0] < width - margin
            and m.bbox[3] > margin and m.bbox[1] < height - margin]


def summary(markers: list[Marker]) -> str:
    if not markers:
        return "clean"
    counts = Counter(m.rule for m in markers).most_common()
    return ", ".join(f"{rule}: {n}" for rule, n in counts)
