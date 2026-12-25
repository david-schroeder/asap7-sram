"""Place and route standard cells with OpenROAD.

It gets its own small technology and cell LEF, written from the design rule manual and the cells' GDS, because
the LEF of the PDK allows vias that the manual does not, and has no room for the half nanometres of our grids.
Everything the router may use is on M2 to M4, one wire width per layer, without bends.
"""
import math
import os
import re
import shutil
import subprocess
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

import klayout.db as kdb

from ..control import OUTPUTS
from ..views import M4_LENGTH, M4_OFFSET, M4_TRACK
from . import stdcells
from .floorplan import CPP, TAP, CellRow, Floorplan, Rect

TRACK = 36  # pitch of M1 to M3
M3_OFFSET = 27  # on the lines that come out of the sense amplifiers
THREADS = 8  # for the router, whose result does not depend on it. That of the placer does, so it gets only one
_UNITS = 4  # per nm
_HALF = {"m2": 9, "m3": 9, "m4": 12}  # half the width of a wire
_VIAS = {"V12": {"m1": (9, 9), "v1": (9, 9), "m2": (14, 9)},  # half width and height; for M1 see stdcells.py
         "V23": {"m2": (14, 9), "v2": (9, 9), "m3": (9, 14)},
         "V34": {"m3": (9, 17), "v3": (9, 12), "m4": (20, 12)}}

_HEADER = """VERSION 5.8 ;
BUSBITCHARS "[]" ;
DIVIDERCHAR "/" ;
"""
# S.1 to S.6 and A.1 of M1 to M3. Tips are always 18 nm wide here, so 31 nm holds between two of them.
_FINE = """LAYER {name}
  TYPE ROUTING ;
  DIRECTION {direction} ;
  PITCH 0.036 ;
  WIDTH 0.018 ;
  SPACING 0.018 ;
  AREA 0.000504 ;
  PROPERTY LEF58_SPACING "SPACING 0.025 ENDOFLINE 0.03625 WITHIN 0 ENDTOEND 0.031 ;" ;
  PROPERTY LEF58_CORNERSPACING "CORNERSPACING CONVEXCORNER CORNERONLY 0.02 WIDTH 0.0 SPACING 0.02 ;" ;
  PROPERTY LEF58_RIGHTWAYONGRIDONLY "RIGHTWAYONGRIDONLY ;" ;
  PROPERTY LEF58_RECTONLY "RECTONLY ;" ;
END {name}
"""
_CUT = "LAYER {name}\n  TYPE CUT ;\n  SPACING 0.018 ;\n  WIDTH 0.018 ;\nEND {name}\n"
_TECH = f"""{_HEADER}UNITS
  DATABASE MICRONS {1000 * _UNITS} ;
END UNITS
MANUFACTURINGGRID {0.001 / _UNITS} ;
PROPERTYDEFINITIONS
  LAYER LEF58_SPACING STRING ;
  LAYER LEF58_CORNERSPACING STRING ;
  LAYER LEF58_EOLKEEPOUT STRING ;
  LAYER LEF58_RECTONLY STRING ;
  LAYER LEF58_RIGHTWAYONGRIDONLY STRING ;
  LAYER LEF58_CUTCLASS STRING ;
END PROPERTYDEFINITIONS
LAYER M1
  TYPE ROUTING ;
  DIRECTION VERTICAL ;
  PITCH 0.036 ;
  WIDTH 0.018 ;
  SPACING {0.001 / _UNITS} ;
END M1
{_CUT.format(name="V1")}{_FINE.format(name="M2", direction="HORIZONTAL")}{_CUT.format(name="V2")}\
{_FINE.format(name="M3", direction="VERTICAL")}LAYER V3
  TYPE CUT ;
  SPACING 0.034 ;
  WIDTH 0.018 ;
  PROPERTY LEF58_CUTCLASS "CUTCLASS V3 WIDTH 0.018 LENGTH 0.024 CUTS 1 ;" ;
END V3
LAYER M4
  TYPE ROUTING ;
  DIRECTION HORIZONTAL ;
  PITCH 0.048 ;
  WIDTH 0.024 ;
  AREA {M4_LENGTH * 24 / 1e6:.6f} ;
  SPACINGTABLE PARALLELRUNLENGTH 0.0 WIDTH 0.0 0.024 WIDTH 0.025 0.072 ;
  PROPERTY LEF58_SPACING "SPACING 0.024 ENDOFLINE 0.025 WITHIN 0.04 ENDTOEND 0.04 ;" ;
  PROPERTY LEF58_CORNERSPACING "CORNERSPACING CONVEXCORNER CORNERONLY 0.048 WIDTH 0.0 SPACING 0.04 ;" ;
  PROPERTY LEF58_EOLKEEPOUT "EOLKEEPOUT 0.025 EXTENSION 0.048 0.02425 0.048 CORNERONLY ;" ;
  PROPERTY LEF58_RIGHTWAYONGRIDONLY "RIGHTWAYONGRIDONLY ;" ;
  PROPERTY LEF58_RECTONLY "RECTONLY ;" ;
END M4
"""


@dataclass
class Net:
    ends: list[tuple[str, str]] = field(default_factory=list)  # (cell instance, pin)
    pin: tuple[str, Rect] | None = None  # metal and shape at which the net leaves the cells
    more: list[tuple[str, Rect]] = field(default_factory=list)  # further lines of the data path on this net

    def pins(self, name: str) -> dict[str, tuple[str, Rect]]:
        """All of them, by names for the router."""
        return {f"{name}{f'__{k}' * (k > 0)}": p for k, p in enumerate([self.pin, *self.more] if self.pin else [])}


@dataclass(frozen=True)
class Site:
    """Where a cell instance is."""
    row: int  # index in Floorplan.cell_rows
    x: float
    mirrored: bool  # left and right

    def orient(self, row: CellRow) -> str:
        return {(False, False): "N", (False, True): "FS", (True, False): "FN", (True, True): "S"}[
            self.mirrored, row.flipped]


@dataclass
class Wire:
    """The router's part of a net."""
    shapes: list[tuple[str, Rect]] = field(default_factory=list)  # metal and vias
    length: dict[str, float] = field(default_factory=dict)  # nm of centre line on each metal


class NoRoom(RuntimeError):
    """The cells or their wires do not fit. Another placement or one more cell row may help."""


# What OpenROAD says then: the cells need more than all rows, a cell finds no place, a wire finds no way
_NO_ROOM = tuple(f"[ERROR {code}]" for code in ("GPL-0301", "DPL-0036", "DRT-0255"))


def available() -> bool:
    return _tool() is not None


def _tool() -> str | None:
    return shutil.which(os.environ.get("OPENROAD") or "openroad")


def _run(folder: Path, name: str, script: str, threads: int) -> None:
    if (tool := _tool()) is None:
        raise FileNotFoundError("openroad not found; put it on PATH or set OPENROAD")
    (folder / f"{name}.tcl").write_text(script)
    log = folder / f"{name}.log"
    with log.open("w") as out:
        code = subprocess.run([tool, "-exit", "-no_splash", "-no_init", "-threads", str(threads), f"{name}.tcl"],
                              cwd=folder, stdout=out, stderr=subprocess.STDOUT).returncode
    text = log.read_text()
    if errors := [line for line in text.splitlines() if line.startswith(_NO_ROOM)]:
        raise NoRoom(f"{errors[0]}, see {log}")
    if code or "[ERROR" in text:
        raise RuntimeError(f"OpenROAD failed, see {log}:\n{text[-2000:]}")


def place(folder: Path, plan: Floorplan, cells: dict[str, str], nets: dict[str, Net], fixed: dict[str, Site],
          rows: dict[int, float], density: float, seed: int) -> dict[str, Site]:
    """Sites for all cells that are not in `fixed`, in the given cell rows from the given x on."""
    _write_lef(folder, cells)
    _write_def(folder / "place.def", plan, cells, nets, fixed, rows=rows)
    _run(folder, "place", f"""read_lef tech.lef
read_lef cells.lef
read_def place.def
global_placement -skip_io -density {density}
detailed_placement
improve_placement -random_seed {seed}
optimize_mirroring
write_def placed.def
""", threads=1)
    index = {row.y: k for k, row in enumerate(plan.cell_rows)}
    out = dict(fixed)
    for name, x, y, orient in re.findall(r"^\s*- (\S+) \S+ .*?\+ PLACED \( (\d+) (\d+) \) (\w+)",
                                         (folder / "placed.def").read_text(), re.M):
        out[name] = Site(index[int(y) / _UNITS], int(x) / _UNITS, orient in ("FN", "S"))
    if missing := cells.keys() - out.keys():
        raise RuntimeError(f"OpenROAD did not place {sorted(missing)}, see {folder / 'placed.def'}")
    return out


def route(folder: Path, plan: Floorplan, cells: dict[str, str], nets: dict[str, Net], sites: dict[str, Site],
          supplies: Iterable[tuple[str, str, Rect]], iterations: int) -> dict[str, Wire]:
    """Wires between the cells and the pins. `supplies` are shapes (net, metal, rectangle) in the way: those of the
    supplies and of nets that are finished."""
    _write_lef(folder, cells)
    _write_def(folder / "route.def", plan, cells, nets, sites, supplies)
    (folder / "drc.rpt").unlink(missing_ok=True)
    _run(folder, "route", f"""read_lef tech.lef
read_lef cells.lef
read_def route.def
set_routing_layers -signal M2-M4
global_route -allow_congestion -guide_file route.guide
detailed_route -droute_end_iter {iterations} -output_drc drc.rpt
write_def routed.def
""", threads=THREADS)
    if bad := re.findall(r"violation type: (.*)", (folder / "drc.rpt").read_text()):
        raise NoRoom(f"{len(bad)} places are left where wires are too close, see {folder / 'drc.rpt'}")
    return _read_routes((folder / "routed.def").read_text())


def _write_lef(folder: Path, cells: dict[str, str]) -> None:
    def um(half: tuple[float, float]) -> str:
        x, y = half[0] / 1000, half[1] / 1000
        return f"{-x:.3f} {-y:.3f} {x:.3f} {y:.3f}"

    vias = [f"VIA {name} DEFAULT\n" + "".join(f"  LAYER {m.upper()} ; RECT {um(half)} ;\n" for m, half in via.items())
            + f"END {name}\n" for name, via in _VIAS.items()]
    (folder / "tech.lef").write_text(_TECH + "".join(vias) + "END LIBRARY\n")
    (folder / "cells.lef").write_text(_HEADER + stdcells.lef(sorted(set(cells.values()))) + "END LIBRARY\n")


def _units(nm: float) -> int:
    v = nm * _UNITS
    if v != round(v):
        raise ValueError(f"{nm} nm is off the grid of {1 / _UNITS} nm")
    return round(v)


def _point(x: float, y: float) -> str:
    return f"( {_units(x)} {_units(y)} )"


def _tracks(plan: Floorplan) -> list[str]:
    out = []

    def add(axis: str, metal: str, phase: float, pitch: float, y0: float, y1: float) -> None:
        first = phase + pitch * math.ceil((y0 + pitch / 2 - phase) / pitch)
        count = math.floor((y1 - pitch / 2 - first) / pitch) + 1
        out.append(f"TRACKS {axis} {_units(first)} DO {count} STEP {_units(pitch)} LAYER {metal} ;")

    for metal in ("M1", "M2", "M3", "M4"):  # OpenROAD wants tracks in both directions
        add("X", metal, M3_OFFSET, TRACK, 0, plan.width)
    for metal in ("M1", "M3"):
        add("Y", metal, 0, TRACK, 0, plan.height)
    # M2 continues the lines that end at the data path: the address lines at the bottom, the sense lines above
    _, y0, _, y1 = plan.gap()
    middle = (y0 + y1) / 2
    add("Y", "M2", plan.drivers + 27, TRACK, 0, middle)
    add("Y", "M2", plan.origin[1], TRACK, middle, plan.height)
    add("Y", "M4", M4_OFFSET, M4_TRACK, 0, plan.height)
    return out


def _blockages(plan: Floorplan, nets: dict[str, Net]) -> list[str]:
    """The data path. Around it, wires keep the distance they need from the ends of its lines. On M1 also
    everything between the data path's control lines, for the reason in stdcells.py."""
    x0, y0, x1, y1 = plan.gap()
    between = kdb.Region(kdb.Box(*map(_units, (x0, y0, x1, y1))))
    for net in nets.values():
        if net.pin and net.pin[0] == "m1":
            between -= kdb.Region(kdb.Box(*map(_units, net.pin[1]))).sized(1)
    out = [f"- LAYER M1 RECT ( {b.left} {b.bottom} ) ( {b.right} {b.top} ) ;"
           for b in (p.bbox() for p in between.decompose_trapezoids_to_region().each())]
    out += [f"- LAYER M4 RECT {_point(x0, y0)} {_point(x1, y1)} ;" for x0, y0, x1, y1 in plan.crossings]
    # On M4 also nothing where lines of the data path end, because the router keeps away from corners of a blockage
    ends = kdb.Region([kdb.Box(*map(_units, n.pin[1])) for n in nets.values() if n.pin and n.pin[0] == "m4"])
    ends = ends.interacting(kdb.Region([kdb.Box(*map(_units, b)) for b in plan.blocks()]))
    if ends:
        box = ends.bbox()
        ends = kdb.Region([kdb.Box(box.left, b.bottom, box.right, b.top) for b in (p.bbox() for p in ends.each())])
        ends = ends.sized(_units(60), _units(36), 2)
    for x0, y0, x1, y1 in plan.blocks():
        for metal, dx, dy in (("M1", 0, 0), ("M2", 13, 0), ("M3", 0, 13)):
            out.append(f"- LAYER {metal} RECT {_point(x0, max(0, y0 - dy))} {_point(x1 + dx, y1)} ;")
        block = kdb.Region(kdb.Box(*map(_units, (x0, y0, x1, y1)))) - ends
        out += [f"- LAYER M4 RECT ( {b.left} {b.bottom} ) ( {b.right} {b.top} ) ;"
                for b in (p.bbox() for p in block.decompose_trapezoids_to_region().each())]
    return out


def _write_def(path: Path, plan: Floorplan, cells: dict[str, str], nets: dict[str, Net], sites: dict[str, Site],
               supplies: Iterable[tuple[str, str, Rect]] = (), rows: dict[int, float] | None = None) -> None:
    lines = [f"{_HEADER}DESIGN macro ;", f"UNITS DISTANCE MICRONS {1000 * _UNITS} ;",
             f"DIEAREA {_point(0, 0)} {_point(plan.width, plan.height)} ;"]
    for k, x0 in ({k: r.x0 + TAP for k, r in enumerate(plan.cell_rows)} if rows is None else rows).items():
        row = plan.cell_rows[k]
        lines.append(f"ROW row{k} cell {_point(x0, row.y).strip('( )')} {'FS' if row.flipped else 'N'} "
                     f"DO {round((row.x1 - x0) / CPP)} BY 1 STEP {_units(CPP)} 0 ;")
    lines += _tracks(plan)

    def section(name: str, entries: list[str]) -> None:
        lines.extend([f"{name} {len(entries)} ;", *entries, f"END {name}"])

    def component(name: str) -> str:
        if name not in sites:
            return f"- {name} {cells[name]} ;"
        site = sites[name]
        row = plan.cell_rows[site.row]
        return f"- {name} {cells[name]} + FIXED {_point(site.x, row.y)} {site.orient(row)} ;"

    def pins(net: str) -> list[str]:
        driven = any(p in OUTPUTS for _, p in nets[net].ends)
        return [f"- {name} + NET {net} + DIRECTION {'OUTPUT' if driven else 'INPUT'} + USE SIGNAL + LAYER "
                f"{metal.upper()} {_point(0, 0)} {_point(x1 - x0, y1 - y0)} + FIXED {_point(x0, y0)} N ;"
                for name, (metal, (x0, y0, x1, y1)) in nets[net].pins(net).items()]

    def supply(name: str) -> str:
        out = []
        for net, metal, (x0, y0, x1, y1) in supplies:
            if net != name or metal not in _HALF:
                continue
            x, y = (x0 + x1) / 2, (y0 + y1) / 2
            width, a, b = (x1 - x0, (x, y0), (x, y1)) if metal == "m3" else (y1 - y0, (x0, y), (x1, y))
            out.append(f"{metal.upper()} {_units(width)} + SHAPE STRIPE {_point(*a)} {_point(*b)}")
        wires = f" + ROUTED {' NEW '.join(out)}" if out else ""
        use = {"VDD": f"( * {name} ) + USE POWER", "VSS": f"( * {name} ) + USE GROUND"}.get(name, "+ USE SIGNAL")
        return f"- {name} {use}{wires} ;"

    def net(name: str) -> str:
        ends = [f"( PIN {p} )" for p in nets[name].pins(name)]
        return " ".join([f"- {name}", *ends, *(f"( {i} {p} )" for i, p in nets[name].ends), "+ USE SIGNAL ;"])

    section("COMPONENTS", [component(n) for n in cells])
    section("PINS", [p for n in nets for p in pins(n)])
    section("BLOCKAGES", _blockages(plan, nets))
    section("SPECIALNETS", [supply(n) for n in dict.fromkeys((*stdcells.SUPPLIES, *(s[0] for s in supplies)))])
    section("NETS", [net(n) for n in nets])
    path.write_text("\n".join([*lines, "END DESIGN", ""]))


def _read_routes(text: str) -> dict[str, Wire]:
    out = {}
    section = re.search(r"^NETS \d+ ;\n(.*?)^END NETS", text, re.M | re.S)[1]
    for net, body in re.findall(r"^\s*- (\S+)(.*?);\s*$", section, re.M | re.S):
        wire = out[net] = Wire()
        if "+ ROUTED" not in body:
            raise NoRoom(f"{net} has no wires")
        for part in re.split(r"\bNEW\b", body.split("+ ROUTED")[1]):
            _read_wire(wire, part.split())
    return out


def _read_wire(wire: Wire, words: list[str]) -> None:
    """One wire of a net in a DEF file: LAYER ( x y [extension] ) ( x y [extension] ), or LAYER ( x y ) VIA, or
    LAYER ( x y ) RECT ( x0 y0 x1 y1 ), where * repeats a coordinate."""
    metal, rest = words[0].lower(), " ".join(words[1:])
    points, tail = [], re.sub(r"^(\([^)]*\) ?)+", "", rest)
    for match in re.findall(r"\(([^)]*)\)", rest[:len(rest) - len(tail)]):
        x, y, *extension = match.split()
        x = points[-1][0] if x == "*" else int(x) / _UNITS
        y = points[-1][1] if y == "*" else int(y) / _UNITS
        points.append((x, y, int(extension[0]) / _UNITS if extension else _HALF.get(metal, 0)))
    x, y, _ = points[0]
    if tail in _VIAS and len(points) == 1:
        wire.shapes += [(m, (x - w, y - h, x + w, y + h)) for m, (w, h) in _VIAS[tail].items()]
    elif match := re.fullmatch(r"RECT \( (-?\d+) (-?\d+) (-?\d+) (-?\d+) \)", tail):
        a, b, c, d = (int(v) / _UNITS for v in match.groups())
        wire.shapes.append((metal, (x + a, y + b, x + c, y + d)))
    elif not tail and len(points) == 2:
        (ax, ay, before), (bx, by, after) = sorted(points)
        half = _HALF[metal]
        wire.shapes.append((metal, (ax - before, ay - half, bx + after, by + half) if ay == by else
                            (ax - half, ay - before, bx + half, by + after)))
        wire.length[metal] = wire.length.get(metal, 0) + bx - ax + by - ay
    else:
        raise ValueError(f"cannot read this wire in the router's result: {metal} {rest}")
