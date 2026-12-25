"""One array with everything it needs: the data path of macro.py, the control logic and the bit slices of control.py
made of the PDK's standard cells, the wires between them, supplies and pins. That is a finished macro, or a part of
a larger one, see assembly.py.

Everything follows from the netlists. floorplan.py lays out the cell rows around the data path, logic.py puts
the bit slices next to their sense lines, and OpenROAD places the control logic and routes, see openroad.py. The
rest is drawn here.
"""
import json
import math
import tempfile
from collections.abc import Iterator
from dataclasses import dataclass, replace
from pathlib import Path

import klayout.db as kdb

from .. import macro, tech, views
from ..banks import Bank
from ..cells import Bitcell
from ..circuits import MUX
from ..control import SUFFIX, Timing
from ..geom import Canvas, dbu
from . import floorplan, logic, openroad, stdcells
from .floorplan import CPP, ROW, TAP, Floorplan, Rect, Seat
from .openroad import NoRoom, Site, Wire

# Most of the cell rows' width that the control logic may take, and the placements to try until one can be routed, as
# (density, seed). If none can, the macro gets another cell row.
FILL, ATTEMPTS = 0.88, ((0.9, 1), (0.9, 2), (1.0, 1))
# With 64 rows the 16 address lines need more wiring: at 0.81 no placement could be routed. In a macro of its own such
# an array also has all inputs coming from the right edge, and 0.7 was too much as well.
FILL_64, FILL_64_ALONE = 0.7, 0.6
# Cells do not start before this where the 16 address lines of 64 rows end. The latches have M2 of their own, and one of
# them next to the lines leaves several no way out: in larger macros 8 of 9 placements could not be routed without the
# lane, and all of 23 with it.
LANE = 4 * CPP
EXTRA_ROWS = 2  # so often
MOST_ROWS = 40  # below the wordline drivers, far more than any size needs
ITERATIONS = 10  # of the router. Placements that can be routed took up to 9

# Round numbers that nobody can take for results, until the macro has been simulated with its wires
_NO_TIMING = views.Timing(
    slews=(0.01, 0.1), loads=(0.001, 0.01), clk_to_out=((1.0, 1.0), (1.0, 1.0)), out_slew=(0.1, 0.1),
    setup=dict.fromkeys(views.INPUTS, 1.0), hold=dict.fromkeys(views.INPUTS, 1.0), min_period=10.0)
_NO_POWER = views.Power(leakage=1.0, cycle_energy=1.0, input_energy=1.0, clk_cap=0.01, input_cap=0.01)


@dataclass(frozen=True)
class MacroLayout:
    cell: kdb.Cell
    plan: Floorplan
    parts: list[logic.Part]
    pins: dict[str, tuple[Rect, ...]]  # M4 shapes of every pin of the macro
    joints: dict[str, tuple[str, Rect]]  # metal and rectangle by which each line of the data path is continued
    routes: dict[str, Wire]
    fill: float  # share of the cell rows' width that standard cells take, taps and fillers not counted

    @property
    def words(self) -> int:
        return self.plan.rows * MUX

    @property
    def bits(self) -> int:
        return self.plan.cols // MUX

    @property
    def bottom_rows(self) -> int:
        """Cell rows below the wordline drivers."""
        return sum(r.x0 == 0 for r in self.plan.cell_rows)

    @property
    def width(self) -> float:
        return self.plan.width

    @property
    def height(self) -> float:
        return self.plan.height

    def wires(self) -> dict[str, dict[str, float]]:
        """um of each metal per net, from the end of the data path's lines on."""
        out = {}
        for net, route in self.routes.items():
            length = dict(route.length)
            if net in self.joints:
                metal, (x0, y0, x1, y1) = self.joints[net]
                length[metal] = length.get(metal, 0) + max(x1 - x0, y1 - y0)
            out[net] = {m: round(length[m] / 1000, 3) for m in sorted(length)}
        return out

    def length(self, pin: str) -> float:
        """um from a pin to its cells, all metals together."""
        return sum(self.wires()[pin].values())


def build(layout: kdb.Layout, bitcell: type[Bitcell], rows: int, cols: int, timing: Timing = Timing(),
          name: str | None = None, folder: Path | None = None, lvt: bool = False, seat: Seat | None = None,
          bottom_rows: int = 1, bank: Bank | None = None) -> MacroLayout:
    """One array with rows * 4 words of cols / 4 bits: a macro, or with a `seat` a part of a larger one. `folder` keeps
    the files of OpenROAD, `lvt` puts LVT cells on the critical path, `bottom_rows` is the least number of cell
    rows below the wordline drivers, and `bank` tells which words of a larger macro it has, if not all."""
    if rows > 64:
        raise ValueError("macros have up to 64 rows: with more, XA enters on M4, which logic.lines does not look at")
    if folder is None:
        with tempfile.TemporaryDirectory() as tmp:
            return build(layout, bitcell, rows, cols, timing, name, Path(tmp), lvt, seat, bottom_rows, bank)
    folder.mkdir(parents=True, exist_ok=True)
    datapath = layout.cell(f"datapath_{rows}x{cols}") or macro.datapath(layout, bitcell, rows, cols)
    bits = cols // MUX
    parts = logic.parts(rows, bits, timing, lvt, bank)
    cells = {k: v for part in parts for k, v in part.cells().items()}
    needed = sum(stdcells.cell(c).width for c in parts[0].cells().values())
    most = FILL if rows < 64 else FILL_64 if seat else FILL_64_ALONE

    failed = []
    for bottom_rows in range(bottom_rows, MOST_ROWS + 1):
        plan = floorplan.make(bitcell, datapath, rows, cols, bottom_rows, seat, bank)
        nets = logic.connect(parts, seat)
        joints = logic.lines(datapath, plan, nets)
        for net, line in joints.items():
            nets[net].pin = line
        sites = logic.place_bits(plan, parts, nets)
        free = {k: plan.cell_rows[k].x0 + TAP for k in range(min(s.row for s in sites.values()))}
        if rows >= 64:
            ends = [rect for net, (_, rect) in joints.items() if net.startswith(("XA", "XB"))]
            for k in free:
                y = plan.cell_rows[k].y
                if any(rect[1] < y + ROW and rect[3] > y for rect in ends):
                    free[k] += LANE
        if needed > most * sum(plan.cell_rows[k].x1 - x for k, x in free.items()):
            continue
        for net, pin in logic.macro_pins(plan, parts, nets, sites, seat, bank).items():
            nets[net].pin = pin
        if rows >= 64:
            sites |= logic.place_drivers(plan, parts, nets)
        supplies = list(_supplies(plan))
        try:
            placed, routes = _place_and_route(folder, plan, parts, nets, sites, free, supplies, seat)
            break
        except NoRoom as error:
            failed.append(f"with {bottom_rows} rows below the wordline drivers:\n{error}")
            if len(failed) > EXTRA_ROWS:
                raise NoRoom("\n".join(failed))
    else:
        raise ValueError(f"the control logic does not fit into {MOST_ROWS} rows")

    c = Canvas(layout, name or f"asram_{rows * MUX}x{bits}")
    _place_datapath(c, datapath, plan)
    _place_cells(c, plan, parts, placed)
    _fill_gaps(c, datapath, plan)
    for net, layer, rect in supplies:
        c.rect(layer, *rect)
    pins = {}
    for net in (n for n in nets if nets[n].pin):
        metal, rect = nets[net].pin
        c.rect(metal, *rect)
        if net in joints:
            if metal == "m1":  # a via may be at the very end
                c.rect(metal, rect[0], rect[1] - 5, *rect[2:])
        else:
            pins[net] = (rect,)
            c.label(metal, (rect[0] + rect[2]) / 2, (rect[1] + rect[3]) / 2, net)
    for route in routes.values():
        for layer, rect in route.shapes:
            c.rect(layer, *rect)
    for net in stdcells.SUPPLIES:
        pins[net] = tuple(rect for n, rect in plan.m4_straps() if n == net)
        x0, y0, x1, y1 = pins[net][0]
        c.label("m4", (x0 + x1) / 2, (y0 + y1) / 2, net)
    c.rect("boundary", 0, 0, plan.width, plan.height)

    room = sum(r.x1 - r.x0 for r in plan.cell_rows)
    return MacroLayout(c.cell, plan, parts, pins, joints, routes,
                       sum(stdcells.cell(k).width for k in cells.values()) / room)


def _place_and_route(folder: Path, plan: Floorplan, parts: list[logic.Part], nets: dict[str, openroad.Net],
                     fixed: dict[str, Site], free: dict[int, float], supplies: list[tuple[str, str, Rect]],
                     seat: Seat | None) -> tuple[dict[str, Site], dict[str, Wire]]:
    """The first placement that can be routed, with its wires. The pins of a seated array follow the cells."""
    cells = {k: v for part in parts for k, v in part.cells().items()}
    failed, below = [], [n for n in nets.values() if not n.pin]
    for density, seed in ATTEMPTS:
        for net in below:
            net.pin = None
        try:
            placed = openroad.place(folder, plan, cells, nets, fixed, free, density, seed)
            if seat:
                for net, pin in logic.pins_below(plan, parts, nets, placed).items():
                    nets[net].pin = pin
            return placed, openroad.route(folder, plan, cells, nets, placed, supplies, ITERATIONS)
        except NoRoom as error:
            failed.append(f"  density {density}, seed {seed}: {error}")
    raise NoRoom("\n".join(failed))


def reference(built: MacroLayout, bitcell: type[Bitcell]) -> tuple[list, list[str]]:
    """Intended netlist of the macro as (devices, pins), for LVS. Like in macro.reference, the lines inside the
    data path are pins too, so that each has to be the net with that name."""
    devices, names = macro.reference(bitcell, built.plan.rows, built.plan.cols)
    for part in built.parts:
        devices += part.devices()
    return devices, list(dict.fromkeys([*names, *built.pins]))


def write_wires(built: MacroLayout, path: Path) -> Path:
    """The length of every wire as JSON: {net: {metal: um}}."""
    lines = [f"  {json.dumps(net)}: {json.dumps(length)}" for net, length in sorted(built.wires().items())]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{\n" + ",\n".join(lines) + "\n}\n")
    return path


def description(built: MacroLayout) -> views.Macro:
    """What the views need to know. Outline and pins are those of the layout, all timing and power is made up."""
    m = views.Macro(built.cell.name, built.words, built.bits, built.width, built.height, (), _NO_TIMING, _NO_POWER,
                    made_up="all timing and power")
    return replace(m, pins=tuple(views.Pin(n, built.pins[n]) for n in m.pin_names()))


def _supplies(plan: Floorplan) -> Iterator[tuple[str, str, Rect]]:
    """Everything that joins the supplies of cells and data path, as (net, layer, rectangle)."""
    rails: dict[tuple[str, float], float] = {}  # M1 rail -> its left end
    for row in plan.cell_rows:
        for rail in row.rails():
            rails[rail] = min(row.x0, rails.get(rail, row.x0))
    for net, rect in plan.m4_straps():
        yield net, "m4", rect
    for s in plan.straps:
        x0, x1 = s.x - s.width / 2, s.x + s.width / 2
        if s.y0 < s.drawn:
            yield s.net, "m3", (x0, s.y0, x1, s.drawn)
        for (net, y), left in rails.items():
            if net == s.net and s.y0 < y < s.drawn and left < x0:
                yield net, "m2", (x0 - 5, y - 9, x1 + 5, y + 9)
                for via in ("v1", "v2"):
                    yield net, via, (x0, y - 9, x1, y + 9)
        for net, (_, y0, _, y1) in plan.m4_straps():
            if net == s.net and s.y0 + 5 <= y0 and y1 + 5 <= s.y1:
                yield net, "v3", (x0, y0, x1, y1)


def _place_datapath(c: Canvas, datapath: kdb.Cell, plan: Floorplan) -> None:
    trans = kdb.Trans(kdb.Vector(*map(dbu, plan.origin)))
    c.cell.insert(kdb.CellInstArray(datapath.cell_index(), trans))
    for metal in ("m1", "m2", "m3", "m4"):  # LVS reads the labels of the top cell only
        li = c.layout.layer(tech.LAYERS[metal][0], tech.LABEL_DATATYPE)
        for s in datapath.shapes(li).each(kdb.Shapes.STexts):
            c.cell.shapes(li).insert(s.text.transformed(trans))


def _place_cells(c: Canvas, plan: Floorplan, parts: list[logic.Part], sites: dict[str, Site]) -> None:
    """The cells, a tap at the left end of every row, and fillers in between."""
    cells = {k: v for part in parts for k, v in part.cells().items()}
    thresholds = {k: v for part in parts for k, v in part.thresholds().items()}

    def put(kind: str, x: float, row: floorplan.CellRow, mirrored: bool = False, vt: str = "rvt") -> float:
        name = kind + SUFFIX[vt]
        cell = c.layout.cell(name)
        if cell is None:
            cell = c.layout.create_cell(name)
            cell.copy_tree(stdcells.gds(vt).cell(name))
        width = stdcells.cell(kind).width
        # klayout mirrors about the x axis first, then rotates
        c.cell.insert(kdb.CellInstArray(cell.cell_index(), kdb.Trans(
            2 if mirrored else 0, mirrored != row.flipped,
            kdb.Vector(dbu(x + width * mirrored), dbu(row.y + ROW * row.flipped)))))
        return x + width

    for k, row in enumerate(plan.cell_rows):
        x = put("TAPCELL", row.x0, row)
        here = sorted((s.x, cells[n], s.mirrored, thresholds[n]) for n, s in sites.items() if s.row == k)
        for start, kind, *how in [*here, (row.x1, "")]:
            while x < start:
                x = put("FILLER" if start - x >= 2 * CPP else "FILLERxp5", x, row)
            if x != start or start % CPP != row.x0 % CPP:
                raise ValueError(f"cells overlap in row {k} at x = {start}")
            if kind:
                x = put(kind, x, row, *how)


def _fill_gaps(c: Canvas, datapath: kdb.Cell, plan: Floorplan) -> None:
    """Fins and dummy gates between the data path and the cell rows, because neither may be interrupted."""
    ly = c.layout
    drawn = kdb.Region(datapath.begin_shapes_rec(ly.layer(*tech.LAYERS["boundary"]))).merged()
    drawn.move(*map(dbu, plan.origin))
    x0, y0, x1, y1 = plan.gap()
    # up to the shorter column blocks, which end within one row above the longest
    gap = kdb.Region(kdb.Box(dbu(x0), dbu(y0), dbu(x1), dbu(y1 + ROW))) - drawn
    seam = kdb.Region(kdb.Box(*map(dbu, plan.seam())))
    fill(c, gap + seam, plan.origin[1])
    c.cell.shapes(ly.layer(*tech.LAYERS["gcut"])).insert(seam)


def fill(c: Canvas, empty: kdb.Region, fin: float) -> None:
    """Fins and gates on their grids in an empty region. One of the fins is centred on y = `fin`."""
    box, nm = empty.bbox(), dbu(1)
    gates = kdb.Region([kdb.Box(dbu(CPP * k + 17), box.bottom, dbu(CPP * k + 37), box.top)
                        for k in range(math.floor(box.left / nm / CPP), math.ceil(box.right / nm / CPP))])
    lowest, highest = (math.floor((y / nm - fin) / tech.FIN_PITCH) for y in (box.bottom, box.top))
    fins = kdb.Region([kdb.Box(box.left, dbu(y - 3.5), box.right, dbu(y + 3.5))
                       for y in (fin + tech.FIN_PITCH * k for k in range(lowest, highest + 2))])
    for layer, region in (("gate", gates), ("fin", fins)):
        c.cell.shapes(c.layout.layer(*tech.LAYERS[layer])).insert((region & empty).merged())
