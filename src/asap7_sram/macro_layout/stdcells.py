"""The PDK's standard cells, as the placer and the router get to see them. The LVT cells differ from the RVT cells only
in a marker over the whole cell, so everything here but `gds` is about RVT.

The router only ever puts vias on the cells' M1, and only where the via and all the M1 it needs around it lie
on metal that is already there. So it cannot break a rule of M1 or V0, and does not have to know them. To keep
it from placing a via half beside a pin, everything around the pins is blocked, down to one database unit.
"""
from dataclasses import dataclass
from functools import cache

import klayout.db as kdb

from .. import config, tech
from ..control import SUFFIX
from ..geom import dbu
from .floorplan import ROW, Rect

SUPPLIES = ("VDD", "VSS")
_PIN_DATATYPE = 251  # of the labels on the cells' pins
_VIA = 18
_ENCLOSURE = (5, 2)  # V1.M1.EN.1: M1 past a V1, on one side and on the opposite one


@dataclass(frozen=True)
class StdCell:
    name: str
    width: float
    pins: dict[str, tuple[str, tuple[Rect, ...]]]  # metal, and the area that vias may cover
    blocked: tuple[tuple[str, Rect], ...]  # where the router may not go on M1, V1 and M2

    def point(self, pin: str) -> tuple[float, float]:
        """Middle of a pin."""
        _, rects = self.pins[pin]
        x0, y0, x1, y1 = zip(*rects)
        return (min(x0) + max(x1)) / 2, (min(y0) + max(y1)) / 2


@cache
def gds(vt: str = "rvt") -> kdb.Layout:
    layout = kdb.Layout()
    layout.read(str(config.STDCELL / "GDS" / f"asap7sc7p5t_28_{SUFFIX[vt][-1]}_220121a.gds"))
    return layout


def rects(region: kdb.Region) -> tuple[Rect, ...]:
    nm = dbu(1)
    boxes = [p.bbox() for p in region.decompose_trapezoids_to_region().each()]
    return tuple(sorted((b.left / nm, b.bottom / nm, b.right / nm, b.top / nm) for b in boxes))


def landing(metal: kdb.Region) -> kdb.Region:
    """The part of some M1 that a V1 may cover."""
    out = kdb.Region()
    for along_y in (False, True):
        # Everything that a rectangle of the size of a via with its enclosure can reach inside the metal. One
        # database unit is left over when shrinking, because nothing would remain of a wire as wide as a via.
        # With the larger enclosure on both sides, one side is always enough wherever the via is.
        a, b = dbu(_VIA) // 2 - 1, dbu(_VIA + 2 * max(_ENCLOSURE)) // 2 - 1
        dx, dy = (a, b) if along_y else (b, a)
        bars = metal.sized(-dx, -dy, 2).sized(dx, dy, 2)
        end = dbu(min(_ENCLOSURE))
        out += bars.sized(0, -end, 2) if along_y else bars.sized(-end, 0, 2)
    return out.merged()


@cache
def cell(name: str) -> StdCell:
    ly = gds()
    top = ly.cell(name + SUFFIX["rvt"])
    if top is None:
        raise ValueError(f"the RVT library has no {name}")

    def shapes(layer: str) -> kdb.Region:
        return kdb.Region(top.begin_shapes_rec(ly.layer(*tech.LAYERS[layer]))).merged()

    box = top.bbox(ly.layer(*tech.LAYERS["boundary"])) * (1 / dbu(1))
    if (box.left, box.bottom, box.top) != (0, 0, ROW):
        raise ValueError(f"{name} is not {ROW} nm tall")
    pins, m2, around = {}, shapes("m2"), kdb.Region(top.bbox(ly.layer(*tech.LAYERS["boundary"])))
    for metal in ("m1", "m2"):
        for s in top.shapes(ly.layer(tech.LAYERS[metal][0], _PIN_DATATYPE)).each(kdb.Shapes.STexts):
            if s.text_string in SUPPLIES:
                continue
            at = kdb.Region(kdb.Box(s.text_pos.x - 1, s.text_pos.y - 1, s.text_pos.x + 1, s.text_pos.y + 1))
            wire = shapes(metal).interacting(at)
            if metal == "m1":
                wire = landing(wire)
                around -= wire.sized(1)
            else:
                m2 -= wire
            pins[s.text_string.upper()] = metal, rects(wire)
    if empty := [p for p, (_, area) in pins.items() if not area]:
        raise ValueError(f"{name}: no via fits on {empty}")
    blocked = {"m1": around, "v1": shapes("v1"), "m2": m2}
    return StdCell(name, box.right, pins, tuple((layer, r) for layer, region in blocked.items() for r in rects(region)))


def lef(names: list[str]) -> str:
    """The cells as LEF macros."""
    def um(r: Rect) -> str:
        return " ".join(f"{v / 1000:.5f}" for v in r)

    out = ["SITE cell", "  CLASS CORE ;", f"  SIZE {tech.CPP / 1000} BY {ROW / 1000} ;", "END cell"]
    for c in map(cell, names):
        out += [f"MACRO {c.name}", "  CLASS CORE ;", "  ORIGIN 0 0 ;", f"  SIZE {c.width / 1000} BY {ROW / 1000} ;",
                "  SYMMETRY X Y ;", "  SITE cell ;"]
        for pin, (metal, area) in sorted(c.pins.items()):
            direction = "OUTPUT" if pin in ("Y", "QN", "H") else "INPUT"
            out += [f"  PIN {pin}", f"    DIRECTION {direction} ;", "    PORT", f"      LAYER {metal.upper()} ;",
                    *(f"      RECT {um(r)} ;" for r in area), "    END", f"  END {pin}"]
        if c.blocked:
            out += ["  OBS", *(f"    LAYER {layer.upper()} ; RECT {um(r)} ;" for layer, r in c.blocked), "  END"]
        out.append(f"END {c.name}")
    return "\n".join([*out, ""])
