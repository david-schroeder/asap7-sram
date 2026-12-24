"""Thin nm-based drawing layer on top of klayout.db."""
from pathlib import Path

import klayout.db as kdb

from . import tech

_PER_NM = round(0.001 / tech.DBU)


def dbu(nm: float) -> int:
    v = nm * _PER_NM
    if abs(v - round(v)) > 1e-6:
        raise ValueError(f"{nm} nm is off the {tech.DBU * 1000} nm database grid")
    return round(v)


def new_layout() -> kdb.Layout:
    ly = kdb.Layout()
    ly.dbu = tech.DBU
    return ly


class Canvas:
    """Draws rectangles and labels into one cell, in nm."""

    def __init__(self, layout: kdb.Layout, name: str):
        self.layout = layout
        self.cell = layout.create_cell(name)

    def _layer(self, name: str, datatype: int | None = None) -> int:
        layer, dt = tech.LAYERS[name]
        return self.layout.layer(layer, dt if datatype is None else datatype)

    def rect(self, layer: str, x0: float, y0: float, x1: float, y1: float) -> None:
        if x1 <= x0 or y1 <= y0:
            raise ValueError(f"empty {layer} rectangle {(x0, y0, x1, y1)}")
        self.cell.shapes(self._layer(layer)).insert(kdb.Box(dbu(x0), dbu(y0), dbu(x1), dbu(y1)))

    def square(self, layer: str, xc: float, yc: float, size: float) -> None:
        h = size / 2
        self.rect(layer, xc - h, yc - h, xc + h, yc + h)

    def label(self, layer: str, x: float, y: float, text: str) -> None:
        self.cell.shapes(self._layer(layer, tech.LABEL_DATATYPE)).insert(
            kdb.Text(text, kdb.Trans(kdb.Vector(dbu(x), dbu(y)))))


def write_gds(layout: kdb.Layout, top: kdb.Cell, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    opt = kdb.SaveLayoutOptions()
    opt.format = "GDS2"
    opt.gds2_write_timestamps = False  # reproducible output
    opt.select_cell(top.cell_index())
    layout.write(str(path), opt)
    return path
