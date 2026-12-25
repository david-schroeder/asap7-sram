"""8T cell with one read and one write port (1R1W): the 6T cell with a read port of its own on top.

The lower 216 nm are the 6T cell's transistors and contacts. Above them, over 3 more fins, is the read stack: a strip
of one fin between RBL and VSS. The right gate column carries Q on from the 6T part and is the stack's lower gate; the
left one is cut in between, so that its upper piece can be the read wordline.

The gate contacts of the write wordline sit in the gap below the stack and, like in the 6T cell, on the lower cell edge.
Those of the read wordline sit on the upper edge. All are shared with the neighbouring column.

Both wordlines run on M3, 36 nm wide, which has a seventh of the resistance of an 18 nm wire. They are narrower where a
via joins them, because a via has to be as wide as its M3. M1 only joins the two contacts of the write wordline.

The stack is LVT, everything else SRAM VT. The border between them runs through the gap, away from all gate ends.
"""
import klayout.db as kdb

from .. import tech
from ..geom import Canvas
from ..ports import CellType, Port
from .bitcell import Bitcell

_BORDER = 237.5  # y between SRAM VT and LVT


class Bitcell1R1W(Bitcell):
    NAME = "bitcell_1r1w"
    TYPE = CellType(NAME, (Port("R", "r", falls_on=1, vt="lvt"), Port("W", "w")))
    FINS = (1, 1, 1)
    WIDTH = 2 * tech.CPP
    HEIGHT = 11 * tech.FIN_PITCH
    RAILS = {"VSS": (0, 216), "WBL": (37,), "VDD": (111,), "WBLB": (165,), "RBL": (256,)}
    WORDLINES = {"WWL": ("m3", 27), "RWL": ("m3", 81)}
    ROW_END = 3 * tech.CPP
    COL_END = 2 * tech.FIN_PITCH
    STRAPS = {"VDD": -54, "VSS": -126}

    @classmethod
    def build(cls, layout: kdb.Layout) -> kdb.Cell:
        W, H, CORE = cls.WIDTH, cls.HEIGHT, 216
        c = Canvas(layout, cls.NAME)

        def both(layer, x0, y0, x1, y1):
            """The 6T part is symmetric under a 180 degree turn."""
            c.rect(layer, x0, y0, x1, y1)
            c.rect(layer, W - x1, CORE - y1, W - x0, CORE - y0)

        # --- front end ---------------------------------------------------------------
        for k in range(12):
            c.rect("fin", 0, 27 * k - 3.5, W, 27 * k + 3.5)
        for x in (27, 81):
            c.rect("gate", x - 10, 0, x + 10, H)
        both("active", 0, 13.5, W, 40.5)
        both("active", -8, 67.5, 62, 94.5)
        c.rect("active", 0, 256.5, W, 283.5)      # RBL | RWL | Q | VSS
        c.rect("nselect", 0, 0, W, 54)
        c.rect("nselect", 0, 162, W, H)
        c.rect("pselect", 0, 54, W, 162)
        c.rect("well", 0, 54, W, 162)
        both("gcut", 54, 45.5, 108, 62.5)
        c.rect("gcut", 0, -8.5, 54, 8.5)          # QB gate from the neighbouring column's
        c.rect("gcut", 0, 229, 54, 246)           # write from read wordline
        c.rect("gcut", 54, H - 8.5, 108, H + 8.5)  # Q gate from the neighbouring column's
        c.rect("sramvt", 0, 0, W, _BORDER)
        c.rect("lvt", 0, _BORDER, W, H)
        for layer in ("sramdrc", "boundary"):
            c.rect(layer, 0, 0, W, H)

        # --- contacts, the 6T part as in Bitcell111 ----------------------------------
        both("sdt", -12, 13.5, 12, 40.5)          # VSS
        c.rect("lisd", -12, 13.5, 12, 40.5)
        both("sdt", 42, 23, 66, 40.5)             # Q
        both("sdt", 42, 67.5, 66, 94.5)
        both("lisd", 42, 23, 66, 94.5)
        both("sdt", 96, 19.5, 120, 40.5)          # WBL
        both("lisd", 96, 19.5, 120, 46.5)
        both("sdt", -12, 67.5, 12, 94.5)          # VDD
        both("lisd", -12, 67.5, 12, 94.5)
        both("lig", 58, 73, 86, 89)               # Q onto the right inverter's gate
        c.rect("lig", 45, -8, 86, 8)              # write wordline
        c.rect("lig", 22, 208, 54, 224)           # shorter, as the Q gate next to it goes on upwards
        c.rect("sdt", -12, 256.5, 12, 277.5)      # RBL
        c.rect("lisd", -12, 250.5, 12, 277.5)
        c.rect("sdt", 96, 256.5, 120, 283.5)      # VSS of the inverter and of the read stack, joined
        c.rect("lisd", 96, 175.5, 120, H + 13.5)
        c.rect("lig", 22, H - 8, 63, H + 8)       # read wordline

        # --- metal -------------------------------------------------------------------
        c.rect("m1", 47, -9, 65, 225)             # write wordline, between its two contacts
        c.rect("m1", 24, 207, 47, 225)
        c.rect("v0", 47, -9, 65, 9)
        c.rect("v0", 29, 207, 47, 225)
        c.rect("v0", -9, 18, 9, 36)               # VSS, M1 island shared across y=0
        c.rect("m1", -9, -36, 9, 36)
        c.rect("v1", -9, -9, 9, 9)
        c.rect("v0", 99, 180, 117, 198)           # VSS on the right
        c.rect("v0", 99, 238, 117, 256)
        c.rect("m1", 99, 180, 117, 261)
        c.rect("v1", 99, 207, 117, 225)
        c.rect("v0", 99, 19.5, 117, 37.5)         # WBL
        c.rect("m1", 99, 19.5, 117, 62)
        c.rect("v1", 99, 28, 117, 46)
        c.rect("v0", -9, 169.5, 9, 187.5)         # WBLB, lower than WBL to keep off the wordline's via
        c.rect("m1", -9, 154, 9, 187.5)
        c.rect("v1", -9, 156, 9, 174)
        c.rect("v0", -9, 72, 9, 90)               # VDD
        c.rect("m1", -9, 72, 9, 122)
        c.rect("v1", -9, 102, 9, 120)
        c.rect("v0", 99, 126, 117, 144)
        c.rect("m1", 99, 97, 117, 144)
        c.rect("v1", 99, 102, 117, 120)
        c.rect("v0", -9, 257, 9, 275)             # RBL
        c.rect("m1", -9, 242, 9, 275)
        c.rect("v1", -9, 247, 9, 265)
        c.rect("v0", 45, H - 9, 63, H + 9)        # read wordline
        c.rect("m1", 45, H - 14, 63, H + 14)
        for ys in cls.RAILS.values():
            for y in ys:
                c.rect("m2", 0, y - 9, W, y + 9)

        # up to the wordlines on M3, which run from 9 to 45 and from 63 to 99
        c.rect("v1", 47, 65, 65, 83)
        c.rect("m2", 22, 65, 70, 83)
        c.rect("v2", 27, 65, 45, 83)
        c.rect("m3", 27, 0, 45, H)
        c.rect("m3", 9, 0, 27, 60)
        c.rect("m3", 9, 88, 27, H)
        c.rect("v1", 45, H - 9, 63, H + 9)
        c.rect("m2", 40, H - 9, 86, H + 9)
        c.rect("v2", 63, H - 9, 81, H + 9)
        c.rect("m3", 63, 0, 81, H + 14)
        c.rect("m3", 81, 0, 99, H - 14)

        for wl, (metal, x) in cls.WORDLINES.items():
            c.label(metal, x, 108, wl)
        for net, ys in cls.RAILS.items():
            for y in ys:
                c.label("m2", 54, y, net)
        return c.cell

    @classmethod
    def row_end(cls, layout: kdb.Layout, tie: bool = False) -> kdb.Cell:
        L, H = cls.ROW_END, cls.HEIGHT
        c = Canvas(layout, f"{cls.NAME}_row_end{'_tie' if tie else ''}")
        for k in range(12):
            c.rect("fin", -L, 27 * k - 3.5, 0, 27 * k + 3.5)
        for x in (-27, -81, -135):
            c.rect("gate", x - 10, 0, x + 10, H)
        for y in (13.5, 175.5, 256.5):  # the NMOS strips stop 25 nm past the last gate
            c.rect("active", -8, y, 0, y + 27)

        # From x=-54 outwards the implants swap over, which turns the actives there into taps.
        for a, b in ((0, 54), (162, H)):
            c.rect("nselect", -54, a, 0, b)
            c.rect("pselect", -L, a, -54, b)
        c.rect("pselect", -54, 54, 0, 162)
        c.rect("nselect", -L, 54, -54, 162)
        c.rect("well", -L, 54, 0, 162)
        for y in (0, 108, 216):  # substrate, well, substrate
            c.rect("active", -116, y - 40.5, -100, y + 40.5)
            c.rect("sdt", -120, y - 40.5, -96, y + 40.5)
            c.rect("lisd", -120, y - 40.5, -96, y + 40.5)
            rail = 111 if y == 108 else y
            c.square("v0", -108, rail, 18)
            c.rect("m1", -117, rail - 15, -99, rail + 15)
            c.square("v1", -108, rail, 18)

        for ys in cls.RAILS.values():
            for y in ys:
                c.rect("m2", -L, y - 9, 0, y + 9)
        for net, x in cls.STRAPS.items():
            c.rect("m3", x - 18, 0, x + 18, H)
            for y in cls.RAILS[net]:
                c.rect("v2", x - 18, y - 9, x + 18, y + 9)
        if tie:
            c.rect("m1", -63, 23, -45, 179)
            for y in (37, 111, 165):  # WBL, VDD, WBLB
                c.square("v1", -54, y, 18)
            c.rect("m2", -45, 216, -27, 256)  # RBL to VSS
        c.rect("sramvt", -L, 0, 0, _BORDER)
        c.rect("sramvt", -L, _BORDER, -54, H)  # the border goes around the tap
        c.rect("lvt", -54, _BORDER, 0, H)
        for layer in ("sramdrc", "boundary"):
            c.rect(layer, -L, 0, 0, H)
        return c.cell

    @classmethod
    def col_end(cls, layout: kdb.Layout, tie: bool = False) -> kdb.Cell:
        W, L = cls.WIDTH, cls.COL_END
        c = Canvas(layout, f"{cls.NAME}_col_end{'_tie' if tie else ''}")
        cls._gate_ends(c, 0, W, (27, 81))
        c.rect("nselect", 0, -L, W, 0)
        for x in (27, 81):
            c.rect("m3", x - 18, -14 if tie else -L, x + 18, 0)
            if tie:  # to the VSS rail on the array edge
                c.rect("v2", x - 18, -9, x + 18, 9)
        return c.cell

    @classmethod
    def corner(cls, layout: kdb.Layout) -> kdb.Cell:
        L, D = cls.ROW_END, cls.COL_END
        c = Canvas(layout, f"{cls.NAME}_corner")
        cls._gate_ends(c, -L, 0, (-27, -81, -135))
        c.rect("nselect", -54, -D, 0, 0)
        c.rect("pselect", -L, -D, -54, 0)
        for x in cls.STRAPS.values():
            c.rect("m3", x - 18, -D, x + 18, 0)
        return c.cell

    @classmethod
    def _gate_ends(cls, c: Canvas, x0: float, x1: float, gates: tuple[float, ...]) -> None:
        """Run the gates two fins past the array and cut them there from whatever comes next."""
        L = cls.COL_END
        for x in gates:
            c.rect("gate", x - 10, -L, x + 10, 0)
        c.rect("gcut", x0, -L - 8.5, x1, -L + 8.5)
        for y in (-27, -L):
            c.rect("fin", x0, y - 3.5, x1, y + 3.5)
        for layer in ("sramdrc", "sramvt", "boundary"):
            c.rect(layer, x0, -L, x1, 0)
