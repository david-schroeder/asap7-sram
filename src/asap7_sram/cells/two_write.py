"""Bitcell with two read and two write ports (2R2W), four gate pitches wide.

Rows of transistors from top to bottom (contacts at x = 0, 54 .. 216, gates between them):

    fin 10   R0BL  R0WL  .   Q   VSS  Q   .   R1WL  R1BL     read stacks, LVT
    fin  8   W0BLB W0WL  QB  Q   VSS  Q   QB  W1WL  W1BLB
    fin  6                       VDD  Q   QB
    fin  4               Q   QB  VDD
    fin  1   W0BL  W0WL  Q   QB  VSS  QB  Q   W1WL  W1BL

The pull-downs are two gates side by side, as each has to hold its node against two write ports. Both middle gates
are cut at y=135, into QB below and Q above. A bar of LIG joins each pair of gates, and reaches the LISD of the same net
on one side of the cell. M1 joins the two halves of Q and of QB.

M3 has the four wordlines and VDD. The write bitlines are on M2 and the read bitlines on M4. M4 has to keep to tracks
that do not fit the height of the cell, so the array draws it: LANDINGS says where M3 waits for it.
"""
import klayout.db as kdb

from .. import tech
from ..geom import Canvas
from ..ports import CellType, Port
from .bitcell import Bitcell

_BORDER = 243  # y between SRAM VT and LVT, and of the cut between write and read wordlines
_GATES = (27, 81, 135, 189)


class Bitcell2R2W(Bitcell):
    NAME = "bitcell_2r2w"
    TYPE = CellType(NAME, (Port("R0", "r", vt="lvt"), Port("R1", "r", vt="lvt"),
                           Port("W0", "w"), Port("W1", "w")), pd=2)
    FINS = (1, 1, 2)
    WIDTH = 4 * tech.CPP
    HEIGHT = 11 * tech.FIN_PITCH
    RAILS = {"VSS": (0, 224), "W1BL": (36,), "W0BL": (72,), "W1BLB": (151,), "W0BLB": (187.5,)}
    WORDLINES = {"W0WL": ("m3", 36), "R0WL": ("m3", 72), "R1WL": ("m3", 144), "W1WL": ("m3", 180)}
    LANDINGS = {"R0BL": (0, 167, 263), "R1BL": (216, 167, 263)}
    VDD_M3 = 108
    ROW_END = 3 * tech.CPP
    COL_END = 2 * tech.FIN_PITCH
    STRAPS = {"VDD": -54, "VSS": -126}

    @classmethod
    def build(cls, layout: kdb.Layout) -> kdb.Cell:
        W, H = cls.WIDTH, cls.HEIGHT
        c = Canvas(layout, cls.NAME)

        def sides(layer, x0, y0, x1, y1):
            """The shape and its mirror image on the right."""
            c.rect(layer, x0, y0, x1, y1)
            c.rect(layer, W - x1, y0, W - x0, y1)

        # --- front end ---------------------------------------------------------------
        for k in range(12):
            c.rect("fin", 0, 27 * k - 3.5, W, 27 * k + 3.5)
        for x in _GATES:
            c.rect("gate", x - 10, 0, x + 10, H)
        c.rect("active", 0, 13.5, W, 40.5)
        c.rect("active", 46, 94.5, 116, 121.5)
        c.rect("active", 100, 148.5, 170, 175.5)
        c.rect("active", 0, 202.5, W, 229.5)
        c.rect("active", 0, 256.5, W, 283.5)
        c.rect("nselect", 0, 0, W, 67.5)
        c.rect("nselect", 0, 189, W, H)
        c.rect("pselect", 0, 67.5, W, 189)
        c.rect("well", 0, 67.5, W, 189)
        for y in (0, 135, H):                        # Q and QB, from each other and from the next column's
            c.rect("gcut", 54, y - 8.5, 162, y + 8.5)
        sides("gcut", 0, _BORDER - 8.5, 54, _BORDER + 8.5)  # write from read wordlines
        c.rect("sramvt", 0, 0, W, _BORDER)
        c.rect("lvt", 0, _BORDER, W, H)
        for layer in ("sramdrc", "boundary"):
            c.rect(layer, 0, 0, W, H)

        # --- contacts ------------------------------------------------------------------
        sides("sdt", -12, 13.5, 12, 40.5)            # W0BL, W1BL
        sides("lisd", -12, 13.5, 12, 40.5)
        sides("sdt", -12, 202.5, 12, 223.5)          # W0BLB, W1BLB
        sides("lisd", -12, 196.5, 12, 223.5)
        sides("sdt", -12, 256.5, 12, 277.5)          # R0BL, R1BL
        sides("lisd", -12, 250.5, 12, 277.5)

        c.rect("sdt", 42, 13.5, 66, 40.5)            # Q on the left. It dodges the bar on its right, then the
        c.rect("sdt", 42, 94.5, 66, 111.5)           # contact of W0WL on its left
        c.rect("lisd", 38, 13.5, 66, 46)
        c.rect("lisd", 38, 13.5, 62, 111.5)
        c.rect("lisd", 38, 91.5, 66, 111.5)
        c.rect("lisd", 46, 94, 70, 185.5)
        c.rect("sdt", 150, 13.5, 174, 40.5)          # Q on the right
        c.rect("lisd", 150, 13.5, 174, 40.5)
        c.rect("sdt", 42, 212.5, 66, 229.5)          # QB on the left
        c.rect("lisd", 42, 212.5, 66, 239.5)
        c.rect("sdt", 150, 148.5, 174, 169)          # QB on the right, which dodges W1WL and the other bar
        c.rect("sdt", 150, 208, 174, 229.5)
        c.rect("lisd", 146, 67.5, 170, 163)
        c.rect("lisd", 150, 148.5, 174, 169)
        c.rect("lisd", 154, 155.5, 178, 239.5)
        c.rect("lisd", 150, 208, 178, 239.5)
        c.rect("sdt", 96, 13.5, 120, 40.5)           # VSS, VDD, VSS
        c.rect("lisd", 96, -40.5, 120, 40.5)
        c.rect("sdt", 96, 94.5, 120, 121.5)
        c.rect("sdt", 96, 148.5, 120, 165.5)
        c.rect("lisd", 96, 94.5, 120, 165.5)
        c.rect("sdt", 96, 211, 120, 229.5)
        c.rect("sdt", 96, 256.5, 120, 283.5)
        c.rect("lisd", 96, 211, 120, H + 13.5)

        c.rect("lig", 76, 60, 162, 80)               # QB onto its two gates
        c.rect("lig", 100, 180.5, 140, 196.5)        # Q onto its two gates, squeezed in between the PMOS below and
        c.rect("lig", 80, 179.5, 108, 196.5)         # the contacts of QB and VSS above
        c.rect("lig", 54, 176.75, 86, 196.5)
        c.rect("lig", 16, 125.5, 32, 153)            # W0WL
        c.rect("lig", 184, 83, 200, 111)             # W1WL
        sides("lig", 22, H - 8, 63, H + 8)           # R0WL, R1WL

        # --- M1 --------------------------------------------------------------------------
        c.rect("m1", 36, 42, 171, 60)                # Q
        c.rect("m1", 153, 19.5, 171, 60)
        c.rect("v0", 41, 42, 59, 60)
        c.rect("v0", 153, 19.5, 171, 37.5)
        c.rect("m1", 45, 170, 180, 188)              # QB
        c.rect("m1", 45, 170, 63, 233.5)
        c.rect("v0", 157, 170, 175, 188)
        c.rect("v0", 45, 215.5, 63, 233.5)
        c.rect("m1", 15, 102.5, 33, 145)             # W0WL
        c.rect("m1", 15, 102.5, 58.5, 120.5)
        c.rect("v0", 15, 127, 33, 145)
        c.rect("m1", 183, 84, 201, 120.5)            # W1WL
        c.rect("m1", 157.5, 102.5, 201, 120.5)
        c.rect("v0", 183, 84, 201, 102)
        sides("v1", 35.5, 102.5, 53.5, 120.5)
        sides("v0", -9, 19.5, 9, 37.5)               # W0BL, W1BL
        c.rect("m1", -9, 19.5, 9, 83)
        c.rect("v1", -9, 63, 9, 81)
        c.rect("m1", 207, 19.5, 225, 48)
        c.rect("v1", 207, 27, 225, 45)
        sides("v0", -9, 199, 9, 217)                 # W0BLB, W1BLB
        c.rect("m1", -9, 176.5, 9, 217)
        c.rect("v1", -9, 178.5, 9, 196.5)
        c.rect("m1", 207, 140, 225, 217)
        c.rect("v1", 207, 142, 225, 160)
        c.rect("m1", 99, -14, 117, 14)               # VSS
        c.square("v0", 108, 0, 18)
        c.square("v1", 108, 0, 18)
        c.rect("m1", 99, 213, 117, H + 14)
        c.square("v0", 108, 224, 18)
        c.square("v0", 108, 270, 18)
        c.square("v1", 108, 224, 18)
        c.rect("m1", 99, 95, 117, 123)               # VDD
        c.square("v0", 108, 111.5, 18)
        c.square("v1", 108, 111.5, 18)
        sides("m1", -9, 250, 9, 278)                 # R0BL, R1BL
        sides("v0", -9, 257, 9, 275)
        sides("v1", -9, 252, 9, 270)
        sides("m1", 45, H - 14, 63, H + 14)          # R0WL, R1WL
        sides("v0", 45, H - 9, 63, H + 9)
        sides("v1", 45, H - 9, 63, H + 9)

        # --- M2 and M3 ---------------------------------------------------------------------
        for ys in cls.RAILS.values():
            for y in ys:
                c.rect("m2", 0, y - 9, W, y + 9)
        sides("m2", 22, 102.5, 58.5, 120.5)            # W0WL, W1WL. All pads are longer than 36 nm, because the
        sides("v2", 27, 102.5, 45, 120.5)              # ends of shorter ones need more space to the next track
        c.rect("m2", 89.5, 102.5, 126.5, 120.5)        # VDD
        c.square("v2", 108, 111.5, 18)
        sides("m2", 40, H - 9, 86, H + 9)            # R0WL, R1WL
        sides("v2", 63, H - 9, 81, H + 9)
        sides("m2", -20, 252, 20, 270)               # R0BL, R1BL
        sides("v2", -9, 252, 9, 270)
        for _, x in cls.WORDLINES.values():
            c.rect("m3", x - 9, 0, x + 9, H)
        c.rect("m3", cls.VDD_M3 - 9, 0, cls.VDD_M3 + 9, H)
        for x, low, high in cls.LANDINGS.values():
            c.rect("m3", x - 9, low - 17, x + 9, high + 17)

        for wl, (metal, x) in cls.WORDLINES.items():
            c.label(metal, x, 60, wl)
        for net, ys in cls.RAILS.items():
            for y in ys:
                c.label("m2", 108, y, net)
        c.label("m3", cls.VDD_M3, 60, "VDD")
        return c.cell

    @classmethod
    def row_end(cls, layout: kdb.Layout, tie: bool = False) -> kdb.Cell:
        """Its VDD gets to the cells on M4, which the array draws. So does the tie of the read bitlines."""
        L, H = cls.ROW_END, cls.HEIGHT
        c = Canvas(layout, f"{cls.NAME}_row_end{'_tie' if tie else ''}")
        for k in range(12):
            c.rect("fin", -L, 27 * k - 3.5, 0, 27 * k + 3.5)
        for x in (-27, -81, -135):
            c.rect("gate", x - 10, 0, x + 10, H)
        for y in (13.5, 202.5, 256.5):  # the NMOS strips stop 25 nm past the last gate
            c.rect("active", -8, y, 0, y + 27)

        # From x=-54 outwards the implants swap over, which turns the actives there into taps.
        for a, b in ((0, 67.5), (189, H)):
            c.rect("nselect", -54, a, 0, b)
            c.rect("pselect", -L, a, -54, b)
        c.rect("pselect", -54, 67.5, 0, 189)
        c.rect("nselect", -L, 67.5, -54, 189)
        c.rect("well", -L, 67.5, 0, 189)
        for y, rail in ((0, 0), (135, 111.5), (243, 224)):  # substrate, well, substrate
            c.rect("active", -116, y - 40.5, -100, y + 40.5)
            c.rect("sdt", -120, y - 40.5, -96, y + 40.5)
            c.rect("lisd", -120, y - 40.5, -96, y + 40.5)
            c.square("v0", -108, rail, 18)
            c.rect("m1", -117, rail - 15, -99, rail + 15)
            c.square("v1", -108, rail, 18)

        for ys in cls.RAILS.values():
            for y in ys:
                c.rect("m2", -L, y - 9, 0, y + 9)
        c.rect("m2", -L, 102.5, -14, 120.5)  # VDD
        for net, x in cls.STRAPS.items():
            c.rect("m3", x - 18, 0, x + 18, H)
            for y in cls.RAILS.get(net, (111.5,)):
                c.rect("v2", x - 18, y - 9, x + 18, y + 9)
        if tie:
            c.rect("m1", -63, 22, -45, 202)
            for y in (36, 72, 111.5, 151, 187.5):  # the write bitlines and VDD
                c.square("v1", -54, y, 18)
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
        cls._gate_ends(c, 0, W, _GATES)
        c.rect("nselect", 0, -L, W, 0)
        for _, x in cls.WORDLINES.values():
            c.rect("m3", x - 9, -14 if tie else -L, x + 9, 0)
            if tie:  # to the VSS rail on the array edge
                c.square("v2", x, 0, 18)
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
