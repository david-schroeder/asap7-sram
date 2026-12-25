"""Wordline drivers: a NAND2 and an inverter per row, with room to decode the row address.

From the bottom of the block up, the active strips are
  * NAND2 pull-downs of rows 4k and 4k+1, then those of rows 4k+2 and 4k+3. A row has only two gates, and
    its stack ends on its own output, which the row next to it cannot share. Every second pair of rows
    therefore sits one strip higher, and the gates of the other pair pass by.
  * NAND2 pull-ups, one strip across all rows
  * inverter pull-ups and pull-downs, one strip each across all rows, with two fingers of six fins per row

Inputs and outputs of the NAND2 are on the same gate columns as the inverter, separated by a gate cut.
Below the transistors is the decode zone. XA and XB cross it as straight M1 stubs over their gates, and M2 is
free there for LINES address lines along x.
"""
import klayout.db as kdb

from .. import circuits
from ..geom import Canvas, dbu
from .periphery import END, Block

ROW = 108
XA, XB = 27, 81  # gate columns within a row, and also the M1 stubs
_MID = 54  # the row's output column

# Active strips (y0, y1). M2 supply rails are 36 wide and centred on _RAILS.
_NAND_N = ((580.5, 661.5), (688.5, 769.5))
_NAND_P = (823.5, 904.5)
_INV_P = (985.5, 1147.5)
_INV_N = (1201.5, 1363.5)
_WELL = (796.5, 1174.5)
_RAILS = {_NAND_N[0]: (634,), _NAND_N[1]: (729,), _NAND_P: (864,),
          _INV_P: (1039.5, 1093.5), _INV_N: (1255.5, 1309.5)}
_IN_LIG = 554  # contacts from the XA and XB stubs to their gates
_WLB_LIG = 952  # contact from the NAND2 output to the inverter gates
_TOP = 1404
_GCUTS = (525.5, 918.5, _TOP)

# In line with the array's own, for an array with one ring of dummies.
_TAP = -216
_IMPLANT_SWAP = -162
_STRAPS = {"VDD": -162, "VSS": -234}


class WlDriver(Block):
    NAME = "wl_driver"
    CIRCUIT = circuits.WL_DRIVER
    SIDE = "row"
    GROUP = 4
    DEPTH = _TOP
    LINES = 16  # M2 tracks in the decode zone, enough for 8 + 8 predecoded lines or 64 rows
    LOWER = 0  # how far the decode zone reaches below y = 0 of the active strips

    @staticmethod
    def line_y(j: int) -> float:
        """Centre of the j-th M2 track of the decode zone."""
        return 27 + 36 * j

    @classmethod
    def nets(cls, i: int, predecode: tuple[int, int] | None = None) -> dict[str, str]:
        a, b = (i % predecode[0], i // predecode[0]) if predecode else (i, i)
        return {"XA": f"XA{a}", "XB": f"XB{b}", "WL": f"WL{i}"}

    @classmethod
    def build(cls, layout: kdb.Layout, units: int, predecode: tuple[int, int] | None = None) -> kdb.Cell:
        """With predecode=(a, b), a + b address lines run along the block, and row i listens to XA[i % a]
        and XB[i // a]. Exactly one wordline of the a * b rises when one line of each kind is high."""
        if units < cls.GROUP or units % cls.GROUP:
            raise ValueError(f"rows must be a multiple of {cls.GROUP}")
        if predecode and (units != predecode[0] * predecode[1] or not cls._fits(*predecode)):
            raise ValueError(f"{predecode} lines cannot decode {units} rows on {cls.LINES} tracks")
        suffix = "_decoder_{}x{}".format(*predecode) if predecode else ""
        c = Canvas(layout, f"{cls.NAME}_{units}{suffix}")
        width = ROW * units

        group, end = cls._group(layout), cls._end(layout)
        for x in range(0, width, ROW * cls.GROUP):
            c.cell.insert(kdb.CellInstArray(group.cell_index(), kdb.Trans(dbu(x), dbu(cls.LOWER))))
        c.cell.insert(kdb.CellInstArray(end.cell_index(), kdb.Trans(0, dbu(cls.LOWER))))
        c.cell.insert(kdb.CellInstArray(end.cell_index(), kdb.Trans(2, True, dbu(width), dbu(cls.LOWER))))

        def stub(i, x):
            return ROW * i + (ROW - x if i % 2 else x)

        if predecode:
            a, b = predecode
            rows = [(f"XA{i % a}", stub(i, XA), f"XB{i // a}", stub(i, XB)) for i in range(units)]
            cls._address_lines(c, a, b, rows, width)
        for i in range(units):
            nets = cls.nets(i)
            c.label("m1", ROW * i + _MID, cls.DEPTH - 10, nets["WL"])
            if not predecode:
                c.label("m1", stub(i, XA), 25, nets["XA"])
                c.label("m1", stub(i, XB), 25, nets["XB"])
        for net, x in _STRAPS.items():
            c.label("m3", x, 10, net)
            c.label("m3", width - x, 10, net)
        return c.cell

    @classmethod
    def _fits(cls, a: int, b: int) -> bool:
        return a + b <= cls.LINES

    @classmethod
    def _address_lines(cls, c: Canvas, a: int, b: int, rows: list[tuple[str, float, str, float]],
                       width: float) -> None:
        """The lines, and their vias to the stubs of each row, given as (XA net, x, XB net, x)."""
        tracks = [cls.line_y(j) for j in range(cls.LINES)]
        cls._on_m2(c, {f"XA{j}": tracks[j] for j in range(a)}, [r[:2] for r in rows], width)
        cls._on_m2(c, {f"XB{j}": tracks[a + j] for j in range(b)}, [r[2:] for r in rows], width)

    @staticmethod
    def _on_m2(c: Canvas, lines: dict[str, float], stubs: list[tuple[str, float]], width: float) -> None:
        for net, y in lines.items():
            c.rect("m2", -END, y - 9, width + END, y + 9)
            c.label("m2", 0, y, net)
        for net, x in stubs:
            c.square("v1", x, lines[net], 18)

    @classmethod
    def _group(cls, layout: kdb.Layout) -> kdb.Cell:
        """Four rows. The supply contacts on both edges are shared with the neighbours."""
        W = ROW * cls.GROUP
        c = Canvas(layout, f"{cls.NAME}_group")
        cls._frame(c, 0, W)
        for (y0, y1), select in (((-cls.LOWER, _WELL[0]), "nselect"), (_WELL, "pselect"),
                                 ((_WELL[1], _TOP), "nselect")):
            c.rect(select, 0, y0, W, y1)
        for strip in (_NAND_P, _INV_P, _INV_N):
            c.rect("active", -8, strip[0], W + 8, strip[1])
        for k, strip in enumerate(_NAND_N):
            c.rect("active", 2 * ROW * k - 8, strip[0], 2 * ROW * (k + 1) + 8, strip[1])
            cls._supply(c, 2 * ROW * k + ROW, (strip,))
        for x in range(0, W + 1, ROW):
            cls._supply(c, x, (_NAND_P, _INV_P))
            cls._supply(c, x, (_INV_N,))

        for i in range(cls.GROUP):
            x = ROW * i + _MID
            for gate in (x - 27, x + 27):  # XA and XB, whichever way round
                c.square("lig", gate, _IN_LIG, 22)
                c.square("v0", gate, _IN_LIG, 18)
                c.rect("m1", gate - 9, 16 - cls.LOWER, gate + 9, cls.line_y(cls.LINES - 1) - cls.LOWER + 14)
            # NAND2 output: pull-downs on the pair's outer edge, pull-ups in the middle, inverter gates
            strip = _NAND_N[i // 2]
            side = 1 if i % 2 else -1
            y = strip[1] - 13.5
            cls._contact(c, x + side * _MID, strip)
            c.square("v0", x + side * _MID, y, 18)
            x0, x1 = sorted((x - side * 9, x + side * (_MID + 14)))
            c.rect("m1", x0, y - 9, x1, y + 9)
            cls._contact(c, x, _NAND_P)
            c.square("v0", x, _RAILS[_NAND_P][0], 18)
            c.rect("lig", x - 38, _WLB_LIG - 11, x + 38, _WLB_LIG + 11)
            c.square("v0", x, _WLB_LIG, 18)
            c.rect("m1", x - 9, y - 9, x + 9, _WLB_LIG + 14)
            # wordline
            for strip in (_INV_P, _INV_N):
                cls._contact(c, x, strip)
                cls._v0_column(c, x, strip)
            c.rect("m1", x - 9, sum(_INV_P) / 2 - 50, x + 9, _TOP)
        return c.cell

    @classmethod
    def _end(cls, layout: kdb.Layout) -> kdb.Cell:
        """Dummy gates, taps and supply straps left of the first row. The right end is mirrored."""
        c = Canvas(layout, f"{cls.NAME}_end")
        cls._frame(c, -END, 0)
        for (y0, y1), select, tap in (((-cls.LOWER, _WELL[0]), "nselect", "pselect"), (_WELL, "pselect", "nselect"),
                                      ((_WELL[1], _TOP), "nselect", "pselect")):
            c.rect(select, _IMPLANT_SWAP, y0, 0, y1)
            c.rect(tap, -END, y0, _IMPLANT_SWAP, y1)
        for strips in (*((s,) for s in _NAND_N), (_NAND_P, _INV_P), (_INV_N,)):
            for y0, y1 in strips:
                c.rect("active", _TAP - 8, y0, _TAP + 8, y1)
            cls._supply(c, _TAP, strips)
        for net, x in _STRAPS.items():
            c.rect("m3", x - 18, -cls.LOWER, x + 18, _TOP)
            for strip in (_NAND_P, _INV_P) if net == "VDD" else (*_NAND_N, _INV_N):
                for y in _RAILS[strip]:
                    c.rect("v2", x - 18, y - 9, x + 18, y + 9)
        return c.cell

    @classmethod
    def _frame(cls, c: Canvas, x0: float, x1: float) -> None:
        """What runs through the whole block: fins, gates and their cuts, well and supply rails."""
        for y in range(-cls.LOWER, _TOP + 1, 27):
            c.rect("fin", x0, y - 3.5, x1, y + 3.5)
        for x in range(x0 + 27, x1, 54):
            c.rect("gate", x - 10, -cls.LOWER, x + 10, _TOP)
        for y in (-cls.LOWER, *_GCUTS):
            c.rect("gcut", x0, y - 8.5, x1, y + 8.5)
        c.rect("well", x0, _WELL[0], x1, _WELL[1])
        for ys in _RAILS.values():
            for y in ys:
                c.rect("m2", x0, y - 18, x1, y + 18)
        c.rect("boundary", x0, -cls.LOWER, x1, _TOP)

    @staticmethod
    def _contact(c: Canvas, x: float, strip: tuple[float, float]) -> None:
        for layer in ("sdt", "lisd"):
            c.rect(layer, x - 12, strip[0], x + 12, strip[1])

    @staticmethod
    def _v0_column(c: Canvas, x: float, strip: tuple[float, float]) -> None:
        ys = _RAILS[strip]
        mid = sum(ys) / len(ys)
        for y in (mid,) if len(ys) == 1 else (mid - 36, mid, mid + 36):
            c.square("v0", x, y, 18)

    @classmethod
    def _supply(cls, c: Canvas, x: float, strips: tuple[tuple[float, float], ...]) -> None:
        """Contact the strips at x and join them to their M2 rails through one M1 line."""
        for strip in strips:
            cls._contact(c, x, strip)
            cls._v0_column(c, x, strip)
            for y in _RAILS[strip]:
                c.rect("v1", x - 9, y - 18, x + 9, y + 18)
        c.rect("m1", x - 9, _RAILS[strips[0]][0] - 23, x + 9, _RAILS[strips[-1]][-1] + 23)


class LongWlDriver(WlDriver):
    """The same for 128 rows: 8 XA lines on M4 and up to 16 XB lines on M2, with a decode zone three fins deeper.

    M2 has no room for all 24. XA is the one to move, because it carries the timing of the wordline and M4 has a
    quarter of the resistance; XB is there long before. Two of the M2 tracks hold the way up from the XA stubs. The
    M4 tracks are those that keep M4_WIDE_SPACE to the supply lines which macro_layout draws across the data path.
    They are on the M4 grid only where macro.datapath puts the block, 270 below column 0.
    """

    LINES = 18
    LOWER = 81
    DEPTH = _TOP + LOWER
    XA_TRACKS = (246, 294, 342, 390, 438, 486, 774, 822)  # M4, y, counted like the active strips
    _UP = (11, 10)  # M2 tracks for the way up, in even and odd rows

    @classmethod
    def _fits(cls, a: int, b: int) -> bool:
        return a == len(cls.XA_TRACKS) and b + len(cls._UP) <= cls.LINES

    @classmethod
    def _address_lines(cls, c: Canvas, a: int, b: int, rows: list[tuple[str, float, str, float]],
                       width: float) -> None:
        free = [cls.line_y(j) for j in range(cls.LINES) if j not in cls._UP]
        cls._on_m2(c, {f"XB{j}": free[j] for j in range(b)}, [r[2:] for r in rows], width)
        lines = {f"XA{j}": cls.LOWER + y for j, y in enumerate(cls.XA_TRACKS)}
        for net, y in lines.items():
            c.rect("m4", 0, y - 12, width + END, y + 12)
            c.label("m4", width, y, net)
        for i, (net, x, _, _) in enumerate(rows):
            up, y = cls.line_y(cls._UP[i % 2]), lines[net]
            c.square("v1", x, up, 18)
            c.rect("m2", x - 20, up - 9, x + 20, up + 9)  # any shorter and its sides count as tips
            c.square("v2", x, up, 18)
            c.rect("m3", x - 9, min(up - 14, y - 17), x + 9, max(up + 14, y + 17))
            c.rect("v3", x - 9, y - 12, x + 9, y + 12)


def driver(rows: int) -> type[WlDriver]:
    """The block for an array with this many rows."""
    return WlDriver if rows <= 64 else LongWlDriver
