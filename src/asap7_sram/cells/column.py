"""The blocks that carry the bitlines: precharge, write mux and read mux. See periphery.py for the frame.

All three are built the same way. Every transistor sits in one strip of three fins on the VDD track in
the middle of the column. Control lines run along y on M1, and each column reaches its line through a
horizontal LIG bar near its lower edge, which also joins the column's gates.

The precharge block moves all bitlines 18 nm towards VSS, and they stay there up to the read mux. That frees
the two M2 tracks next to VDD in every column, the only way from M1 up to M3. Every control line uses them for a
wide M3 line in parallel, with a seventh of its resistance or less. The two are joined once per bit and at both ends.

BL and BLB have the same number of contacts, the same diffusion and nearly the same metal in each block.
"""
import klayout.db as kdb

from .. import circuits, tech
from ..geom import Canvas
from .periphery import BIT, BL_ENTRY, BL_TRACKS, MUX, READ_TRACKS, WRITE_TRACKS, Block

PITCH = 8 * tech.FIN_PITCH
ENDS = 135  # height of the end zones, which hold the taps
STRIP = (67.5, 148.5)
TAP = 67.5  # distance of the tap contacts from the first and last column
FREE = 72  # M2, y of the free track on the BL side of a column
_MAX_COLUMNS = 256  # keeps the middle column within 30 um of a tap (ACTIVE.LUP.1)


class _Column:
    """Draws in the frame of one column, which is upside down for odd ones."""

    def __init__(self, canvas: Canvas, index: int):
        self.canvas, self.index = canvas, index

    def y(self, y: float) -> float:
        return PITCH * self.index + (PITCH - y if self.index % 2 else y)

    def rect(self, layer: str, x0: float, y0: float, x1: float, y1: float) -> None:
        a, b = sorted((self.y(y0), self.y(y1)))
        self.canvas.rect(layer, x0, a, x1, b)

    def square(self, layer: str, x: float, y: float, size: float = 18) -> None:
        self.canvas.square(layer, x, self.y(y), size)

    def contact(self, x: float, y0: float = STRIP[0], y1: float = STRIP[1]) -> None:
        """Source or drain contact, with its LISD reaching from y0 to y1."""
        self.rect("sdt", x - 12, STRIP[0], x + 12, STRIP[1])
        self.rect("lisd", x - 12, y0, x + 12, y1)

    def bitline(self, x: float, upper: bool, v0: float | None = None) -> None:
        """Contact on BL (or BLB, if `upper`) that reaches below the M2 track at y = 54 (162), where
        its V0 is unless `v0` says otherwise."""
        self.contact(x, *((STRIP[0], 171) if upper else (45, STRIP[1])))
        self.square("v0", x, v0 or (162 if upper else 54))


class _BitlineBlock(Block):
    SIDE = "column"
    PMOS: bool
    LINES: dict[str, float]  # control line -> x on M1; column i uses line i % len(LINES)
    STRAPS: dict[str, tuple[float, int]]  # control line -> x on M3, and the column of each bit where they join
    STRAP_WIDTH = 36
    ENTRY = BL_TRACKS  # y of the bitlines at the left edge
    GATES: tuple[tuple[float, ...], ...]  # x of the gates over each active strip
    CUT = True  # whether every column has gates of its own
    TAPS: tuple[float, ...]

    @classmethod
    def _start(cls, layout: kdb.Layout, units: int) -> tuple[Canvas, list[_Column]]:
        """Everything the three blocks share: front end, gate contacts, control lines, supply rails."""
        if units < 1 or units % cls.GROUP or units > _MAX_COLUMNS:
            raise ValueError(f"{cls.NAME}: columns must be a multiple of {cls.GROUP}, at most {_MAX_COLUMNS}")
        c = Canvas(layout, f"{cls.NAME}_{units}")
        cols = [_Column(c, i) for i in range(units)]
        D, top = cls.DEPTH, PITCH * units
        y0, y1 = -ENDS, top + ENDS

        for k in range(round((y1 - y0) / tech.FIN_PITCH) + 1):
            y = y0 + tech.FIN_PITCH * k
            c.rect("fin", 0, y - 3.5, D, y + 3.5)
        for k in range(round(D / tech.CPP)):
            c.rect("gate", 17 + tech.CPP * k, y0, 37 + tech.CPP * k, y1)
        for y in (y0, *(range(0, top + 1, PITCH) if cls.CUT else ()), y1):
            c.rect("gcut", 0, y - 8.5, D, y + 8.5)
        device, tap = ("pselect", "nselect") if cls.PMOS else ("nselect", "pselect")
        c.rect(device, 0, 0, D, top)
        c.rect(tap, 0, y0, D, 0)
        c.rect(tap, 0, top, D, y1)
        if cls.PMOS:
            c.rect("well", 0, y0, D, y1)
        c.rect("boundary", 0, y0, D, y1)
        for x in cls.TAPS:
            for y in (-TAP, top + TAP):
                c.rect("active", x - 8, y - 27, x + 8, y + 27)
                c.rect("sdt", x - 12, y - 27, x + 12, y + 27)
                c.rect("lisd", x - 12, y - 27, x + 12, y + 27)
                c.square("v0", x, y, 18)

        lines = list(cls.LINES.items())
        for net, x in lines:
            c.rect("m1", x - 9, y0, x + 9, y1)
            c.label("m1", x, y0 + 20, net)
        gates = [x for strip in cls.GATES for x in strip]
        for col in cols:
            for strip in cls.GATES:
                col.rect("active", strip[0] - 35, STRIP[0], strip[-1] + 35, STRIP[1])
            line = lines[col.index % len(lines)][1]
            # The bar ends 12 past a V0, or 1 past the dummy gate if that gate is in the way.
            left = 16 if line == 36 else min(line - 12, gates[0] - 11)
            col.rect("lig", left, 14, gates[-1] + 11, 30)
            col.square("v0", line, 22)

        for i in range(units + 1):
            c.rect("m2", 0, PITCH * i - 9, D, PITCH * i + 9)
            c.label("m2", 20, PITCH * i, "VSS")
        for col in cols:
            col.rect("m2", 0, 99, D, 117)
            c.label("m2", 20, col.y(108), "VDD")
            for net, y in cls.ENTRY.items():
                c.label("m2", 5, col.y(y), f"{net}{col.index}")
        cls._straps(c, cols)
        return c, cols

    @classmethod
    def _straps(cls, c: Canvas, cols: list[_Column]) -> None:
        """The M3 lines, and their joints to M1."""
        top = PITCH * len(cols)
        for k, (net, (x, column)) in enumerate(cls.STRAPS.items()):
            m1, x0, x1 = cls.LINES[net], x - cls.STRAP_WIDTH / 2, x + cls.STRAP_WIDTH / 2
            c.rect("m3", x0, -ENDS, x1, top + ENDS)
            ends = [y for d in ((72,) if k % 2 else (36, 108)) for y in (-d, top + d)]  # two lines share the tracks
            for y in (*ends, *(col.y(FREE) for col in cols[column::MUX])):
                c.square("v1", m1, y, 18)
                c.rect("m2", min(m1 - 9, x0) - 5, y - 9, max(m1 + 9, x1) + 5, y + 9)
                c.rect("v2", x0, y - 9, x1, y + 9)


class Precharge(_BitlineBlock):
    """One strip per column: VDD | BL | BLB | VDD. The gates run through all columns. The bitlines move to
    BL_TRACKS right behind the left edge."""

    NAME = "precharge"
    CIRCUIT = circuits.PRECHARGE
    DEPTH = 324
    PMOS = True
    LINES = {"PCHB": 72}
    STRAPS = {"PCHB": (99, 0)}
    STRAP_WIDTH = 72  # the line with the largest load, and the wordline has to wait for it
    ENTRY = BL_ENTRY
    GATES = ((135, 189, 243),)
    CUT = False
    TAPS = SUPPLY = (108, 270)

    @classmethod
    def nets(cls, i: int) -> dict[str, str]:
        return {"BL": f"BL{i}", "BLB": f"BLB{i}", "PCHB": "PCHB"}

    @classmethod
    def build(cls, layout: kdb.Layout, units: int) -> kdb.Cell:
        c, cols = cls._start(layout, units)
        for x in cls.SUPPLY:  # M1 joins the VDD rails and the well taps
            c.rect("m1", x - 9, -TAP - 14, x + 9, PITCH * units + TAP + 14)
        for col in cols:
            for x in cls.SUPPLY:
                col.contact(x)
                col.square("v0", x, 108)
                col.square("v1", x, 108)
            for x, upper in ((162, False), (216, True)):
                def bl(layer, x0, y0, x1, y1):
                    col.rect(layer, x0, PITCH - y0 if upper else y0, x1, PITCH - y1 if upper else y1)
                col.bitline(x, upper)
                bl("m1", x - 9, 22, x + 9, 68)
                bl("v1", x - 9, 27, x + 9, 45)
                bl("m2", 0, 45, 30, 63)
                bl("m2", 12, 27, 30, 63)
                bl("m2", 12, 27, cls.DEPTH, 45)
        return c.cell


class WriteMux(_BitlineBlock):
    """Two strips per column, WDL | BL | WDL and WDLB | BLB | WDLB, so each bitline has one contact
    between two gates. The write lines run along the bit on M1, and go up to M3 and M4 on the free tracks."""

    NAME = "write_mux"
    CIRCUIT = circuits.WRITE_MUX
    DEPTH = 486
    PMOS = False
    LINES = {"WY0": 36, "WY1": 72, "WY2": 252, "WY3": 288}
    STRAPS = {"WY0": (36, 0), "WY1": (90, 3), "WY2": (261, 3), "WY3": (315, 0)}
    GATES = ((135, 189), (351, 405))
    WRITE = {"WDL": (108, 216), "WDLB": (324, 432)}  # x of the M1 lines
    TAPS = (108, 216, 324, 432)
    LANDING = {"WDL": 216, "WDLB": 432}  # x of the V3

    @classmethod
    def nets(cls, i: int) -> dict[str, str]:
        b = i // MUX
        return {"BL": f"BL{i}", "BLB": f"BLB{i}", "WY": f"WY{i % MUX}", "WDL": f"WDL{b}", "WDLB": f"WDLB{b}"}

    @classmethod
    def build(cls, layout: kdb.Layout, units: int) -> kdb.Cell:
        c, cols = cls._start(layout, units)
        D, top = cls.DEPTH, PITCH * units
        for x in cls.TAPS:  # substrate taps to the outer VSS rails
            for y, out in ((0, -1), (top, 1)):
                a, b = sorted((y + out * (TAP + 14), y - out * 14))
                c.rect("m1", x - 9, a, x + 9, b)
                c.square("v1", x, y, 18)
        for col in cols:
            for x, upper in ((162, False), (378, True)):
                def bl(layer, x0, y0, x1, y1):
                    col.rect(layer, x0, PITCH - y0 if upper else y0, x1, PITCH - y1 if upper else y1)
                col.bitline(x, upper)
                bl("m1", x - 9, 22, x + 9, 68)
                bl("v1", x - 9, 27, x + 9, 45)
                bl("m2", 0, 27, D, 45)
            for a, b in cls.WRITE.values():
                for x in (a, b):
                    col.contact(x)
                    col.square("v0", x, 81)
                    col.square("v0", x, 135)
                col.rect("m1", a, 99, b, 117)
        for bit in range(units // MUX):
            y0 = BIT * bit
            for net, xs in cls.WRITE.items():
                for x in xs:
                    c.rect("m1", x - 9, y0 + 50, x + 9, y0 + BIT - 50)
                # M1 up to M3 on the free track of column 1 or 2, then along y to the M4 track
                x, y4 = cls.LANDING[net], y0 + WRITE_TRACKS[net]
                y2 = y0 + (360 if net == "WDL" else 504)
                c.square("v1", x, y2, 18)
                c.rect("m2", x - 20, y2 - 9, x + 20, y2 + 9)
                c.square("v2", x, y2, 18)
                c.rect("m3", x - 9, min(y2 - 14, y4 - 17), x + 9, max(y2 + 14, y4 + 17))
                c.rect("v3", x - 9, y4 - 12, x + 9, y4 + 12)
                c.rect("m4", x - 24, y4 - 12, x + 24, y4 + 12)
                c.label("m4", x, y4, f"{net}{bit}")
        return c.cell


class ReadMux(_BitlineBlock):
    """Two strips per column, BL | RDL and BLB | RDLB. RDL and RDLB run along the bit on M1.

    RDL leaves on the M2 track of BL1, so BL has to end before RDL while BLB goes on to the second
    strip. BL gets that length back as a longer M1 pad, and RDLB gets as much M2 as RDL."""

    NAME = "read_mux"
    CIRCUIT = circuits.READ_MUX
    DEPTH = 378
    PMOS = True
    LINES = {"YB0": 36, "YB1": 72, "YB2": 198, "YB3": 234}
    STRAPS = {"YB0": (36, 0), "YB1": (90, 3), "YB2": (198, 3), "YB3": (252, 0)}  # RDL and RDLB are in the way in 1 and 2
    GATES = ((135,), (297,))
    READ = {"RDL": 162, "RDLB": 324}  # x of the M1 lines
    TAPS = (324,)
    SUPPLY = 360  # M1 line that joins the VDD rails and the well taps

    @classmethod
    def nets(cls, i: int) -> dict[str, str]:
        b = i // MUX
        return {"BL": f"BL{i}", "BLB": f"BLB{i}", "YB": f"YB{i % MUX}", "RDL": f"RDL{b}", "RDLB": f"RDLB{b}"}

    @classmethod
    def build(cls, layout: kdb.Layout, units: int) -> kdb.Cell:
        c, cols = cls._start(layout, units)
        top = PITCH * units
        c.rect("m1", cls.SUPPLY - 9, -TAP - 9, cls.SUPPLY + 9, top + TAP + 9)
        for y in (-TAP, top + TAP):
            c.rect("m1", cls.TAPS[0] - 14, y - 9, cls.SUPPLY + 9, y + 9)
        for col in cols:
            col.square("v1", cls.SUPPLY, 108)
            # BLB's M1 is just long enough to count as a side, not a tip, for the control line next to it.
            # BL's V0 sits higher than its V1 to stay clear of the V0 on the control lines.
            for x, y, upper, v0, m1, end in ((108, BL_TRACKS["BL"], False, 81, (16, 200), 133),
                                             (270, BL_TRACKS["BLB"], True, 162, (153, 194), 279)):
                col.bitline(x, upper, v0)
                col.rect("m1", x - 9, m1[0], x + 9, m1[1])
                col.square("v1", x, y)
                col.rect("m2", 0, y - 9, end, y + 9)
            for x in cls.READ.values():
                col.contact(x)
                col.square("v0", x, 81)
                col.square("v0", x, 135)
        for bit in range(units // MUX):
            y0 = BIT * bit
            for net, x in cls.READ.items():
                c.rect("m1", x - 9, y0 + 50, x + 9, y0 + BIT - 50)
                y = y0 + READ_TRACKS[net]
                c.square("v1", x, y, 18)
                c.rect("m2", 153, y - 9, cls.DEPTH, y + 9)
                c.label("m2", cls.DEPTH - 5, y, f"{net}{bit}")
        return c.cell
