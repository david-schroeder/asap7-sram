"""The contract every bitcell keeps, and the 6T cell.

The contract, so that the array and periphery do not care which cell they get:
  * TYPE is its schematic, with the ports and the names of their wordlines and bitlines (see ports.py)
  * origin at the lower left, WIDTH along the bitline (x), HEIGHT along the wordline (y)
  * tiles by mirroring: odd rows are flipped in x, odd columns in y
  * wordlines cross the cell vertically, each on the metal and centred on the x position in WORDLINES
  * bitlines, VDD and VSS cross it horizontally on M2, centred on the y positions in RAILS
  * bitlines that find no room on M2 end on a piece of M3, and the array joins those on M4 (see array.m4_tracks).
    LANDINGS gives its x, and the lowest and highest y for the centre of the M4 wire. Such a cell also has VDD on
    M3 at x = VDD_M3 instead of on M2
  * shapes shared with a neighbour are drawn in full, crossing the cell edge

Each bitcell also brings the cells that finish an array around it. Their origin is the array corner
or edge they touch, and they extend from there towards negative x (row_end), negative y (col_end) or
both (corner). The other sides of the array use mirrored copies.
  * row_end closes a column's diffusions, holds its well and substrate taps, and lets everything in RAILS
    through on M2. It joins the supplies of all columns on M3. With tie=True it also ties the bitlines, for
    dummy columns: those of read ports to VSS, so that no current flows when their wordline opens, and all
    others to VDD.
  * col_end closes a row's gates and lets the wordlines through. With tie=True it ties them to VSS, for
    dummy rows.
"""
import klayout.db as kdb

from .. import tech
from ..geom import Canvas
from ..ports import SINGLE, CellType


class Bitcell:
    NAME: str
    TYPE: CellType
    FINS: tuple[int, int, int]  # pull-up, pass-gate, pull-down
    WIDTH: float
    HEIGHT: float
    RAILS: dict[str, tuple[float, ...]]
    WORDLINES: dict[str, tuple[str, float]]
    LANDINGS: dict[str, tuple[float, float, float]] = {}
    VDD_M3: float | None = None
    SWAPS = False  # upside down it is the same cell with BL and BLB swapped, so arrays may name column 0 either way
    ROW_END: float  # width of row_end and corner
    COL_END: float  # height of col_end and corner
    STRAPS: dict[str, float]  # M3 supply centre lines in row_end

    @classmethod
    def build(cls, layout: kdb.Layout) -> kdb.Cell:
        raise NotImplementedError

    @classmethod
    def row_end(cls, layout: kdb.Layout, tie: bool = False) -> kdb.Cell:
        raise NotImplementedError

    @classmethod
    def col_end(cls, layout: kdb.Layout, tie: bool = False) -> kdb.Cell:
        raise NotImplementedError

    @classmethod
    def corner(cls, layout: kdb.Layout) -> kdb.Cell:
        raise NotImplementedError


class Bitcell111(Bitcell):
    """One fin per device, 8 fins by 2 CPP.

    The cell edges sit on the centre of a fin, not between fins. That is what leaves two fin
    pitches between the pull-ups, so every active can be the full 27 nm wide.

    Gate column x=27 holds the left inverter's gate (QB) and the BLB pass-gate; column x=81 the
    BL pass-gate and the right inverter's gate (Q). The cell is symmetric under a 180 degree
    turn, so only the left inverter's half is written down and `both` draws the other half.
    """

    NAME = "bitcell_111"
    TYPE = SINGLE
    FINS = (1, 1, 1)
    WIDTH = 2 * tech.CPP
    HEIGHT = 8 * tech.FIN_PITCH
    RAILS = {"VSS": (0, 216), "BL": (54,), "VDD": (108,), "BLB": (162,)}
    WORDLINES = {"WL": ("m1", 54)}
    SWAPS = True
    ROW_END = 3 * tech.CPP
    COL_END = 2 * tech.FIN_PITCH
    STRAPS = {"VDD": -54, "VSS": -126}

    @classmethod
    def build(cls, layout: kdb.Layout) -> kdb.Cell:
        W, H = cls.WIDTH, cls.HEIGHT
        c = Canvas(layout, cls.NAME)

        def both(layer, x0, y0, x1, y1):
            c.rect(layer, x0, y0, x1, y1)
            c.rect(layer, W - x1, H - y1, W - x0, H - y0)

        # --- front end ---------------------------------------------------------------
        for k in range(9):
            c.rect("fin", 0, 27 * k - 3.5, W, 27 * k + 3.5)
        both("gate", 17, 0, 37, H)
        both("active", 0, 13.5, W, 40.5)     # PD_L, PG_L: one strip along the bitline
        # PU_L, shared with the next row. 25 nm past the gate keeps 92 nm to the next pull-up.
        both("active", -8, 67.5, 62, 94.5)
        both("nselect", 0, 0, W, 54)
        c.rect("pselect", 0, 54, W, 162)
        c.rect("well", 0, 54, W, 162)
        # Gate cuts are one CPP wide (17 nm past the gate on each side) and 17 nm tall.
        both("gcut", 0, -8.5, 54, 8.5)       # QB gate from the neighbouring column's
        both("gcut", 54, 45.5, 108, 62.5)    # BL pass-gate from the Q gate
        for layer in ("sramdrc", "sramvt", "boundary"):
            c.rect(layer, 0, 0, W, H)

        # --- contacts ----------------------------------------------------------------
        # Contacts next to the wordline LIG start above y=13.5 to keep 15 nm to it.
        both("sdt", -12, 13.5, 12, 40.5)     # VSS
        both("lisd", -12, 13.5, 12, 40.5)
        both("sdt", 42, 23, 66, 40.5)        # Q, NMOS side
        both("sdt", 42, 67.5, 66, 94.5)      # Q, PMOS side
        both("lisd", 42, 23, 66, 94.5)       # Q
        both("sdt", 96, 19.5, 120, 40.5)     # BL
        both("lisd", 96, 19.5, 120, 46.5)
        both("sdt", -12, 67.5, 12, 94.5)     # VDD
        both("lisd", -12, 67.5, 12, 94.5)
        both("lig", 58, 73, 86, 89)          # Q onto the right inverter's gate
        both("lig", 45, -8, 86, 8)           # wordline onto the BL pass-gate, shared across y=0

        # --- metal -------------------------------------------------------------------
        c.rect("m1", 45, -9, 63, H + 9)      # wordline
        both("v0", 45, -9, 63, 9)
        both("v0", -9, 18, 9, 36)            # VSS, M1 island shared across y=0
        both("m1", -9, -36, 9, 36)
        both("v1", -9, -9, 9, 9)
        both("v0", 99, 19.5, 117, 37.5)      # BL
        both("m1", 99, 19.5, 117, 65)
        both("v1", 99, 45, 117, 63)
        both("v0", -9, 72, 9, 90)            # VDD
        both("m1", -9, 72, 9, 119)
        both("v1", -9, 99, 9, 117)
        for ys in cls.RAILS.values():
            for y in ys:
                c.rect("m2", 0, y - 9, W, y + 9)

        c.label("m1", 54, 108, "WL")
        for net, ys in cls.RAILS.items():
            for y in ys:
                c.label("m2", 54, y, net)
        return c.cell


    @classmethod
    def row_end(cls, layout: kdb.Layout, tie: bool = False) -> kdb.Cell:
        L, H = cls.ROW_END, cls.HEIGHT
        c = Canvas(layout, f"{cls.NAME}_row_end{'_tie' if tie else ''}")
        for k in range(9):
            c.rect("fin", -L, 27 * k - 3.5, 0, 27 * k + 3.5)
        for x in (-27, -81, -135):
            c.rect("gate", x - 10, 0, x + 10, H)
        # The NMOS strips stop 25 nm past the last gate, as the pull-ups already do.
        c.rect("active", -8, 13.5, 0, 40.5)
        c.rect("active", -8, 175.5, 0, 202.5)

        # From x=-54 outwards the implants swap over, which turns the actives there into taps.
        c.rect("nselect", -54, 0, 0, 54)
        c.rect("nselect", -54, 162, 0, H)
        c.rect("pselect", -54, 54, 0, 162)
        c.rect("pselect", -L, 0, -54, 54)
        c.rect("pselect", -L, 162, -54, H)
        c.rect("nselect", -L, 54, -54, 162)
        c.rect("well", -L, 54, 0, 162)
        for y in (0, 108, 216):  # substrate, well, substrate; three fins each, between two gates
            c.rect("active", -116, y - 40.5, -100, y + 40.5)
            c.rect("sdt", -120, y - 40.5, -96, y + 40.5)
            c.rect("lisd", -120, y - 40.5, -96, y + 40.5)
            c.square("v0", -108, y, 18)
            c.rect("m1", -117, y - 15, -99, y + 15)
            c.square("v1", -108, y, 18)

        for ys in cls.RAILS.values():
            for y in ys:
                c.rect("m2", -L, y - 9, 0, y + 9)
        for net, x in cls.STRAPS.items():
            c.rect("m3", x - 18, 0, x + 18, H)
            for y in cls.RAILS[net]:
                c.rect("v2", x - 18, y - 9, x + 18, y + 9)
        if tie:
            c.rect("m1", -63, 40, -45, 176)
            for y in (54, 108, 162):  # BL, VDD, BLB
                c.square("v1", -54, y, 18)
        for layer in ("sramdrc", "sramvt", "boundary"):
            c.rect(layer, -L, 0, 0, H)
        return c.cell

    @classmethod
    def col_end(cls, layout: kdb.Layout, tie: bool = False) -> kdb.Cell:
        W, L = cls.WIDTH, cls.COL_END
        c = Canvas(layout, f"{cls.NAME}_col_end{'_tie' if tie else ''}")
        cls._gate_ends(c, 0, W, (27, 81))
        c.rect("nselect", 0, -L, W, 0)
        if tie:
            c.square("v1", 54, 0, 18)  # wordline to the VSS rail on the array edge
            c.rect("m1", 45, -14, 63, 0)
        else:
            c.rect("m1", 45, -L, 63, 0)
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


def reference_devices(bitcell: type[Bitcell], rows: int, cols: int,
                      dummy_rows: int = 0, dummy_cols: int = 0) -> tuple[list, list[str]]:
    """Intended netlist of rows x cols cells as (devices, pins), for LVS. The dummy rows and columns
    on each side have their wordlines and bitlines tied as the contract says."""
    from ..verify.lvs import Mos

    kind = bitcell.TYPE
    tied = {bl: "VSS" if p.kind == "r" else "VDD" for p in kind.ports for bl in p.bls}
    devices = []
    for r in range(-dummy_rows, rows + dummy_rows):
        for c in range(-dummy_cols, cols + dummy_cols):
            nets = {"VDD": "VDD", "VSS": "VSS"}
            nets.update({wl: f"{wl}{r}" if 0 <= r < rows else "VSS" for wl in kind.wls})
            nets.update({bl: f"{bl}{c}" if 0 <= c < cols else tied[bl] for bl in kind.bls})
            for m in kind.devices():
                d, g, s = (nets.get(n, f"{n}{r}_{c}") for n in (m.d, m.g, m.s))
                devices.append(Mos(m.model, d, g, s, m.nfin))
    pins = [f"{wl}{r}" for r in range(rows) for wl in kind.wls]
    pins += [f"{bl}{c}" for c in range(cols) for bl in kind.bls]
    return devices, pins + ["VDD", "VSS"]
