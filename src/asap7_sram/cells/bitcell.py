"""6T bitcells.

Contract every bitcell keeps, so that the array and periphery do not care which one they get:
  * origin at the lower left, WIDTH along the bitline (x), HEIGHT along the wordline (y)
  * tiles by mirroring: odd rows are flipped in x, odd columns in y
  * the wordline crosses the cell vertically; BL, BLB, VDD and VSS cross it horizontally on M2,
    centred on the y positions in RAILS
  * shapes shared with a neighbour are drawn in full, crossing the cell edge
"""
import klayout.db as kdb

from .. import tech
from ..geom import Canvas


class Bitcell:
    NAME: str
    FINS: tuple[int, int, int]  # pull-up, pass-gate, pull-down
    WIDTH: float
    HEIGHT: float
    RAILS: dict[str, tuple[float, ...]]

    @classmethod
    def build(cls, layout: kdb.Layout) -> kdb.Cell:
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
    FINS = (1, 1, 1)
    WIDTH = 2 * tech.CPP
    HEIGHT = 8 * tech.FIN_PITCH
    RAILS = {"VSS": (0, 216), "BL": (54,), "VDD": (108,), "BLB": (162,)}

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


def reference_devices(bitcell: type[Bitcell], rows: int, cols: int) -> tuple[list, list[str]]:
    """Intended netlist of a rows x cols tile as (devices, pins), for LVS."""
    from ..verify.lvs import Mos

    pu, pg, pd = bitcell.FINS
    devices = []
    for r in range(rows):
        for c in range(cols):
            wl, bl, blb, q, qb = f"WL{r}", f"BL{c}", f"BLB{c}", f"Q{r}_{c}", f"QB{r}_{c}"
            devices += [
                Mos("pmos_sram", q, qb, "VDD", pu), Mos("pmos_sram", qb, q, "VDD", pu),
                Mos("nmos_sram", q, qb, "VSS", pd), Mos("nmos_sram", qb, q, "VSS", pd),
                Mos("nmos_sram", bl, wl, q, pg), Mos("nmos_sram", blb, wl, qb, pg),
            ]
    pins = [f"WL{r}" for r in range(rows)]
    pins += [f"{n}{c}" for c in range(cols) for n in ("BL", "BLB")]
    return devices, pins + ["VDD", "VSS"]
