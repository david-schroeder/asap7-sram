"""Sense amplifier, one per bit, and the frame it shares with the write driver."""
import klayout.db as kdb

from .. import tech
from ..circuits import SENSE_AMP
from ..geom import Canvas, dbu
from .periphery import BIT, MUX, READ_TRACKS, Block

END_CELL = 108  # how far the end cells reach past the first and the last bit
_VSS = range(0, BIT + 1, 216)  # M2 rails within a bit
_VDD = range(108, BIT, 216)


class BitBlock(Block):
    """A block with one circuit per MUX columns: identical bits stacked along y, with an end cell below
    the first and above the last.

    Every bit has NMOS at the bottom and top and one well in the middle, from y = WELL to BIT - WELL. The
    well stays 54 nm away from the right edge, and from the left one too unless a block says otherwise. A column at
    the right holds the taps.
    """

    SIDE = "column"
    PER = MUX
    WELL: float
    WELL_LEFT: float = 54
    TAP: float  # x of the tap column's centre
    M3: dict[str, tuple[float, ...]]  # lines that run the full length of the block, 18 wide
    WIDE: dict[str, float] = {}  # those that are 36 wide. They are driven through M1 at this x, over their gates

    @classmethod
    def build(cls, layout: kdb.Layout, units: int) -> kdb.Cell:
        if units < 1 or units % cls.GROUP:
            raise ValueError(f"{cls.NAME}: columns must be a multiple of {cls.GROUP}")
        bits = units // cls.PER
        c = Canvas(layout, f"{cls.NAME}_{units}")
        bit = layout.cell(f"{cls.NAME}_bit") or cls._bit(layout)
        end = layout.cell(f"{cls.NAME}_end") or cls._end(layout)
        for i in range(bits):
            c.cell.insert(kdb.CellInstArray(bit.cell_index(), kdb.Trans(kdb.Vector(0, dbu(BIT * i)))))
        c.cell.insert(kdb.CellInstArray(end.cell_index(), kdb.Trans()))
        c.cell.insert(kdb.CellInstArray(end.cell_index(), kdb.Trans(0, True, 0, dbu(BIT * bits))))
        for net, xs in cls.M3.items():
            metal, x = ("m1", cls.WIDE[net]) if net in cls.WIDE else ("m3", xs[0])
            c.label(metal, x, -END_CELL + 20, net)
        for i in range(bits):
            for metal, x, y, pin in cls._bit_pins():
                c.label(metal, x, BIT * i + y, cls.nets(i)[pin])
        return c.cell

    @classmethod
    def _bit(cls, layout: kdb.Layout) -> kdb.Cell:
        c = Canvas(layout, f"{cls.NAME}_bit")
        cls._frame(c, 0, BIT)
        cls._devices(c)
        return c.cell

    @classmethod
    def _devices(cls, c: Canvas) -> None:
        raise NotImplementedError

    @classmethod
    def _bit_pins(cls) -> list[tuple[str, float, float, str]]:
        """Labels of one bit as (metal, x, y, pin)."""
        raise NotImplementedError

    @classmethod
    def _end(cls, layout: kdb.Layout) -> kdb.Cell:
        """Runs gates, fins and control lines on past the last bit and cuts the gates there."""
        c = Canvas(layout, f"{cls.NAME}_end")
        cls._frame(c, -END_CELL, 0)
        c.rect("gcut", 0, -END_CELL - 8.5, cls.DEPTH, -END_CELL + 8.5)
        for x in cls.WIDE.values():
            c.rect("m1", x - 9, -END_CELL, x + 9, 0)
        return c.cell

    @classmethod
    def _frame(cls, c: Canvas, y0: float, y1: float) -> None:
        """Gates, fins, implants, well, taps, supply rails and M3 lines between y0 and y1."""
        split = cls.TAP - 54  # transistors left of it, taps right of it
        for x in range(27, int(cls.DEPTH), tech.CPP):
            c.rect("gate", x - 10, y0, x + 10, y1)
        for y in range(int(y0), int(y1) + 1, tech.FIN_PITCH):
            c.rect("fin", 0, y - 3.5, cls.DEPTH, y + 3.5)
        c.rect("boundary", 0, y0, cls.DEPTH, y1)
        for net, xs in cls.M3.items():
            half = 18 if net in cls.WIDE else 9
            for x in xs:
                c.rect("m3", x - half, y0, x + half, y1)
        if y1 <= 0:
            c.rect("nselect", 0, y0, split, y1)
            c.rect("pselect", split, y0, cls.DEPTH, y1)
            return
        lo, hi = cls.WELL, BIT - cls.WELL
        c.rect("well", cls.WELL_LEFT, lo, cls.TAP + 54, hi)
        c.rect("pselect", 0, lo, split, hi)
        c.rect("nselect", split, lo, cls.DEPTH, hi)
        for a, b in ((0, lo), (hi, BIT)):
            c.rect("nselect", 0, a, split, b)
            c.rect("pselect", split, a, cls.DEPTH, b)
        for net, ys in (("VSS", _VSS), ("VDD", _VDD)):
            for y in ys:
                c.rect("m2", 0, y - 9, cls.DEPTH, y + 9)
                for x in cls.M3.get(net, ()):
                    c.square("v2", x, y, 18)
        for y in (0, 324, BIT - 324, BIT):  # substrate, well, well, substrate
            c.rect("active", cls.TAP - 8, y - 40.5, cls.TAP + 8, y + 40.5)
            contact(c, cls.TAP, y - 40.5, y + 40.5, [y])
            c.rect("m1", cls.TAP - 9, y - 15, cls.TAP + 9, y + 15)
            c.square("v1", cls.TAP, y, 18)


def contact(c: Canvas, x: float, y0: float, y1: float, v0: list[float]) -> None:
    """Contact over the full height of an active, with V0 at the given heights."""
    c.rect("sdt", x - 12, y0, x + 12, y1)
    c.rect("lisd", x - 12, y0, x + 12, y1)
    for y in v0:
        c.square("v0", x, y, 18)


def gate_contact(c: Canvas, x0: float, x1: float, y: float, via: float) -> None:
    """LIG over the gates between x0 and x1, with a V0 centred on x = via."""
    c.rect("lig", x0, y - 8, x1, y + 8)
    c.square("v0", via, y, 18)


def wire(c: Canvas, layer: str, x0: float, y0: float, x1: float, y1: float) -> None:
    """18 nm wire between two via centres on one track, 14 nm longer than them at both ends."""
    if x0 == x1:
        c.rect(layer, x0 - 9, y0 - 14, x0 + 9, y1 + 14)
    else:
        c.rect(layer, x0 - 14, y0 - 9, x1 + 14, y0 + 9)


class UpperHalf:
    """Draws rectangles mirrored about the middle of the bit; with both=True also where they were given."""

    def __init__(self, canvas: Canvas, both: bool = False):
        self.canvas, self.both = canvas, both

    def rect(self, layer: str, x0: float, y0: float, x1: float, y1: float) -> None:
        if self.both:
            self.canvas.rect(layer, x0, y0, x1, y1)
        self.canvas.rect(layer, x0, BIT - y1, x1, BIT - y0)

    def square(self, layer: str, xc: float, yc: float, size: float) -> None:
        h = size / 2
        self.rect(layer, xc - h, yc - h, xc + h, yc + h)


class SenseAmp(BitBlock):
    """Latch sense amplifier. The half that holds RDL is drawn below y = 432 and mirrored for RDLB.

    Gates from the left: SAE at x = 81, the other half's output at 135, SPCB at 189. SAE and SPCB run
    through the whole block. In each half one NMOS strip holds half of the tail device and the cross-coupled
    NMOS, and one PMOS strip the cross-coupled PMOS and the precharge device. The equaliser sits in the
    middle, on the mirror axis.

    Three M3 lines join the halves: RDL, TAIL and RDLB, with VSS on either side of them. Every M2 wire of
    either output crosses both the RDL and the RDLB line, so that swapping the halves only swaps vias.
    The four V2 of `_CROSSING` in each bit are the only shapes that are not mirror images, because the
    two halves have to drive each other.
    """

    NAME = "sense_amp"
    CIRCUIT = SENSE_AMP
    DEPTH = 432
    WELL = 243
    TAP = 324
    M3 = {"SAE": (27,), "SPCB": (279,), "VSS": (72, 216), "VDD": (324,)}
    WIDE = {"SAE": 63, "SPCB": 207}
    OUTPUTS = {"RDL": 288, "RDLB": BIT - 288}  # M2, y within a bit; they end 16 nm before the right edge
    _LINES = {"RDL": 108, "TAIL": 144, "RDLB": 180}  # M3, x
    _OWN, _OTHER = 288, 252  # M2 tracks in the lower half: this half's output, and the other's
    _CROSSING = (("RDL", _OWN), ("RDLB", _OTHER), ("RDLB", BIT - _OWN), ("RDL", BIT - _OTHER))

    @classmethod
    def nets(cls, i: int) -> dict[str, str]:
        return {"RDL": f"RDL{i}", "RDLB": f"RDLB{i}", "SAE": "SAE", "SPCB": "SPCB"}

    @classmethod
    def _bit_pins(cls):
        return [("m2", 10, y, net) for net, y in READ_TRACKS.items()]

    @classmethod
    def _devices(cls, c: Canvas) -> None:
        rdl, tail, rdlb = cls._LINES.values()
        half = UpperHalf(c, both=True)

        # NMOS: VSS | SAE | TAIL | other output | own output
        half.rect("active", 46, 40.5, 170, 202.5)
        contact(half, 54, 40.5, 202.5, [117, 153, 189])
        contact(half, 108, 40.5, 202.5, [90, 126, 162])
        contact(half, 162, 40.5, 202.5, [90, 126, 162])
        # PMOS: VDD | other output | own output | SPCB | VDD
        half.rect("active", 100, 283.5, 224, 364.5)
        contact(half, 108, 283.5, 364.5, [324])
        contact(half, 162, 283.5, 364.5, [294])
        contact(half, 216, 283.5, 364.5, [294])
        # Equaliser: RDL | SPCB | RDLB
        c.rect("active", 154, 391.5, 224, 472.5)
        for x in (162, 216):
            contact(c, x, 391.5, 472.5, [414, 450])

        # The middle gate belongs to one half, so it is cut on both sides of the equaliser and between bits.
        half.rect("gcut", 108, -8.5, 162, 8.5)
        half.rect("gcut", 108, 369.5, 162, 386.5)
        gate_contact(half, 108, 146, cls._OTHER, 117)
        gate_contact(half, 54, 92, 0, 63)     # SAE
        gate_contact(half, 178, 216, 0, 207)  # SPCB

        for x, line in ((x, cls.M3[net][0]) for net, x in cls.WIDE.items()):
            wire(half, "m1", x, -36, x, 36)
            for y in (-36, 36):
                half.square("v1", x, y, 18)
                half.rect("m2", min(x - 14, line - 23), y - 9, max(x + 14, line + 23), y + 9)
                half.rect("v2", line - 18, y - 9, line + 18, y + 9)

        wire(half, "m1", 54, 117, 54, 216)  # VSS
        half.square("v1", 54, 216, 18)
        wire(half, "m1", 108, 324, 108, 324)  # VDD
        half.square("v1", 108, 324, 18)
        wire(half, "m1", 216, 108, 216, 294)  # VDD; the metal above it belongs to the equaliser
        half.square("v1", 216, 108, 18)

        wire(half, "m1", 108, 90, 108, 162)  # TAIL
        half.square("v1", 108, 162, 18)
        wire(half, "m2", rdl, 162, rdlb, 162)
        half.square("v2", tail, 162, 18)

        wire(half, "m1", 162, 90, 162, 294)  # own output
        half.square("v1", 162, cls._OWN, 18)
        half.rect("m2", 13, cls._OWN - 9, cls.DEPTH - 16, cls._OWN + 9)
        wire(half, "m1", 117, cls._OTHER, 117, cls._OTHER)  # the other output, onto the middle gate
        half.square("v1", 117, cls._OTHER, 18)
        wire(half, "m2", rdl, cls._OTHER, rdlb, cls._OTHER)

        # From the read mux: down to the output's own track, which leaves this one to the equaliser.
        read = READ_TRACKS["RDL"]
        half.rect("m2", 0, read - 9, 41, read + 9)
        wire(half, "m1", 27, cls._OWN, 27, read)
        for y in (cls._OWN, read):
            half.square("v1", 27, y, 18)

        for x, y, line in ((162, 360, rdl), (216, 396, rdlb)):  # equaliser
            wire(c, "m1", x, 360, x, BIT - 360)
            half.square("v1", x, y, 18)
            wire(half, "m2", rdl, y, 216, y)
            half.square("v2", line, y, 18)

        wire(c, "m3", rdl, cls._OTHER, rdl, BIT - cls._OTHER)
        wire(c, "m3", rdlb, cls._OTHER, rdlb, BIT - cls._OTHER)
        wire(c, "m3", tail, 162, tail, BIT - 162)
        for net, y in cls._CROSSING:
            c.square("v2", cls._LINES[net], y, 18)
