"""Write driver, one per bit."""
from ..circuits import WRITE_DRIVER
from ..geom import Canvas
from .periphery import BIT, WRITE_TRACKS
from .sense_amp import BitBlock, UpperHalf, contact, gate_contact, wire


class WriteDriver(BitBlock):
    """Three inverters on the frame of the sense amplifier, every finger six fins wide.

    The lower half makes DN from D (gate x = 135) and WDL from DN (gates 189 and 243). The upper half makes
    WDLB from D (gates 189 and 243). Both outputs go up through M2 to a pair of M3 lines, and from there
    through V3 to M4. The M2 tracks at y = 288 and 576 stay free, so that the sense amplifier's outputs
    can pass.
    """

    NAME = "write_driver"
    CIRCUIT = WRITE_DRIVER
    DEPTH = 486
    WELL = 216
    TAP = 378
    M3 = {"VSS": (27, 261), "VDD": (63, 297)}
    D_TRACK = 612  # M2, y within a bit; D ends 16 nm before the right edge
    _D_LINE = 153  # M3, x
    _OUT = (189, 225)  # M3, x; WDL in the lower half and WDLB in the upper

    @classmethod
    def nets(cls, i: int) -> dict[str, str]:
        return {pin: f"{pin}{i}" for pin in ("D", "WDL", "WDLB")}

    @classmethod
    def _bit_pins(cls):
        return [("m2", cls.DEPTH - 30, cls.D_TRACK, "D"),
                *(("m4", cls._OUT[0], y, net) for net, y in WRITE_TRACKS.items())]

    @classmethod
    def _devices(cls, c: Canvas) -> None:
        for y in (0, BIT / 2, BIT):
            c.rect("gcut", 108, y - 8.5, 270, y + 8.5)
        for half, net in ((c, "WDL"), (UpperHalf(c), "WDLB")):
            cls._output_inverter(half)
            y = WRITE_TRACKS[net]
            c.rect("m4", cls._OUT[0] - 20, y - 12, cls._OUT[1] + 20, y + 12)
            for x in cls._OUT:
                c.rect("v3", x - 9, y - 12, x + 9, y + 12)

        # First inverter: D | DN, next to the VSS and VDD contacts of WDL
        c.rect("active", 100, 13.5, 162, 175.5)
        c.rect("active", 100, 256.5, 162, 418.5)
        contact(c, 108, 13.5, 175.5, [36, 72, 108, 144])
        contact(c, 108, 256.5, 418.5, [288, 324, 360, 396])
        wire(c, "m1", 108, 36, 108, 396)
        c.square("v1", 108, 252, 18)
        wire(c, "m2", 108, 252, 261, 252)  # DN, to the gates of WDL
        gate_contact(c, 124, 162, 198.5, 153)
        wire(c, "m1", 153, 180, 153, 198)
        c.square("v1", 153, 180, 18)
        c.rect("m2", 125, 171, 167, 189)

        # D, from the right edge to the gates of WDLB and up to the first inverter
        c.rect("m2", cls._D_LINE - 14, cls.D_TRACK - 9, cls.DEPTH - 16, cls.D_TRACK + 9)
        wire(c, "m3", cls._D_LINE, 180, cls._D_LINE, cls.D_TRACK)
        for y in (180, cls.D_TRACK):
            c.square("v2", cls._D_LINE, y, 18)

    @classmethod
    def _output_inverter(cls, c) -> None:
        """VSS or VDD | input | output | input | VSS or VDD, with the input on M1 at (261, 252)."""
        for y0, y1, inner, outer, rail in ((13.5, 175.5, [36, 72, 108, 144], [36, 72, 108], 0),
                                           (256.5, 418.5, [288, 324, 360, 396], [324, 360, 396], 324)):
            c.rect("active", 154, y0, 278, y1)
            contact(c, 216, y0, y1, inner)
            for x in (162, 270):
                contact(c, x, y0, y1, outer)  # one V0 less, to stay clear of the gate contacts
                wire(c, "m1", x, rail, x, outer[-1])
                c.square("v1", x, rail, 18)
        gate_contact(c, 178, 270, 233.5, 261)
        c.rect("m1", 252, 220, 270, 266)
        c.square("v1", 261, 252, 18)

        wire(c, "m1", 216, 36, 216, 396)
        for y in (36, 72, 360, 396):
            c.square("v1", 216, y, 18)
            wire(c, "m2", cls._OUT[0], y, cls._OUT[1], y)
            for x in cls._OUT:
                c.square("v2", x, y, 18)
        for x in cls._OUT:  # past the M4 track at the far end
            c.rect("m3", x - 9, 22, x + 9, 413)
