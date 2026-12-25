"""Write drivers, one per bit, with and without a write mask."""
from ..circuits import MASKED_WRITE_DRIVER, WRITE_DRIVER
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
        for half in (c, UpperHalf(c)):
            cls._output_inverter(half)
        cls._up_to_m4(c)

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

        cls._data(c)

    @classmethod
    def _up_to_m4(cls, c: Canvas) -> None:
        for y in WRITE_TRACKS.values():
            c.rect("m4", cls._OUT[0] - 20, y - 12, cls._OUT[1] + 20, y + 12)
            for x in cls._OUT:
                c.rect("v3", x - 9, y - 12, x + 9, y + 12)

    @classmethod
    def _data(cls, c: Canvas) -> None:
        """D, from the right edge to the gates of WDLB and on to the first inverter's M2."""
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


class MaskedWriteDriver(WriteDriver):
    """The write driver with NAND gates at its outputs, one gate pitch deeper.

    The lower half makes DN from D (gate x = 81) and WDL from DN (gates 189 and 243) and WM (135 and 297). The upper
    half makes WDLB from D and WM on the same gates. Those of WM run through both halves. The first inverter needs the
    well to reach the left edge. The sense amplifier's well ends 54 nm before it, which is enough.
    """

    NAME = "masked_write_driver"
    CIRCUIT = MASKED_WRITE_DRIVER
    DEPTH = 540
    WELL_LEFT = 0
    TAP = 432
    WM_TRACK = 684  # M2, y within a bit; WM ends where D does

    @classmethod
    def nets(cls, i: int) -> dict[str, str]:
        return {pin: f"{pin}{i}" for pin in ("D", "WM", "WDL", "WDLB")}

    @classmethod
    def _bit_pins(cls):
        return [*super()._bit_pins(), ("m2", cls.DEPTH - 30, cls.WM_TRACK, "WM")]

    @classmethod
    def _devices(cls, c: Canvas) -> None:
        for y in (0, BIT):
            c.rect("gcut", 54, y - 8.5, 324, y + 8.5)
        c.rect("gcut", 162, BIT / 2 - 8.5, 270, BIT / 2 + 8.5)
        for half in (c, UpperHalf(c)):
            cls._output_nand(half)
        cls._up_to_m4(c)

        # First inverter: DN | D, up to the VSS and VDD contacts of WDL
        c.rect("active", 46, 13.5, 162, 175.5)
        c.rect("active", 46, 256.5, 162, 418.5)
        contact(c, 54, 13.5, 175.5, [36, 72, 108, 144])
        contact(c, 54, 256.5, 418.5, [288, 324, 360, 396])
        wire(c, "m1", 54, 36, 54, 396)
        c.square("v1", 54, 252, 18)
        wire(c, "m2", 54, 252, 261, 252)  # DN, to the gates of WDL
        gate_contact(c, 70, 108, 198.5, 99)
        wire(c, "m1", 99, 180, 99, 198)
        c.square("v1", 99, 180, 18)
        wire(c, "m2", 99, 180, cls._D_LINE, 180)
        cls._data(c)

        # WM, from the right edge to both of its gates
        c.rect("m2", 139, cls.WM_TRACK - 9, cls.DEPTH - 16, cls.WM_TRACK + 9)
        for x0, x1, x in ((124, 162, 153), (286, 324, 315)):
            gate_contact(c, x0, x1, BIT - 198.5, x)
            wire(c, "m1", x, BIT - 198, x, cls.WM_TRACK)
            c.square("v1", x, cls.WM_TRACK, 18)

    @classmethod
    def _output_nand(cls, c) -> None:
        """VSS | WM | input | output | input | WM | VSS, and VDD | WM | output | input | VDD | input | output | WM |
        VDD, with the input on M1 at (261, 252)."""
        c.rect("active", 100, 13.5, 332, 175.5)
        c.rect("active", 100, 256.5, 332, 418.5)
        for xs, y0, rail, v0 in (((108, 324), 13.5, 0, [36, 72, 108]), ((108, 216, 324), 256.5, 324, [324, 360, 396])):
            for x in xs:
                contact(c, x, y0, y0 + 162, v0)
                wire(c, "m1", x, rail, x, v0[-1])
                c.square("v1", x, rail, 18)
        gate_contact(c, 178, 270, 233.5, 261)
        c.rect("m1", 252, 220, 270, 266)
        c.square("v1", 261, 252, 18)

        contact(c, 216, 13.5, 175.5, [36, 72, 108, 144])
        wire(c, "m1", 216, 36, 216, 144)
        for x in (162, 270):
            contact(c, x, 256.5, 418.5, [324, 360, 396])
            wire(c, "m1", x, 324, x, 396)
        for y, xs in ((36, (216,)), (72, (216,)), (360, (162, 270)), (396, (162, 270))):
            for x in xs:
                c.square("v1", x, y, 18)
            wire(c, "m2", min(xs[0], cls._OUT[0]), y, max(xs[-1], cls._OUT[1]), y)
            for x in cls._OUT:
                c.square("v2", x, y, 18)
        for x in cls._OUT:  # past the M4 track at the far end
            c.rect("m3", x - 9, 22, x + 9, 413)
