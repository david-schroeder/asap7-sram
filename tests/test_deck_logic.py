"""Does the DRC deck notice what the design rule manual forbids outside of SRAMDRC?

Same method as test_deck.py. The base is a small block of the PDK's standard cells, with tap cells at the
ends and a mirrored second row, plus one via stack from M1 to M4 next to it. Each case damages one copy,
or draws something small at `FREE`, where the base is empty. Most cases miss their limit by 0.25 nm.
LEGAL holds edits that are exactly within the rules and must stay clean.

Coordinates are nm with the lower left corner of the first row at the origin. In that row TAPCELL starts
at x = 0, INVx1 at 108, NAND2xp5 at 270 and TAPCELL at 486.
"""
import klayout.db as kdb
import pytest
from conftest import needs_klayout, needs_pdk
from test_deck import add, cut
from test_pdk_baseline import library

from asap7_sram import geom, tech
from asap7_sram.verify import drc

FREE = 1300, 0


def free(layer, *rect):
    x, y = FREE
    x0, y0, x1, y1 = rect
    return add(layer, x + x0, y + y0, x + x1, y + y1)


def via(n, at=(0, 0), under=(6, 6, 6, 6), over=(13, 13, 0, 0)):
    """Via n at FREE + at. `under` and `over` are the metal's margins left, right, below, above, or None."""
    x, y = at
    top = y + (24 if n == 3 else 18)  # as wide as minimum M4
    out = [free(f"v{n}", x, y, x + 18, top)]
    for metal, margins in ("lisd" if n == 0 else f"m{n}", under), (f"m{n + 1}", over):
        if margins:
            left, right, below, above = margins
            out.append(free(metal, x - left, y - below, x + 18 + right, top + above))
    return out


def vias(n, dx, dy, over=(13, 13, 0, 0), over2=(13, 13, 0, 0)):
    """Two vias, the second one moved by (dx, dy), on one plate of the metal below."""
    plate = free("lisd" if n == 0 else f"m{n}", -30, -30, 100, 100)
    return [plate, *via(n, under=None, over=over), *via(n, (dx, dy), None, over2)]


CASES = {
    "WELL.W.1": [free("well", 0, 0, 107.75, 200)],
    "WELL.W.2": [free("well", 0, 0, 200, 53.75)],
    "WELL.S.1": [free("well", 0, 0, 200, 100), free("well", 0, 207.75, 200, 300)],
    "WELL.S.2": [free("well", 0, 0, 200, 100), free("well", 253.75, 0, 400, 100)],
    "WELL.A.1A": [free("well", 0, 0, 100, 58)],
    "WELL.A.1B": [free("well", 0, 0, 400, 400), cut("well", 1420, 120, 1520, 178)],
    "WELL.GATE.EX.1": [cut("well", 0, 100, 10.25, 500)],
    "WELL.GATE.EX.1/edge on gate": [cut("well", 0, 100, 17, 500)],
    "WELL.GATE.EX.1/edge in gate": [cut("well", 0, 100, 27, 500)],
    "WELL.GATE.EX.2": [cut("well", 108, 135, 162, 150.25)],
    "WELL.GATE.EX.2/edge on gate end": [cut("well", 108, 135, 162, 157)],
    "FIN.W.1": [cut("fin", 0, 10, 594, 10.25)],
    "FIN.W.1/too wide": [add("fin", 0, 9.75, 594, 10)],
    "FIN.W.2": [free("fin", 0, 0, 107.75, 7)],
    "FIN.S.1": [cut("fin", 0, 10, 594, 11), add("fin", 0, 17, 594, 18)],
    "FIN.S.1/too far": [cut("fin", 0, 16, 594, 17), add("fin", 0, 9, 594, 10)],
    "FIN.S.1/fin missing": [cut("fin", 0, 37, 594, 44)],
    "FIN.AUX.1": [add("fin", 300, 17, 400, 20)],
    "GATE.W.1": [cut("gate", 17, -10, 17.25, 560)],
    "GATE.W.1/too wide": [add("gate", 16.75, -5, 17, 545)],
    "GATE.W.2": [free("gate", 0, 0, 20, 39.75)],
    "GATE.S.1": [free("gate", 0, 0, 20, 100), free("gate", 54.25, 0, 74.25, 100)],
    "GATE.S.1/gate missing": [cut("gate", 179, -10, 199, 560)],
    "GATE.S.1/two gates missing": [free("gate", 0, 0, 20, 100), free("gate", 162, 0, 182, 100)],
    "GATE.S.2": [free("gate", 0, 0, 20, 100), free("gate", 53.75, 0, 73.75, 100)],
    "GATE.S.3": [free("gate", 0, 0, 20, 100)],
    "GATE.AUX.1": [add("gate", 199, 0, 210, 20)],
    "GATE.AUX.2": [cut("gate", 179, 115, 199, 120)],
    "GATE.ACTIVE.AUX.3": [cut("active", 190, 27, 224, 108)],
    "GATE.ACTIVE.AUX.3/on gate edge": [cut("active", 199, 27, 224, 108)],
    "GATE.ACTIVE.EX.1": [cut("gate", 179, 111.75, 199, 155)],
    "GATE.ACTIVE.EX.1/cut": [add("gcut", 162, 111.75, 216, 157)],
    "GATE.ACTIVE.EX.1/flush": [cut("gate", 179, 108, 199, 155)],
    "GATE.ACTIVE.EX.1/ends in ACTIVE": [cut("gate", 179, 100, 199, 155)],
    "GATE.ACTIVE.EX.2": [cut("active", 154, 27, 154.25, 108)],
    "GATE.ACTIVE.S.4": [add("active", 153.75, 27, 154, 108)],
    "ACTIVE.FIN.EX.1": [cut("active", 154, 27, 224, 27.25)],
    "ACTIVE.FIN.EX.1/edge on fin": [cut("active", 154, 27, 224, 37)],
    "ACTIVE.FIN.EX.1/edge in fin": [cut("active", 154, 27, 224, 40)],
    "ACTIVE.W.1": [free("active", 0, 0, 60, 26.75)],
    "ACTIVE.W.2": [free("active", 0, 0, 60, 40)],
    "ACTIVE.W.2/step": [cut("active", 204, 27, 224, 40)],
    "ACTIVE.W.3": [cut("active", 46, 27, 46.25, 108)],
    "ACTIVE.S.1": [free("active", 0, 0, 60, 54), free("active", 0, 80.75, 60, 134.75)],
    "ACTIVE.S.2A": [add("active", 315.75, 27, 316, 108)],
    "ACTIVE.S.2B": [free("active", 0, 0, 60, 54), free("active", 97.75, 0, 160, 54)],
    "ACTIVE.WELL.S.4": [add("well", 0, 134.75, 594, 135)],
    "ACTIVE.WELL.S.4/touching": [add("well", 0, 108, 594, 135)],
    "ACTIVE.WELL.EN.1": [cut("well", 0, 135, 594, 135.25)],
    "ACTIVE.WELL.EN.1/flush": [cut("well", 0, 135, 594, 162)],
    "ACTIVE.WELL.EN.1/half outside": [cut("well", 0, 135, 594, 200)],
    "ACTIVE.A.1A": [free("active", 0, 0, 31.75, 27)],
    "ACTIVE.A.1B": [free("active", 0, 0, 200, 81), cut("active", 1360, 27, 1391.75, 54)],
    "ACTIVE.AUX.1": [cut("nselect", 200, 0, 486, 135)],
    "ACTIVE.AUX.1/half n, half p": [cut("nselect", 189, 0, 486, 135), add("pselect", 189, 0, 486, 135)],
    "ACTIVE.AUX.1/flush": [cut("nselect", 108, 108, 486, 135)],
    "ACTIVE.AUX.3": [cut("active", 204, 54, 224, 81)],
    "ACTIVE.LUP.1/no well tap": [cut("active", x, 162, x + 16, 378) for x in (46, 532)],
    "SRAM.ACTIVE.AUX.2": [add("sramdrc", 224, 27, 260, 108)],
    "GCUT.W.1": [cut("gcut", 270, 129.75, 324, 157)],
    "GCUT.ACTIVE.S.1": [add("gcut", 162, 111.75, 216, 157)],
    "GCUT.GATE.EX.1": [cut("gcut", 161.75, 113, 162, 157)],
    "GCUT.GATE.S.2": [add("gcut", 162, 113, 162.25, 157)],
    "GCUT.S.3": [add("gcut", 108, 56.75, 162, 113)],
    "GCUT.AUX.1": [free("gcut", 0, 0, 54, 44)],
    "GCUT.AUX.2": [cut("gcut", 140, 113, 162, 157)],
    "GCUT.AUX.2/on gate edge": [cut("gcut", 145, 113, 162, 157)],
    "GCUT.AUX.3": [add("gcut", 162, 100, 216, 157)],
    "GCUT.AUX.3/touching": [add("gcut", 162, 108, 216, 157)],
    "NSELECT.ACTIVE.EN.1": [cut("nselect", 108, 0, 108.25, 135)],
    "NSELECT.ACTIVE.EN.2": [cut("nselect", 108, 134.75, 486, 135)],
    "NSELECT.GATE.EX.1": [cut("nselect", 108, 0, 118.25, 135)],
    "NSELECT.GATE.EX.1/edge on gate": [cut("nselect", 108, 0, 125, 135)],
    "NSELECT.GATE.EX.1/edge in gate": [cut("nselect", 108, 0, 135, 135)],
    "NSELECT.GATE.EX.2": [cut("nselect", 108, 119.75, 486, 135)],
    "PSELECT.ACTIVE.EN.1": [cut("pselect", 108, 135, 108.25, 405)],
    "PSELECT.ACTIVE.EN.2": [cut("pselect", 108, 135, 486, 135.25)],
    "PSELECT.GATE.EX.1": [cut("pselect", 108, 135, 118.25, 405)],
    "PSELECT.GATE.EX.2": [cut("pselect", 108, 135, 486, 150.25)],
    "NSELECT.PSELECT.AUX.1": [add("nselect", 108, 135, 486, 135.25)],
    "VT.AUX.2": [add("lvt", 108, 0, 297, 135), add("slvt", 296.75, 0, 486, 135)],
    "SDT.W.1": [cut("sdt", 150, 27, 150.25, 108)],
    "SDT.W.2": [cut("sdt", 150, 27, 174, 81.25)],
    "SDT.W.3": [cut("sdt", 150, 27, 174, 40)],
    "SDT.S.1": [add("sdt", 174, 27, 174.25, 108)],
    "SDT.GATE.S.2": [add("sdt", 228, 27, 228.25, 108)],
    "SDT.ACTIVE.OV.1": [cut("active", 150, 27, 176, 81.25)],
    "SDT.LISD.OV.2": [cut("lisd", 150, 0, 174, 81.25)],
    "SDT.GATE.AUX.1": [add("sdt", 174, 27, 185, 108)],
    "SDT.GATE.AUX.1/touching": [add("sdt", 174, 27, 179, 108)],
    "SDT.ACTIVE.AUX.2": [cut("sdt", 150, 27, 174, 54)],
    "SDT.ACTIVE.AUX.2/past ACTIVE": [cut("active", 150, 27, 176, 54)],
    "SDT.ACTIVE.AUX.3": [free("sdt", 0, 0, 24, 54), free("lisd", 0, 0, 24, 54)],
    "SDT.ACTIVE.AUX.3/touching": [free("sdt", 0, 0, 24, 54), free("lisd", 0, 0, 24, 54),
                                  free("active", 0, 54, 60, 108)],
    "SDT.LISD.AUX.4": [cut("lisd", 150, 107.75, 174, 108)],
    "LISD.W.1": [cut("lisd", 204, 27, 204.25, 108)],
    "LISD.A.1": [free("lisd", 0, 0, 24, 26.75)],
    "SRAM.LISD.AUX.1": [free("lisd", 0, 0, 24, 54), free("sramdrc", 24, 0, 60, 54)],
    "LIG.W.1": [free("lig", 0, 0, 15.75, 40)],
    "LIG.LISD.S.6": [free("lig", 0, 0, 40, 20), free("lisd", 53.75, 0, 90, 40)],
    "LIG.LISD.S.7": [free("lig", 0, 0, 40, 20), free("lisd", 50, 31, 90, 80)],
    "LIG.SDT.S.8": [free("lig", 0, 0, 40, 20), free("sdt", 53.75, 0, 80, 54)],
    "LIG.GATE.S.9A": [free("gate", 0, 0, 20, 100), free("lig", -10, 113.75, 30, 130)],
    "LIG.GATE.S.9B": [free("gate", 0, 0, 20, 100), free("lig", 36.75, 40, 80, 60)],
    "LIG.GATE.S.10": [add("lig", 324, 112.75, 362, 126)],
    "LIG.GATE.S.10/over channel": [add("lig", 324, 100, 362, 126)],
    "LIG.GCUT.S.11": [add("gcut", 162, 150.75, 216, 157)],
    "LIG.A.1": [free("lig", 0, 0, 16, 20)],
    "LIG.LISD.A.2": [free("lisd", 0, 0, 24, 60), free("lig", 14, 48, 54, 78)],
    "LIG.GATE.A.3": [free("gate", 0, 0, 20, 100), free("lig", -10, 84.25, 30, 101)],
    "LIG.GATE.AUX.1": [cut("lig", 350, 126, 362, 144)],
    "LIG.GATE.AUX.1/on gate edge": [cut("lig", 361, 126, 362, 144)],
    "LIG.GATE.EX.1": [cut("lig", 361.75, 126, 362, 144)],
    "SRAM.LIG.AUX.2": [free("lig", 0, 0, 40, 20), free("sramdrc", 40, 0, 60, 54)],
    "LIG.LISD.OV.1": [free("lisd", 0, 0, 24, 60), free("lig", 16.25, 0, 60, 20)],
    "LIG.LISD.OV.1/touching": [free("lisd", 0, 0, 24, 60), free("lig", 24, 0, 60, 20)],
    "V0.W.1": [cut("v0", 207, 27, 207.25, 45)],
    "V0.M1.EN.1": via(0, over=(4.75, 4.75, 0, 0)),
    "V0.LISD.EN.2": via(0, under=(2.75, 6, 2.75, 6)),
    "V0.LISD.EN.2/half outside": via(0, under=(6, 6, -9, 6)),
    "V0.LISD.EN.3": [cut("lisd", 150, 0, 150.25, 108)],
    "V0.LIG.EN.4": [add("lig", 200, 8, 232, 8.25)],
    "V0.LIG.AUX.2": [add("lig", 200, 8, 232, 9)],
    "V0.LIG.AUX.2/edge inside": [add("lig", 200, 8, 232, 12)],
    "V0.LIG.A.1": [cut("lig", 200, -8, 232, -7.75)],
    "V0.AUX.1": [cut("lisd", 204, 27, 228, 45)],
    "V0.AUX.1/no M1": [cut("m1", 202, 27, 234, 45)],
    "V0.M1.AUX.3": via(0, over=(13, 13, 0, 1)),
    "V0.M1.AUX.3/half an edge": [*via(0), free("m1", 0, 18, 9, 60)],
    "V1.M1.EN.1": via(1, under=(5, 1.75, 5, 1.75)),
    "V1.M1.EN.1/4.75 and 2": via(1, under=(4.75, 2, 4.75, 2)),
    "V1.M2.EN.2": via(1, over=(4.75, 4.75, 0, 0)),
    "V1.AUX.1": via(1, under=(6, 6, -0.25, 6)),
    "V1.AUX.1/no M2": via(1, over=None),
    "V1.M2.AUX.2": via(1, over=(13, 13, 0, 1)),
    "V1.M2.AUX.2/half an edge": [*via(1), free("m2", 0, 18, 9, 60)],
    "V2.M2.EN.1": via(2, under=(5, 4.75, 5, 4.75)),
    "V2.M3.EN.2": via(2, over=(4.75, 4.75, 0, 0)),
    "V2.AUX.1": via(2, under=(6, 6, -0.25, 6)),
    "V2.M3.AUX.2": via(2, over=(13, 13, 0, 1)),
    "V3.M3.EN.1": via(3, under=(5, 4.75, 5, 4.75)),
    "V3.M4.EN.2": via(3, over=(11, 10.75, 0, 0)),
    "V3.AUX.1": via(3, under=(6, 6, -0.25, 6)),
    "V3.M4.AUX.2": via(3, over=(13, 13, 0, 96)),
    # M4 tracks run from 0 to 24 and from 48 to 72
    "M4.W.1": [free("m4", 0, 0, 100, 23.75)],
    "M4.W.2": [free("m4", 0, 0, 100, 504)],
    "M4.W.3": [free("m4", 0, 0, 100, 48)],
    "M4.W.3/long": [free("m4", 0, 0, 600, 48)],
    "M4.W.4": [free("m4", 0, 0, 100, 72)],
    "M4.W.5": [free("m4", 0, 0, 43.75, 24)],
    "M4.S.1": [free("m4", 0, 0, 100, 24), free("m4", 0, 47.75, 100, 71.75)],
    "M4.S.2": [free("m4", 0, 0, 100, 24), free("m4", 139.75, 0, 240, 24)],
    "M4.S.3": [free("m4", 0, 0, 100, 24), free("m4", 139.75, 48, 240, 72)],
    "M4.S.3/no distance": [free("m4", 0, 0, 100, 24), free("m4", 100, 48, 240, 72)],
    "M4.S.4": [free("m4", 0, 0, 200, 24), free("m4", 39.75, 48, 240, 72)],
    "M4.S.4/right ends": [free("m4", 0, 48, 200, 72), free("m4", 0, 0, 239.75, 24)],
    "M4.S.5": [free("m4", 0, 0, 100, 24), free("m4", 56.25, 48, 200, 72)],
    "M4.AUX.1": [free("m4", 0, 12, 100, 36)],
    "M4.AUX.2": [free("m4", 0, 24, 100, 48)],
    "M4.AUX.3": [free("m4", 0, 0, 200, 24), free("m4", 0, 24, 100, 120)],
    "M4.AUX.4": [free("m4", 0, 24, 100, 144)],
}
LEGAL = {
    "13 fins": [free("nselect", -46, -27, 106, 378), free("active", 0, 0, 60, 351)],
    "LIG 14 from LISD": [free("lig", 0, 0, 40, 20), free("lisd", 54, 0, 90, 40)],
    "LIG 15 from LISD, corners": [free("lig", 0, 0, 40, 20), free("lisd", 49, 32, 90, 80)],
    "LIG 10 from LISD, same net": [free("lisd", 0, 0, 24, 100), free("lig", 0, 0, 60, 20),
                                   free("lisd", 34, 30, 60, 100), free("lisd", 0, 76, 60, 100)],
    "wide M4": [free("m4", 0, 0, 100, 120), free("m4", 0, 144, 600, 360)],
    "M4 ends 40 apart": [free("m4", 0, 0, 200, 24), free("m4", 40, 48, 240, 72), free("m4", 280, 0, 340, 24)],
    "M4 ends flush": [free("m4", 0, 0, 100, 24), free("m4", 0, 48, 100, 72)],
    "M4 44 side by side": [free("m4", 0, 0, 100, 24), free("m4", 56, 48, 200, 72)],
    "M4 ends two tracks apart": [free("m4", 0, 0, 100, 24), free("m4", 110, 96, 210, 120)],
}

for name in ("nselect", "pselect", "slvt", "lvt", "sramvt"):
    CASES |= {
        f"{name.upper()}.W.1": [free(name, 0, 0, 107.75, 200)],
        f"{name.upper()}.W.2": [free(name, 0, 0, 200, 53.75)],
    }
for name in ("slvt", "lvt", "sramvt"):  # drawn over the NMOS of the first row
    CASES |= {
        f"{name.upper()}.ACTIVE.EN.1": [add(name, 108.25, 0, 486, 135)],
        f"{name.upper()}.ACTIVE.EN.2": [add(name, 108, 0, 486, 134.75)],
        f"{name.upper()}.GATE.EX.1": [add(name, 118.25, 0, 486, 135)],
        f"{name.upper()}.GATE.EX.2": [add(name, 108, 0, 486, 119.75)],
    }
    LEGAL[f"{name} over the transistors"] = [add(name, 108, 0, 486, 135)]

# Side, tip-to-side, tip-to-tip and corner spacing: a pair 0.25 nm too close and one at the limit
for name, limits in {"lisd": (18, 25, 27), "lig": (18, 25, 27, 31, 31), "m1": (18, 25, 27, 31, 31, 20),
                     "m2": (18, 25, 27, 31, 31, 20), "m3": (18, 25, 27, 31, 31, 20)}.items():
    for i, limit in enumerate(limits, 1):
        def pair(gap):
            if i == 6:  # 12, 16 and 20 make a right triangle
                return [free(name, 0, 0, 40, 40), free(name, 52, 36 + gap, 92, 76 + gap)]
            low, high = ((36.25, 36.25), (36.25, 36), (24, 36), (23.75, 23.75), (23.75, 24))[i - 1]
            return [free(name, 0, 0, low, 100), free(name, 0, 100 + gap, high, 200 + gap)]
        CASES[f"{name.upper()}.S.{i}"] = pair(limit - 0.25)
        LEGAL[f"{name.upper()}.S.{i}"] = pair(limit)

for name in ("m1", "m2", "m3"):
    CASES |= {
        f"{name.upper()}.W.1": [free(name, 0, 0, 17.75, 100)],
        f"{name.upper()}.A.1": [free(name, 0, 0, 18, 27.75)],
        # the corners of the first and the last are 18.8 apart, the sides between them a legal 18
        f"{name.upper()}.S.6/next to sides": [free(name, 0, 0, 100, 40), free(name, 0, 58, 99, 100),
                                              free(name, 117, 48, 160, 100)],
    }

LEFT, RIGHT = (60, 0, 0, 0), (0, 60, 0, 0)  # metal that ends flush with the via on one side
for n in range(3):
    CASES |= {
        f"V{n}.W.1": [*via(n)[1:], free(f"v{n}", 0, 0, 17.75, 18)],
        f"V{n}.S.1": vias(n, 35.75, 0),
        f"V{n}.S.1/next track": vias(n, 0, 35.75),
        f"V{n}.S.1/not aligned": vias(n, 9, 44.75),
        f"V{n}.S.2": vias(n, 32, 36),
        f"V{n}.S.3": vias(n, 41.75, 36, LEFT, RIGHT),
        f"V{n}.S.4": vias(n, 38, 36, over2=RIGHT),
    }
    LEGAL |= {
        f"V{n}": via(n),
        f"V{n} with smallest metal": via(n, under=[(3, 3, 3, 6), (5, 2, 0, 3), (5, 5, 0, 0)][n], over=(0, 10, 0, 0)),
        f"V{n}.S.1": vias(n, 36, 0),
        f"V{n}.S.1/next track": vias(n, 0, 36),
        f"V{n}.S.1/not aligned": vias(n, 9, 45),
        f"V{n}.S.2": vias(n, 32.5, 36),
        f"V{n}.S.3": vias(n, 42, 36, LEFT, RIGHT),
        f"V{n}.S.4": vias(n, 38.25, 36, (13, 5, 0, 0), RIGHT),
    }
CASES |= {
    "V3.W.1": [*via(3)[1:], free("v3", 0, 0, 17.75, 24)],
    "V3.S.1": vias(3, 35.75, 0),
    "V3.S.1/not aligned": vias(3, 9, 48),
    # M4 on its tracks is 24 apart and always caps V3, so these need M4 that breaks other rules as well
    "V3.S.2": vias(3, 32, 42),
    "V3.S.3": vias(3, 41.75, 42, LEFT, RIGHT),
    "V3.S.4": vias(3, 38, 42, over2=RIGHT),
}
LEGAL |= {"V3": via(3), "V3 with smallest metal": via(3, under=(5, 5, 0, 0), over=(11, 15, 0, 0)),
          "V3.S.1": vias(3, 36, 0), "V3.S.1/next track": vias(3, 0, 48), "V3.S.2": vias(3, 18, 48, (13, 53, 0, 0), (31, 35, 0, 0))}


def base(ly):
    """Two rows of standard cells and, right of them, a stack of V1, V2 and V3."""
    src, top = library("R"), ly.create_cell("base")
    boundary = src.layer(*tech.LAYERS["boundary"])
    for row in range(2):
        x = 0
        for name in ("TAPCELL", "INVx1", "NAND2xp5", "TAPCELL"):
            cell = src.cell(f"{name}_ASAP7_75t_R")
            copy = ly.create_cell(cell.name)
            copy.copy_tree(cell)
            top.insert(kdb.CellInstArray(copy.cell_index(), kdb.Trans(0, bool(row), x, geom.dbu(540 * row))))
            x += cell.bbox(boundary).right
    top.flatten(-1, True)
    for layer, *rect in (("m1", 1000, 0, 1018, 200), ("v1", 1000, 90, 1018, 108), ("m2", 990, 90, 1110, 108),
                         ("v2", 1080, 90, 1098, 108), ("m3", 1080, 40, 1098, 300), ("v3", 1080, 192, 1098, 216),
                         ("m4", 1060, 192, 1160, 216)):
        top.shapes(ly.layer(*tech.LAYERS[layer])).insert(kdb.Box(*map(geom.dbu, rect)))
    return top


def damaged(ly, source, name, changes):
    cell = ly.create_cell(name)
    cell.copy_tree(source)
    for layer, rect, adding in changes:
        shapes = cell.shapes(ly.layer(*tech.LAYERS[layer]))
        before = kdb.Region(shapes)
        box = kdb.Region(kdb.Box(*map(geom.dbu, rect)))
        after = before + box if adding else before - box
        after.merge()
        assert not (after ^ before).is_empty(), f"{name}: damage changes nothing"
        shapes.clear()
        shapes.insert(after)
    return cell


@pytest.fixture(scope="module")
def fired(tmp_path_factory):
    """Name of a case, or of a LEGAL one after "legal: ", -> set of rules that fired on its copy."""
    ly = geom.new_layout()
    source = base(ly)
    edits = {"undamaged": [], **CASES, **{f"legal: {n}": c for n, c in LEGAL.items()}}
    # Room for everything the deck searches (1 um), and a multiple of the 48 nm of the M4 tracks
    dx, dy, per_line = 2500, 1920, 16
    sites = {(i % per_line * dx, i // per_line * dy): (n, damaged(ly, source, n, c))
             for i, (n, c) in enumerate(edits.items())}
    # A diagonal edge
    corner = damaged(ly, source, "GEOMETRY.NONORTHOGONAL", [])
    corner.shapes(ly.layer(*tech.LAYERS["m2"])).insert(
        kdb.Polygon([kdb.Point(geom.dbu(x), geom.dbu(y)) for x, y in ((1300, 0), (1300, 100), (1400, 0))]))
    sites[0, -dy] = "GEOMETRY.NONORTHOGONAL", corner
    # Two copies without substrate taps. The first is 25 um from the taps of the others, the second is 50 um
    # from them and 25 um from the first.
    no_taps = [cut("active", x, y, x + 16, y + 81) for x in (46, 532) for y in (27, 432)]
    for i, name in enumerate(("tap in reach", "tap out of reach"), 1):
        sites[(per_line - 1) * dx + 25000 * i, 0] = name, damaged(ly, source, name, no_taps)
    top = ly.create_cell("deck_test")
    for (x, y), (_, cell) in sites.items():
        top.insert(kdb.CellInstArray(cell.cell_index(), kdb.Trans(geom.dbu(x), geom.dbu(y))))
    out = {n: set() for n, _ in sites.values()}
    for m in drc.run(geom.write_gds(ly, top, tmp_path_factory.mktemp("deck") / "deck.gds")):
        site, = ((x, y) for x, y in sites if -100 <= m.bbox[0] - x < 2400 and -100 <= m.bbox[1] - y < 1820)
        out[sites[site][0]].add(m.rule)
    return out


@needs_pdk
@needs_klayout
def test_undamaged_copy_is_clean(fired):
    assert fired["undamaged"] == set()


@needs_pdk
@needs_klayout
@pytest.mark.parametrize("case", [*CASES, "GEOMETRY.NONORTHOGONAL"])
def test_deck_notices(fired, case):
    assert case.partition("/")[0] in fired[case]


@needs_pdk
@needs_klayout
@pytest.mark.parametrize("case", LEGAL)
def test_deck_allows(fired, case):
    assert fired[f"legal: {case}"] == set()


@needs_pdk
@needs_klayout
def test_latchup_distance_is_to_the_nearest_tap(fired):
    assert "ACTIVE.LUP.1" not in fired["tap in reach"]
    assert "ACTIVE.LUP.1" in fired["tap out of reach"]
