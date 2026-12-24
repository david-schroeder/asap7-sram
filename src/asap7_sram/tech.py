"""ASAP7 layers and grids. All dimensions in nm.

Orientation is fixed by the PDK: fins run horizontally (x), gates vertically (y).
For an SRAM that means wordlines run along y and bitlines along x, so a *row* of the
array is a vertical stripe (pitch along x) and a *column* a horizontal one (pitch along y).
"""

DBU = 0.00025  # um; same as the ASAP7 standard cell GDS. SRAM cells need 0.5 nm coordinates.

FIN_PITCH = 27
FIN_W = 7
CPP = 54  # contacted gate pitch
GATE_W = 20

# name -> (GDS layer, datatype), from the PDK's asap7_TechLib.layermap
LAYERS = {
    "well": (1, 0), "fin": (2, 0), "gate": (7, 0), "gcut": (10, 0), "active": (11, 0),
    "nselect": (12, 0), "pselect": (13, 0), "lig": (16, 0), "lisd": (17, 0), "v0": (18, 0),
    "m1": (19, 0), "m2": (20, 0), "v1": (21, 0), "v2": (25, 0), "m3": (30, 0), "v3": (35, 0),
    "m4": (40, 0), "v4": (45, 0), "m5": (50, 0), "sdt": (88, 0), "slvt": (97, 0), "lvt": (98, 0),
    "sramdrc": (99, 0), "boundary": (100, 0), "sramvt": (110, 0),
}
LABEL_DATATYPE = 2
