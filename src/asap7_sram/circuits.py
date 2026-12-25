"""Transistor-level netlists of the circuits around the array.

These are the reference: layouts are compared against them, and simulations are built from them.
Sizes are fins per device; where a device is drawn with several fingers, nfin is the total.

One bit of the macro uses MUX neighbouring columns. Reading goes through PMOS switches to the sense
lines RDL/RDLB, because bitlines stay close to VDD during a read. Writing goes through NMOS switches
from WDL/WDLB, because a write only has to pull one bitline low.
"""
from dataclasses import dataclass

from .verify.lvs import Mos

MUX = 4


@dataclass(frozen=True)
class Circuit:
    name: str
    pins: tuple[str, ...]
    devices: tuple[Mos, ...]

    def spice(self) -> str:
        """ngspice subcircuit, with bulk tied to the supplies."""
        lines = [f".subckt {self.name} {' '.join(self.pins)}"]
        for i, m in enumerate(self.devices):
            bulk = "VSS" if m.model.startswith("n") else "VDD"
            lines.append(f"N{i} {m.d} {m.g} {m.s} {bulk} 0 {m.model} l=20n nfin={m.nfin}")
        return "\n".join([*lines, f".ends {self.name}"])


def _n(d, g, s, nfin):
    return Mos("nmos_rvt", d, g, s, nfin)


def _p(d, g, s, nfin):
    return Mos("pmos_rvt", d, g, s, nfin)


def bitcell(fins=(1, 1, 1)) -> Circuit:
    pu, pg, pd = fins
    return Circuit("bitcell", ("BL", "BLB", "WL", "Q", "QB", "VDD", "VSS"), (
        Mos("pmos_sram", "Q", "QB", "VDD", pu), Mos("pmos_sram", "QB", "Q", "VDD", pu),
        Mos("nmos_sram", "Q", "QB", "VSS", pd), Mos("nmos_sram", "QB", "Q", "VSS", pd),
        Mos("nmos_sram", "BL", "WL", "Q", pg), Mos("nmos_sram", "BLB", "WL", "QB", pg)))


# One per row, on the 108 nm row pitch. XA and XB are predecoded row address lines, active high.
WL_DRIVER = Circuit("wl_driver", ("XA", "XB", "WL", "VDD", "VSS"), (
    _p("WLB", "XA", "VDD", 3), _p("WLB", "XB", "VDD", 3),
    _n("WLB", "XA", "MID", 3), _n("MID", "XB", "VSS", 3),
    _p("WL", "WLB", "VDD", 12), _n("WL", "WLB", "VSS", 12)))

# One per column, on the 216 nm column pitch. PCHB is active low.
PRECHARGE = Circuit("precharge", ("BL", "BLB", "PCHB", "VDD", "VSS"), (
    _p("BL", "PCHB", "VDD", 3), _p("BLB", "PCHB", "VDD", 3), _p("BL", "PCHB", "BLB", 3)))

# One per column. YB selects the column for reading, active low.
READ_MUX = Circuit("read_mux", ("BL", "BLB", "YB", "RDL", "RDLB", "VDD", "VSS"), (
    _p("RDL", "YB", "BL", 3), _p("RDLB", "YB", "BLB", 3)))

# One per column. WY selects the column for writing, active high.
WRITE_MUX = Circuit("write_mux", ("BL", "BLB", "WY", "WDL", "WDLB", "VDD", "VSS"), (
    _n("WDL", "WY", "BL", 6), _n("WDLB", "WY", "BLB", 6)))

# One per bit, on the pitch of MUX columns. SPCB precharges the sense lines, active low. The read mux
# must be off while SAE is high, so that the amplifier does not have to discharge the bitlines.
SENSE_AMP = Circuit("sense_amp", ("RDL", "RDLB", "SAE", "SPCB", "VDD", "VSS"), (
    _p("RDL", "RDLB", "VDD", 3), _p("RDLB", "RDL", "VDD", 3),
    _n("RDL", "RDLB", "TAIL", 6), _n("RDLB", "RDL", "TAIL", 6),
    _n("TAIL", "SAE", "VSS", 12),
    _p("RDL", "SPCB", "VDD", 3), _p("RDLB", "SPCB", "VDD", 3), _p("RDL", "SPCB", "RDLB", 3)))

# One per bit. Drives WDL = D and WDLB = not D all the time; the write mux decides when it matters.
WRITE_DRIVER = Circuit("write_driver", ("D", "WDL", "WDLB", "VDD", "VSS"), (
    _p("DN", "D", "VDD", 6), _n("DN", "D", "VSS", 6),
    _p("WDL", "DN", "VDD", 12), _n("WDL", "DN", "VSS", 12),
    _p("WDLB", "D", "VDD", 12), _n("WDLB", "D", "VSS", 12)))

# The same with NAND gates instead of the last two inverters. With WM low both lines are high, like bitlines during a
# read, so the cell keeps its data. The series transistors are drawn as two stacks per gate.
MASKED_WRITE_DRIVER = Circuit("masked_write_driver", ("D", "WM", "WDL", "WDLB", "VDD", "VSS"), (
    _p("DN", "D", "VDD", 6), _n("DN", "D", "VSS", 6),
    _p("WDL", "DN", "VDD", 12), _p("WDL", "WM", "VDD", 12),
    _n("WDL", "DN", "M0", 6), _n("M0", "WM", "VSS", 6), _n("WDL", "DN", "M1", 6), _n("M1", "WM", "VSS", 6),
    _p("WDLB", "D", "VDD", 12), _p("WDLB", "WM", "VDD", 12),
    _n("WDLB", "D", "M2", 6), _n("M2", "WM", "VSS", 6), _n("WDLB", "D", "M3", 6), _n("M3", "WM", "VSS", 6)))

PERIPHERY = (WL_DRIVER, PRECHARGE, READ_MUX, WRITE_MUX, SENSE_AMP, WRITE_DRIVER, MASKED_WRITE_DRIVER)
