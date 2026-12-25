"""How long the wires between the standard cells are, as macro_layout routes them. The simulation of the control
logic uses these lengths.

`python -m asap7_sram.pex.wires` builds the arrays and prints new tables. That is needed whenever control.py
changes, and takes OpenROAD.
"""
from ..geom import new_layout

# Lines that go down to their driver on wide M3 instead of being routed, with the width in nm
HOOKED = {"PCHB": 72, "SAE": 36}

# um of M2, M3 and M4 together, from the end of the data path's lines on. Of nets that every bit has, the longest.
# This is the first macro, 64 words x 8 bits
LENGTHS = {
    "D": 1.1, "PCHB": 0.5, "RDL": 0.8, "RDLB": 0.6, "SAE": 0.5, "SPCB": 1.0, "WY0": 1.5, "WY1": 2.4, "WY2": 1.8,
    "WY3": 3.2, "XA0": 2.8, "XA1": 4.1, "XA2": 2.4, "XA3": 2.3, "XB0": 1.6, "XB1": 2.2, "XB2": 2.2, "XB3": 2.6,
    "YB0": 0.7, "YB1": 1.3, "YB2": 1.3, "YB3": 1.7, "a0": 2.3, "a1": 2.6, "a2": 2.1, "a3": 1.8, "a4": 1.6, "a5": 0.6,
    "act": 4.5, "actn": 0.3, "addr0": 3.1, "addr1": 4.1, "addr2": 1.6, "addr3": 2.1, "addr4": 6.7, "addr5": 6.9,
    "again": 0.8, "an0": 1.2, "an1": 0.9, "an2": 0.5, "an3": 0.8, "an4": 0.8, "an5": 0.5, "busy": 2.4, "ce": 0.6,
    "clk": 14.6, "closed": 4.9, "col0": 3.3, "col1": 0.8, "col2": 2.3, "col3": 0.6, "d0": 0.2, "d1": 0.9, "d2": 0.1,
    "dec0": 0.5, "dec1": 0.6, "dec2": 1.1, "dec3": 0.8, "dn": 0.6, "donen": 1.4, "e0": 0.1, "en": 0.5, "ended": 0.1,
    "h0": 0.4, "idle": 1.6, "q": 0.2, "qn": 1.0, "rd": 0.4, "s0": 1.3, "saen": 0.6, "sensen": 2.5, "set": 1.5,
    "set_n": 2.5, "wd": 1.0, "we": 1.5, "wen": 0.5, "wgate": 3.8, "wlen": 6.0, "wp0": 0.3, "wp1": 0.1, "wp2": 0.2,
    "wp3": 0.5, "wq": 0.4, "yp0": 0.1, "yp1": 1.5, "yp2": 0.6, "yp3": 1.7,
}

# The largest arrays of a macro of several, 64 and 128 rows x 72 columns, without the wires between the arrays
LENGTHS_64 = {
    "D": 1.0, "PCHB": 0.5, "RDL": 0.8, "RDLB": 0.7, "SAE": 0.5, "SPCB": 1.0, "WY0": 3.4, "WY1": 2.6, "WY2": 4.5,
    "WY3": 3.6, "XA0": 2.6, "XA1": 2.3, "XA2": 2.7, "XA3": 4.2, "XA4": 1.3, "XA5": 0.9, "XA6": 1.6, "XA7": 0.9,
    "XB0": 4.4, "XB1": 5.4, "XB2": 5.0, "XB3": 4.3, "XB4": 5.0, "XB5": 5.2, "XB6": 6.4, "XB7": 6.2, "YB0": 0.8,
    "YB1": 1.4, "YB2": 1.7, "YB3": 2.3, "a0": 2.2, "a1": 2.5, "a2": 4.5, "a3": 2.6, "a4": 3.6, "a5": 2.4, "a6": 2.6,
    "a7": 2.8, "act": 8.9, "actn": 0.1, "addr0": 1.0, "addr1": 0.5, "addr2": 0.1, "addr3": 0.2, "addr4": 0.9,
    "addr5": 0.6, "addr6": 0.5, "addr7": 0.2, "again": 0.8, "an0": 0.6, "an1": 0.4, "an2": 3.8, "an3": 2.4,
    "an4": 1.5, "an5": 1.6, "an6": 1.3, "an7": 1.6, "busy": 2.8, "ce": 0.1, "clk": 29.6, "closed0": 2.1,
    "closed1": 4.3, "col0": 2.1, "col1": 0.8, "col2": 1.6, "col3": 2.1, "d0": 0.2, "d1": 0.5, "d2": 1.3, "dec0": 0.2,
    "dec1": 0.2, "dec2": 0.2, "dec3": 0.6, "dec4": 0.3, "dec5": 0.7, "dec6": 0.5, "dec7": 0.3, "dn": 0.6,
    "donen": 1.3, "e0": 0.5, "e1": 0.1, "en": 1.0, "ended": 0.1, "h0": 0.4, "idle": 0.1, "q": 0.2, "qn": 0.3,
    "rd": 0.4, "s0": 0.3, "s1": 0.2, "s2": 4.0, "saen": 1.8, "sensen": 2.8, "set": 3.4, "set_n": 4.0, "wd": 1.0,
    "we": 0.6, "wen": 2.8, "wgate": 1.5, "wlen": 7.1, "wp0": 0.4, "wp1": 0.8, "wp2": 0.3, "wp3": 0.5, "wq": 0.2,
    "yp0": 0.2, "yp1": 0.3, "yp2": 0.3, "yp3": 0.2,
}

LENGTHS_128 = {
    "D": 1.0, "PCHB": 0.6, "RDL": 0.9, "RDLB": 0.8, "SAE": 0.5, "SPCB": 1.0, "WY0": 3.1, "WY1": 3.5, "WY2": 3.1,
    "WY3": 4.3, "XA0": 7.8, "XA1": 9.6, "XA2": 7.8, "XA3": 8.0, "XA4": 9.5, "XA5": 10.2, "XA6": 7.4, "XA7": 8.1,
    "XB0": 3.2, "XB1": 3.4, "XB10": 2.6, "XB11": 2.1, "XB12": 2.6, "XB13": 2.4, "XB14": 2.5, "XB15": 1.7, "XB2": 3.1,
    "XB3": 1.5, "XB4": 1.8, "XB5": 1.5, "XB6": 2.5, "XB7": 1.1, "XB8": 2.7, "XB9": 2.2, "YB0": 1.0, "YB1": 1.5,
    "YB2": 2.2, "YB3": 2.4, "a0": 1.3, "a1": 0.5, "a2": 3.3, "a3": 3.0, "a4": 2.8, "a5": 4.3, "a6": 2.3, "a7": 0.8,
    "a8": 1.2, "act": 11.7, "actn": 0.5, "addr0": 1.5, "addr1": 1.3, "addr2": 0.8, "addr3": 0.2, "addr4": 0.4,
    "addr5": 0.3, "addr6": 0.3, "addr7": 0.9, "addr8": 0.4, "again": 0.7, "an0": 0.7, "an1": 0.6, "an2": 1.7,
    "an3": 2.1, "an4": 1.3, "an5": 0.5, "an6": 1.0, "an7": 0.5, "an8": 0.8, "busy": 7.2, "ce": 0.2, "clk": 32.6,
    "closed0": 5.4, "closed1": 3.7, "closed2": 1.8, "col0": 3.4, "col1": 2.6, "col2": 2.0, "col3": 1.5, "d0": 0.2,
    "d1": 0.2, "d2": 0.5, "d3": 0.7, "dec0": 1.3, "dec1": 0.8, "dec2": 2.2, "dec3": 2.3, "dec4": 1.0, "dec5": 1.6,
    "dec6": 2.8, "dec7": 3.1, "dn": 0.5, "donen": 1.4, "e0": 0.4, "e1": 0.4, "en": 0.4, "ended": 0.1, "h0": 0.2,
    "hi0": 2.0, "hi1": 1.6, "hi2": 2.8, "hi3": 3.0, "idle": 0.3, "lo0": 2.3, "lo1": 1.9, "lo2": 2.7, "lo3": 1.6,
    "q": 0.2, "qn": 0.3, "rd": 0.4, "s0": 0.2, "s1": 0.9, "s2": 0.3, "s3": 0.3, "s4": 4.6, "saen": 1.9,
    "sensen": 2.6, "set": 5.4, "set_n": 2.1, "wd": 0.8, "we": 0.2, "wen": 0.4, "wgate": 6.0, "wlen": 10.9,
    "wp0": 0.1, "wp1": 0.2, "wp2": 0.4, "wp3": 0.1, "wq": 0.4, "yp0": 0.9, "yp1": 0.3, "yp2": 0.2, "yp3": 0.9,
}


def measure(rows: int = 16, cols: int = 32, seated: bool = False) -> dict[str, float]:
    """LENGTHS of a macro built now, by the names in the netlists of control.py, or with `seated` of an array at the
    edge of a macro of several."""
    from .. import macro_layout  # it needs the simulation's packages only through this function
    from ..cells import BITCELLS
    from ..macro_layout.floorplan import Seat
    return lengths(macro_layout.build(new_layout(), BITCELLS["111"], rows, cols,
                                      seat=Seat.EDGE if seated else None))


def lengths(built) -> dict[str, float]:
    """um of every wire of a macro_layout.MacroLayout, by the names in the netlists of control.py."""
    wires, out = built.wires(), {}
    for part in built.parts:
        for net in {n for g in part.netlist.gates for n in g.nets.values()}:
            um = sum(wires[part.net(net)].values())
            if net == "clk":
                um += sum(wires.get("clk_bits", {}).values())
            out[net] = round(max(um, out.get(net, 0)), 1)
    return dict(sorted(out.items()))


def table(lengths: dict[str, float], name: str = "LENGTHS") -> str:
    """LENGTHS as in this file."""
    lines = [""]
    for net, um in lengths.items():
        item = f'"{net}": {um}, '
        if len(lines[-1] + item) > 114:
            lines.append("")
        lines[-1] += item
    return "\n".join([f"{name} = {{", *(f"    {line.rstrip()}" for line in lines), "}"])


if __name__ == "__main__":
    print(table(measure()), *(table(measure(rows, 72, seated=True), f"LENGTHS_{rows}") for rows in (64, 128)),
          sep="\n\n")
