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
    "D": 1.2, "PCHB": 0.5, "RDL": 0.9, "RDLB": 0.9, "SAE": 0.5, "SPCB": 1.0, "WY0": 2.5, "WY1": 1.8, "WY2": 3.1,
    "WY3": 2.0, "XA0": 3.2, "XA1": 4.7, "XA2": 4.6, "XA3": 3.8, "XB0": 3.3, "XB1": 3.6, "XB2": 2.4, "XB3": 3.6,
    "YB0": 0.6, "YB1": 1.2, "YB2": 1.3, "YB3": 1.8, "a0": 2.5, "a1": 1.5, "a2": 1.2, "a3": 1.4, "a4": 1.9, "a5": 2.1,
    "act": 4.9, "actn": 0.5, "addr0": 3.4, "addr1": 3.7, "addr2": 2.1, "addr3": 2.1, "addr4": 5.2, "addr5": 6.8,
    "again": 0.6, "an0": 1.4, "an1": 1.9, "an2": 0.6, "an3": 0.4, "an4": 0.4, "an5": 0.8, "busy": 1.8, "ce": 0.7,
    "clk": 16.3, "closed": 4.7, "col0": 1.9, "col1": 2.0, "col2": 2.4, "col3": 0.4, "d0": 0.2, "d1": 0.3, "d2": 0.7,
    "dec0": 0.5, "dec1": 1.2, "dec2": 0.3, "dec3": 0.3, "dn": 0.5, "donen": 1.7, "e0": 0.3, "e1": 0.2, "en": 0.4,
    "ended": 0.1, "h0": 1.1, "idle": 0.7, "q": 0.8, "qn": 0.3, "rd": 0.3, "s0": 1.2, "saen": 0.6, "sensen": 3.2,
    "set": 1.6, "set_n": 2.3, "wd": 1.0, "we": 2.9, "wen": 0.4, "wgate": 3.8, "wlen": 4.3, "wp0": 0.5, "wp1": 0.4,
    "wp2": 0.1, "wp3": 0.4, "wq": 1.9, "yp0": 0.6, "yp1": 0.8, "yp2": 0.9, "yp3": 1.3,
}

# The largest arrays of a macro of several, 64 and 128 rows x 72 columns, without the wires between the arrays
LENGTHS_64 = {
    "D": 1.2, "PCHB": 0.5, "RDL": 0.6, "RDLB": 0.9, "SAE": 0.5, "SPCB": 1.0, "WY0": 3.2, "WY1": 4.1, "WY2": 2.7,
    "WY3": 2.5, "XA0": 2.9, "XA1": 4.9, "XA2": 2.2, "XA3": 1.9, "XA4": 1.1, "XA5": 1.7, "XA6": 1.8, "XA7": 1.2,
    "XB0": 4.7, "XB1": 4.0, "XB2": 4.2, "XB3": 5.0, "XB4": 4.4, "XB5": 5.2, "XB6": 4.9, "XB7": 4.5, "YB0": 1.0,
    "YB1": 2.0, "YB2": 3.0, "YB3": 2.4, "a0": 1.6, "a1": 1.1, "a2": 4.0, "a3": 3.3, "a4": 2.3, "a5": 4.2, "a6": 2.8,
    "a7": 3.0, "act": 8.3, "actn": 0.3, "addr0": 1.2, "addr1": 2.6, "addr2": 1.2, "addr3": 0.6, "addr4": 0.1,
    "addr5": 0.1, "addr6": 0.6, "addr7": 0.1, "again": 0.6, "an0": 0.6, "an1": 0.5, "an2": 2.1, "an3": 3.7,
    "an4": 2.4, "an5": 1.5, "an6": 1.9, "an7": 1.4, "busy": 1.7, "ce": 0.5, "clk": 30.9, "closed0": 2.9,
    "closed1": 4.9, "col0": 1.6, "col1": 1.0, "col2": 1.0, "col3": 0.8, "d0": 0.5, "d1": 0.2, "d2": 0.5, "dec0": 1.4,
    "dec1": 0.2, "dec2": 0.9, "dec3": 0.7, "dec4": 1.0, "dec5": 0.4, "dec6": 0.2, "dec7": 0.5, "dn": 0.8,
    "donen": 0.5, "e0": 0.3, "e1": 0.3, "en": 0.3, "ended": 0.1, "h0": 0.5, "idle": 0.3, "q": 0.8, "qn": 0.3,
    "rd": 0.3, "s0": 0.1, "s1": 0.2, "s2": 4.1, "saen": 0.8, "sensen": 2.6, "set": 4.5, "set_n": 5.9, "wd": 1.0,
    "we": 1.2, "wen": 0.1, "wgate": 4.6, "wlen": 5.2, "wp0": 0.4, "wp1": 0.4, "wp2": 0.1, "wp3": 0.1, "wq": 0.9,
    "yp0": 2.1, "yp1": 1.5, "yp2": 1.5, "yp3": 0.2,
}

LENGTHS_128 = {
    "D": 1.1, "PCHB": 0.6, "RDL": 0.7, "RDLB": 1.1, "SAE": 0.5, "SPCB": 1.1, "WY0": 3.1, "WY1": 3.3, "WY2": 3.3,
    "WY3": 3.6, "XA0": 5.4, "XA1": 5.7, "XA2": 4.5, "XA3": 5.7, "XA4": 6.1, "XA5": 4.6, "XA6": 7.2, "XA7": 7.1,
    "XB0": 2.3, "XB1": 3.4, "XB10": 3.2, "XB11": 3.0, "XB12": 2.8, "XB13": 3.1, "XB14": 4.7, "XB15": 2.3, "XB2": 3.1,
    "XB3": 2.3, "XB4": 2.9, "XB5": 2.5, "XB6": 3.8, "XB7": 2.5, "XB8": 4.3, "XB9": 4.0, "YB0": 1.0, "YB1": 1.5,
    "YB2": 2.1, "YB3": 2.5, "a0": 3.1, "a1": 1.3, "a2": 2.7, "a3": 3.1, "a4": 2.2, "a5": 2.0, "a6": 1.6, "a7": 1.5,
    "a8": 0.9, "act": 9.3, "actn": 0.3, "addr0": 2.5, "addr1": 1.3, "addr2": 0.6, "addr3": 0.5, "addr4": 0.6,
    "addr5": 0.1, "addr6": 0.5, "addr7": 1.1, "addr8": 0.7, "again": 1.0, "an0": 1.7, "an1": 0.8, "an2": 2.2,
    "an3": 2.3, "an4": 1.9, "an5": 0.6, "an6": 0.5, "an7": 0.6, "an8": 1.8, "busy": 6.0, "ce": 0.1, "clk": 30.2,
    "closed0": 1.1, "closed1": 3.0, "closed2": 1.4, "col0": 3.5, "col1": 3.2, "col2": 2.1, "col3": 1.5, "d0": 0.4,
    "d1": 0.2, "d2": 0.3, "d3": 0.1, "dec0": 1.2, "dec1": 1.7, "dec2": 1.7, "dec3": 0.4, "dec4": 1.0, "dec5": 2.5,
    "dec6": 1.3, "dec7": 0.7, "dn": 0.4, "donen": 0.9, "e0": 0.2, "e1": 0.3, "en": 0.4, "ended": 0.1, "h0": 0.3,
    "hi0": 2.1, "hi1": 2.0, "hi2": 1.6, "hi3": 2.8, "idle": 0.1, "lo0": 3.0, "lo1": 2.7, "lo2": 1.1, "lo3": 2.8,
    "q": 0.5, "qn": 0.5, "rd": 0.8, "s0": 0.1, "s1": 0.6, "s2": 0.1, "s3": 0.1, "s4": 3.3, "saen": 3.3,
    "sensen": 2.7, "set": 2.6, "set_n": 2.1, "wd": 0.8, "we": 0.5, "wen": 0.7, "wgate": 5.5, "wlen": 3.2, "wp0": 0.1,
    "wp1": 0.2, "wp2": 0.1, "wp3": 0.1, "wq": 0.5, "yp0": 0.5, "yp1": 0.3, "yp2": 0.2, "yp3": 0.3,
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
