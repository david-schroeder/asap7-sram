"""How long the wires between the standard cells are, as macro_layout routes them. The simulation of the control
logic uses these lengths.

`python -m asap7_sram.pex.wires` builds the arrays and prints new tables. That is needed whenever control.py
changes, and takes OpenROAD.
"""
from ..control import timing
from ..geom import new_layout

# um of M2, M3 and M4 together, from the end of the data path's lines on. Of nets that every bit has, the longest.
# This is the first macro, 64 words x 8 bits
LENGTHS = {
    "D": 1.0, "PCHB": 2.5, "RDL": 0.8, "RDLB": 0.6, "SAE": 0.9, "SPCB": 2.0, "WY0": 4.6, "WY1": 1.4, "WY2": 1.4,
    "WY3": 2.4, "XA0": 1.3, "XA1": 1.8, "XA2": 0.6, "XA3": 1.1, "XB0": 2.0, "XB1": 1.8, "XB2": 2.5, "XB3": 4.2,
    "YB0": 0.9, "YB1": 3.5, "YB2": 2.1, "YB3": 2.2, "a0": 1.7, "a1": 1.1, "a2": 1.7, "a3": 2.5, "a4": 2.0, "a5": 1.8,
    "act": 1.4, "actn": 1.1, "addr0": 1.2, "addr1": 2.4, "addr2": 4.3, "addr3": 5.4, "addr4": 5.8, "addr5": 6.0,
    "again": 2.1, "an0": 0.5, "an1": 0.5, "an2": 0.5, "an3": 1.2, "an4": 0.8, "an5": 0.4, "busy": 1.4, "ce": 1.0,
    "clk": 14.4, "closed": 5.6, "col0": 0.9, "col1": 0.9, "col2": 0.5, "col3": 1.2, "d0": 0.2, "d1": 1.0,
    "dec0": 0.3, "dec1": 0.1, "dec2": 1.1, "dec3": 0.3, "dn": 0.6, "donen": 1.1, "e0": 0.3, "e1": 1.0, "en": 0.3,
    "ended": 0.3, "h0": 0.1, "holdn": 0.2, "q": 0.2, "qn": 1.0, "rd": 0.4, "s0": 0.3, "s1": 0.1, "s2": 2.9,
    "saen": 0.1, "sensen": 2.5, "set_n": 1.5, "wd": 1.0, "we": 1.4, "wen": 1.1, "wgate": 2.4, "wlen": 11.2,
    "wp0": 0.1, "wp1": 0.5, "wp2": 0.8, "wp3": 0.7, "wq": 1.1, "yp0": 0.8, "yp1": 0.1, "yp2": 1.2, "yp3": 0.7,
}

# The largest array of a macro of several, 64 rows x 72 columns, without the wires between the arrays
LENGTHS_64 = {
    "D": 1.0, "PCHB": 1.3, "RDL": 0.8, "RDLB": 0.7, "SAE": 0.8, "SPCB": 1.0, "WY0": 3.0, "WY1": 2.9, "WY2": 2.9,
    "WY3": 3.5, "XA0": 2.5, "XA1": 3.8, "XA2": 1.6, "XA3": 2.7, "XA4": 4.1, "XA5": 2.0, "XA6": 1.9, "XA7": 1.5,
    "XB0": 3.7, "XB1": 6.1, "XB2": 5.5, "XB3": 6.2, "XB4": 5.3, "XB5": 6.5, "XB6": 5.7, "XB7": 6.2, "YB0": 0.7,
    "YB1": 1.1, "YB2": 1.4, "YB3": 1.8, "a0": 1.4, "a1": 0.7, "a2": 2.5, "a3": 4.0, "a4": 5.2, "a5": 1.8, "a6": 1.9,
    "a7": 3.4, "act": 2.0, "actn": 0.8, "addr0": 1.2, "addr1": 1.1, "addr2": 0.7, "addr3": 0.5, "addr4": 0.6,
    "addr5": 0.1, "addr6": 0.7, "addr7": 1.0, "again": 1.0, "an0": 0.7, "an1": 0.8, "an2": 2.8, "an3": 1.7,
    "an4": 1.6, "an5": 2.1, "an6": 1.5, "an7": 1.5, "busy": 4.5, "ce": 1.2, "clk": 31.0, "closed0": 2.8,
    "closed1": 5.0, "col0": 2.7, "col1": 1.0, "col2": 1.7, "col3": 0.6, "d0": 0.4, "d1": 0.7, "d2": 0.1, "dec0": 0.7,
    "dec1": 0.1, "dec2": 0.1, "dec3": 0.2, "dec4": 0.2, "dec5": 0.3, "dec6": 0.7, "dec7": 0.4, "dn": 0.6,
    "donen": 2.5, "e0": 0.3, "e1": 0.2, "en": 0.3, "ended": 0.1, "h0": 0.1, "holdn": 0.2, "q": 0.2, "qn": 0.3,
    "rd": 0.4, "s0": 0.3, "s1": 0.3, "s2": 0.4, "s3": 6.6, "saen": 0.6, "sensen": 2.4, "set_n": 0.5, "wd": 1.0,
    "we": 1.1, "wen": 0.2, "wgate": 3.7, "wlen": 16.8, "wp0": 0.1, "wp1": 0.1, "wp2": 0.1, "wp3": 1.0, "wq": 0.3,
    "yp0": 2.2, "yp1": 1.2, "yp2": 1.2, "yp3": 0.7,
}


def measure(rows: int = 16, cols: int = 32, seated: bool = False) -> dict[str, float]:
    """LENGTHS of a macro built now, by the names in the netlists of control.py, or with `seated` of an array at the
    edge of a macro of several."""
    from .. import macro_layout  # it needs the simulation's packages only through this function
    from ..cells import BITCELLS
    from ..macro_layout.floorplan import Seat
    return lengths(macro_layout.build(new_layout(), BITCELLS["111"], rows, cols, timing(rows),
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
    print(table(measure()), table(measure(64, 72, seated=True), "LENGTHS_64"), sep="\n\n")
