"""How long the wires between the standard cells of the first macro are, 64 words x 8 bits, as macro_layout
routes them. The simulation of the control logic uses these lengths.

`python -m asap7_sram.pex.wires` builds the macro and prints a new table. That is needed whenever control.py
changes, and takes OpenROAD.
"""
from ..geom import new_layout

# um of M2, M3 and M4 together, from the end of the data path's lines on. Of nets that every bit has, the longest.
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


def measure() -> dict[str, float]:
    """LENGTHS of a macro built now, by the names in the netlists of control.py."""
    from .. import macro_layout  # it needs the simulation's packages only through this function
    from ..cells import BITCELLS
    built = macro_layout.build(new_layout(), BITCELLS["111"], 16, 32)
    wires, out = built.wires(), {}
    for part in built.parts:
        for net in {n for g in part.netlist.gates for n in g.nets.values()}:
            um = sum(wires[part.net(net)].values())
            out[net] = round(max(um, out.get(net, 0)), 1)
    return dict(sorted(out.items()))


def table(lengths: dict[str, float]) -> str:
    """LENGTHS as in this file."""
    lines = [""]
    for net, um in lengths.items():
        item = f'"{net}": {um}, '
        if len(lines[-1] + item) > 114:
            lines.append("")
        lines[-1] += item
    return "\n".join(["LENGTHS = {", *(f"    {line.rstrip()}" for line in lines), "}"])


if __name__ == "__main__":
    print(table(measure()))
