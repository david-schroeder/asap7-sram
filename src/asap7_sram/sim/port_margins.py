"""Static margins of bitcells with any set of ports. Nominal devices only, no mismatch.

`margins.py` does the same for the 6T cell; for that cell the numbers here are the same.

A write port with its wordline on and its bitlines high pulls on both nodes of the cell like a read of a 6T cell. That
happens in every column of the row that is not written. With two write ports it can happen twice in the same cell, and
one port can hold a cell that the other one writes. A read port only has gates on the cell, so it takes no part here.
"""
from dataclasses import dataclass

from ..ports import CellType
from . import ngspice
from .margins import snm


@dataclass(frozen=True)
class PortMargins:
    hold_snm: float  # mV
    disturbed_snm: tuple[float, ...]  # mV, with 1, 2, ... write wordlines on and all bitlines high
    write_trip: tuple[float | None, ...]  # mV on the falling bitline when the cell flips, with 0, 1, ... other write
    #                                       wordlines on and their bitlines high; None if it never does
    disturbed_bump: tuple[float, ...]  # mV on the stored 0, in the situations of disturbed_snm
    read_current: dict[str, float]  # uA by read port, from a bitline at the supply


def analyse(cell: CellType, corner: str = "TT", vdd: float = 0.7, celsius: float = 27.0) -> PortMargins:
    """Every bistable cell gets a simulation of its own: when one flips in the middle of a DC sweep, the solver can
    carry others in the same circuit along."""
    writers = cell.write_ports
    supply = f".option temp={celsius}\nvdd vdd 0 {vdd}\nvin in 0 0\nvbl bl 0 {vdd}\n"

    def half(name, out, inp, on, bl="vdd"):
        """One inverter with the pass gates of the first `on` write ports; the first one's bitline is `bl`."""
        text = (f"np{name} {out} {inp} vdd vdd 0 pmos_sram l=20n nfin={cell.pu}\n"
                f"nn{name} {out} {inp} 0 0 0 nmos_sram l=20n nfin={cell.pd}\n")
        for i, port in enumerate(writers[:on]):
            text += f"na{name}_{i} {bl if i == 0 else 'vdd'} vdd {out} 0 0 nmos_sram l=20n nfin={port.fins}\n"
        return text

    counts = range(len(writers) + 1)
    loops = supply + "".join(half(f"h{on}", f"h{on}", "in", on) for on in counts)  # half cells with the loop cut
    for p in cell.ports:
        if p.kind == "r":
            loops += (f"vr{p.name}x r{p.name}x 0 {vdd}\n"
                      f"nu{p.name} r{p.name}x vdd m{p.name}x 0 0 nmos_{p.vt} l=20n nfin={p.fins}\n"
                      f"nl{p.name} m{p.name}x vdd 0 0 0 nmos_{p.vt} l=20n nfin={p.fins}\n")
    stacks = [p.name for p in cell.ports if p.kind == "r"]
    vtc = ngspice.run(loops, {"vtc": (f"dc vin 0 {vdd} 0.002", [f"v(h{on})" for on in counts]
                                      + [f"i(vr{n}x)" for n in stacks])}, corner)["vtc"]
    snms = [1000 * snm([(r[0], r[1 + on]) for r in vtc]) for on in counts]
    current = {n: -1e6 * vtc[0][2 + len(writers) + i] for i, n in enumerate(stacks)}

    trips, bumps = [], []
    for on in counts[1:]:  # a cell storing 1; the first port writes 0, the others only have their wordline on
        whole = supply + f"vblb blb 0 {vdd}\n" + half("q", "q", "qb", on, "bl") + half("qb", "qb", "q", on, "blb")
        rows = ngspice.run(f"{whole}.nodeset v(q)={vdd} v(qb)=0", {
            "write": (f"dc vbl {vdd} 0 -0.002", ["v(q)", "v(qb)", "i(vblb)"])}, corner)["write"]
        if rows[0][1] - rows[0][2] < vdd / 3:
            raise RuntimeError(f"{cell.name} does not hold a 1 with {on} write wordlines on ({corner}, {vdd} V)")
        trip = next((r[0] for r in rows if r[1] < r[2]), None)
        trips.append(None if trip is None else 1000 * trip)
        bumps.append(1000 * rows[0][2])
        if on == 1 and writers[0].reads:  # read ports of this kind all carry the same current
            current.update((p.name, -1e6 * rows[0][3]) for p in writers if p.reads)
    return PortMargins(snms[0], tuple(snms[1:]), tuple(trips), tuple(bumps), current)
