"""Static read, hold and write margins of a 6T cell. Nominal devices only, no mismatch."""
from bisect import bisect_left
from dataclasses import dataclass

from . import ngspice


@dataclass(frozen=True)
class Margins:
    hold_snm: float    # mV
    read_snm: float    # mV
    write_trip: float | None  # mV on the bitline when the cell flips; None if it never does
    read_bump: float   # mV on the stored 0 during a read
    read_current: float  # uA


def snm(curve: list[tuple[float, float]]) -> float:
    """Side of the largest square that fits both butterfly lobes, for two equal inverters."""
    a = sorted((x - y, x + y) for x, y in curve)
    b = sorted((y - x, x + y) for x, y in curve)

    def at(points, u):
        i = bisect_left(points, (u,))
        if i == 0 or i == len(points):
            return None
        (u0, v0), (u1, v1) = points[i - 1], points[i]
        return v0 if u1 == u0 else v0 + (v1 - v0) * (u - u0) / (u1 - u0)

    lobes = [0.0, 0.0]
    lo, hi = a[0][0], a[-1][0]
    for n in range(401):
        u = lo + (hi - lo) * n / 400
        va, vb = at(a, u), at(b, u)
        if va is not None and vb is not None:
            lobes[va < vb] = max(lobes[va < vb], abs(va - vb) / 2)
    return min(lobes)


def analyse(fins: tuple[int, int, int], corner: str = "TT", vdd: float = 0.7) -> Margins:
    pu, pg, pd = fins

    def inverter(i, out, inp):
        return (f"np{i} {out} {inp} vdd vdd 0 pmos_sram l=20n nfin={pu}\n"
                f"nn{i} {out} {inp} 0 0 0 nmos_sram l=20n nfin={pd}\n")

    def access(i, bl, node):
        return f"na{i} {bl} wl {node} 0 0 nmos_sram l=20n nfin={pg}\n"

    circuit = (
        f"vdd vdd 0 {vdd}\nvwl wl 0 {vdd}\nvpre pre 0 {vdd}\nvin in 0 0\n"
        f"vbl bl 0 {vdd}\nvblb blb 0 {vdd}\n"
        # half cells with the loop cut: h with the wordline off, r during a read
        + inverter(1, "h", "in") + inverter(2, "r", "in") + access(2, "pre", "r")
        # whole cell storing q=1, written by pulling bl down
        + inverter(3, "q", "qb") + inverter(4, "qb", "q")
        + access(3, "bl", "q") + access(4, "blb", "qb")
        + f".nodeset v(q)={vdd} v(qb)=0")
    res = ngspice.run(circuit, {
        "vtc": (f"dc vin 0 {vdd} 0.002", ["v(h)", "v(r)"]),
        "write": (f"dc vbl {vdd} 0 -0.002", ["v(q)", "v(qb)", "i(vblb)"]),
    }, corner)
    vtc, write = res["vtc"], res["write"]
    if write[0][1] < write[0][2]:
        raise RuntimeError("cell did not start in the q=1 state")
    trip = next((row[0] for row in write if row[1] < row[2]), None)
    return Margins(
        hold_snm=1000 * snm([(r[0], r[1]) for r in vtc]),
        read_snm=1000 * snm([(r[0], r[2]) for r in vtc]),
        write_trip=None if trip is None else 1000 * trip,
        read_bump=1000 * write[0][2],
        read_current=-1e6 * write[0][3])
