"""What the simulations in `sim` take from extractions, as constants, so that they run without the capacitance
tables of OpenROAD-flow-scripts.

`measure` gets them from extracted data paths of 4 to 16 rows and 4 to 8 columns of the 111 bitcell. After a change
to a cell or to process.py run `python -m asap7_sram.pex.values` and copy its output; tests/test_pex.py compares.

Every capacitance is counted once. What a line has to the inside of a bitcell or of a block is listed there
(q_wl, bl_wl, wlb_wl, tail_rdl and so on). The exceptions are q_wl and bl_wl: `wl` and `bl` contain them for the
places without full cells, so a circuit has to take them off where it puts a full cell. Nothing here contains the
transistors' own capacitance, which is in their models, but the coupling of their gates to contacts and diffusions
is, because the models lack it.
"""
from collections import defaultdict

from .process import LEVELS, process

VALUES = {
    # name: low, nominal, high
    # bitcell: contacts in series with its transistors; q couples to nets that do not switch
    "cell_bl_ohm": (36.41, 68.73, 334.6),
    "cell_wl_ohm": (39.76, 99.87, 220.2),
    "cell_gate_ohm": (48.59, 135.3, 554.6),
    "cell_pu_ohm": (10.64, 74.53, 486.8),
    "cell_vdd_ohm": (62.92, 143.5, 368.9),
    "cell_vss_ohm": (63.87, 149.4, 374.1),
    "q": (0.01476, 0.04654, 0.06033),
    "q_qb": (0.005287, 0.05763, 0.06872),
    "q_wl": (0.009429, 0.02341, 0.02969),
    "bl_wl": (0.003189, 0.01611, 0.019),
    # bitline: per row, then everything after the last row, dummies not included. pre and wmux are the way along the
    # bitline to those blocks, stub is their contact. rmux is the way to the read mux with its contact
    "bl_ohm": (7.204, 25.16, 25.16),
    "bl": (0.01433, 0.02916, 0.03589),
    "bl_end": (0.197, 0.4728, 0.5742),
    "bl_pre_ohm": (34.22, 119.5, 119.5),
    "bl_wmux_ohm": (61.23, 213.9, 213.9),
    "bl_rmux_ohm": (132.3, 380.1, 508.3),
    "bl_stub_ohm": (46.65, 78.76, 210.8),
    # wordline: per column, then from the driver to the first column. wlb is the net between the driver's two stages
    "wl_ohm": (14.41, 50.33, 50.33),
    "wl": (0.03721, 0.0934, 0.1167),
    "wl_end": (0.06675, 0.08179, 0.1123),
    "wl_lead_ohm": (46.23, 147.7, 188.3),
    "wlb": (0.05675, 0.4291, 0.5141),
    "wlb_wl": (0.00558, 0.3343, 0.3891),
    "wlb_in": (0.006306, 0.06888, 0.08102),
    # sense lines, from the farthest of the 4 columns to the amplifier. tail is the net above its foot
    "rdl_ohm": (260, 505.2, 1053),
    "rdl": (0.375, 0.9434, 1.145),
    "rdl_rdlb": (0.0668, 0.3225, 0.3821),
    "tail": (0.06025, 0.0708, 0.09189),
    "tail_sae": (0, 0.1636, 0.1895),
    "tail_rdl": (0.0387, 0.127, 0.1529),
    # write lines, from the farthest column to the driver, and its input. dn is the net between its two stages
    "wdl_ohm": (139.6, 250.1, 488.3),
    "wdl": (0.4359, 1.251, 1.511),
    "d_ohm": (178.8, 355.8, 746.1),
    "d": (0.1519, 0.9976, 1.184),
    "dn": (0.07441, 0.5429, 0.645),
    "dn_d": (0.01699, 0.1845, 0.2182),
    "dn_wdl": (0.01098, 0.3403, 0.3963),
    # control lines over the column blocks: per bit of 4 columns. The wire has wl_ohm per column
    "pchb": (0.2403, 1.408, 1.714),
    "pchb_end": (0.0561, 0.1981, 0.2538),
    "spcb": (0.1902, 0.5998, 0.7368),
    "spcb_end": (0.06669, 0.08067, 0.1096),
    "sae": (0.1783, 0.4411, 0.5513),
    "sae_end": (0.06338, 0.07685, 0.1048),
    "yb": (0.1884, 0.4688, 0.5865),
    "yb_end": (0.02568, 0.02839, 0.03381),
    "wy": (0.2204, 0.6727, 0.834),
    "wy_end": (0.03033, 0.03332, 0.03931),
    # predecoded address lines: per row they pass (with bl_ohm), and per wordline driver they feed
    "xa": (0.01884, 0.02541, 0.03126),
    "xa_load": (0.07004, 0.1873, 0.2345),
    "xa_end": (0.07755, 0.07311, 0.0934),
    "xb": (0.01719, 0.01964, 0.02455),
    "xb_load": (0.04843, 0.1451, 0.1803),
    "xb_end": (0.07379, 0.08433, 0.1054),
}


def values(level: str = "nominal") -> dict[str, float]:
    """ohm and fF by name, for one of LEVELS."""
    return {name: v[LEVELS.index(level)] for name, v in VALUES.items()}


def measure(level: str = "nominal") -> dict[str, float]:
    """The same from new extractions."""
    from .. import geom, macro  # these need the PDK's Python package only when something is measured
    from ..cells import BITCELLS
    from .extract import extract

    proc = process(level)

    def datapath(rows, cols):
        layout = geom.new_layout()
        return extract(layout, macro.datapath(layout, BITCELLS["111"], rows, cols), proc)

    e, tall, taller, wide = datapath(4, 4), datapath(8, 4), datapath(16, 4), datapath(4, 8)
    out: dict[str, float] = {}

    def on(x, net, gate, model=""):
        """Nodes on `net` of the transistors with this gate net, at their source or drain."""
        return [m.d if x.net[m.d] == net else m.s for m in x.devices
                if x.net[m.g] == gate and net in (x.net[m.d], x.net[m.s]) and m.model.startswith(model)]

    def gates(x, net):
        return list(dict.fromkeys(m.g for m in sorted(x.devices, key=lambda m: (m.y, m.x)) if x.net[m.g] == net))

    def stub(x, a, b, c):
        """ohm from the line between a and c to b, which branches off between them."""
        return (x.resistance(a, b) + x.resistance(b, c) - x.resistance(a, c)) / 2

    # --- bitcell in row 3, column 2, and the lines through it
    bl, wl = "BL2", "WL3"
    pg, pgb = (next(m for m in tall.devices if tall.net[m.g] == wl and n in (tall.net[m.d], tall.net[m.s]))
               for n in (bl, "BLB2"))
    q_node, qb_node = (m.s if tall.net[m.d] == n else m.d for m, n in ((pg, bl), (pgb, "BLB2")))
    q, qb = tall.net[q_node], tall.net[qb_node]
    to_q, to_bl = tall.couplings(q), tall.couplings(bl)
    out |= {"q_qb": to_q[qb], "q_wl": to_q[wl], "bl_wl": to_bl[wl]}
    out["q"] = tall.total(q) - to_q[qb] - to_q[wl]
    n = [on(tall, bl, f"WL{r}")[0] for r in range(8)]
    out["cell_bl_ohm"] = stub(tall, n[1], n[3], n[5])
    out["bl_ohm"] = (tall.resistance(n[1], n[5]) - 2 * out["cell_bl_ohm"]) / 4
    g = [next(m.g for m in wide.devices if wide.net[m.g] == wl and f"BL{c}" in (wide.net[m.d], wide.net[m.s]))
         for c in range(8)]
    out["cell_wl_ohm"] = stub(wide, g[1], g[3], g[5])
    out["wl_ohm"] = (wide.resistance(g[1], g[5]) - 2 * out["cell_wl_ohm"]) / 4
    out["cell_gate_ohm"] = sum(tall.resistance(q_node, m.g) for m in tall.devices if tall.net[m.g] == q) / 2
    pull = {m.model[0]: m for m in tall.devices if tall.net[m.g] == qb and q in (tall.net[m.d], tall.net[m.s])}
    ends = {k: (m.d, m.s) if tall.net[m.d] == q else (m.s, m.d) for k, m in pull.items()}
    out["cell_pu_ohm"] = tall.resistance(q_node, ends["p"][0])
    out["cell_vdd_ohm"] = tall.resistance(ends["p"][1], "VDD")
    out["cell_vss_ohm"] = tall.resistance(ends["n"][1], "VSS")

    # --- nets inside the blocks, and what couples to them
    def inner(gate, model):
        """The net other than a pin that a transistor with this gate net and polarity drives."""
        return next(n for m in e.devices if e.net[m.g] == gate and m.model[0] == model
                    for n in (e.net[m.d], e.net[m.s]) if n not in e.pins)

    wlb, tail, dn = (e.couplings(n) for n in (inner("XA0", "p"), inner("SAE", "n"), inner("D0", "p")))
    out |= {"wlb_wl": wlb.get("WL0", 0), "wlb_in": (wlb.get("XA0", 0) + wlb.get("XB0", 0)) / 2,
            "tail_sae": tail.get("SAE", 0), "tail_rdl": (tail.get("RDL0", 0) + tail.get("RDLB0", 0)) / 2,
            "dn_d": dn.get("D0", 0), "dn_wdl": dn.get("WDL0", 0)}
    out["wlb"] = sum(wlb.values()) - out["wlb_wl"] - 2 * out["wlb_in"]
    out["tail"] = sum(tail.values()) - out["tail_sae"] - 2 * out["tail_rdl"]
    out["dn"] = sum(dn.values()) - out["dn_d"] - out["dn_wdl"]

    # --- wordline and bitlines
    out["wl"] = (wide.total("WL3") - e.total("WL3")) / 4
    out["wl_end"] = e.total("WL0") - 6 * out["wl"] - out["wlb_wl"]  # the two dummy columns count as cells
    driver = next(m for m in wide.devices if m.model == "pmos_rvt" and wl in (wide.net[m.d], wide.net[m.s]))
    out["wl_lead_ohm"] = (wide.resistance(driver.d if wide.net[driver.d] == wl else driver.s, g[0])
                          - out["cell_wl_ohm"])
    pair = [(x.total("BL2") + x.total("BLB2")) / 2 for x in (e, tall)]
    out["bl"] = (pair[1] - pair[0]) / 4
    out["bl_end"] = pair[0] - 6 * out["bl"]
    ohm: dict[str, float] = defaultdict(float)
    for net in ("BL2", "BLB2"):
        cell = on(tall, net, "WL7")[0]
        pre, wmux, rmux = (on(tall, net, g)[0] for g in ("PCHB", "WY2", "YB2"))
        stubs = [stub(tall, cell, n, rmux) for n in (pre, wmux)]
        ohm["bl_stub_ohm"] += sum(stubs) / 4
        for name, n, s in (("bl_pre_ohm", pre, stubs[0]), ("bl_wmux_ohm", wmux, stubs[1]), ("bl_rmux_ohm", rmux, 0)):
            ohm[name] += (tall.resistance(cell, n) - out["cell_bl_ohm"] - s) / 2
    out |= ohm

    # --- sense and write lines, from the farthest column to the amplifier's gates or the driver's transistors
    def far(net, mux, ends):
        return max(e.resistance(a, ends[0]) for i in range(4) for a in on(e, net, f"{mux}{i}"))

    sense = [e.couplings(n) for n in ("RDL0", "RDLB0")]
    out["rdl_rdlb"] = sense[0]["RDLB0"]
    out["rdl"] = sum(sum(c.values()) for c in sense) / 2 - out["rdl_rdlb"] - out["tail_rdl"]
    out["rdl_ohm"] = sum(far(n, "YB", [m.g for m in e.devices if e.net[m.g] == n and m.model[0] == "n"])
                         for n in ("RDL0", "RDLB0")) / 2
    out["wdl"] = (e.total("WDL0") + e.total("WDLB0") - out["dn_wdl"]) / 2
    out["wdl_ohm"] = (far("WDL0", "WY", on(e, "WDL0", inner("D0", "p"), "p"))
                      + far("WDLB0", "WY", on(e, "WDLB0", "D0", "p"))) / 2
    out["d"] = e.total("D0") - out["dn_d"]
    out["d_ohm"] = max(e.resistance("D0", n) for n in gates(e, "D0"))

    # --- control lines: per bit of 4 columns, and what one bit does not explain
    for name, net in (("pchb", "PCHB"), ("spcb", "SPCB"), ("sae", "SAE"), ("yb", "YB"), ("wy", "WY")):
        nets = [net] if net in e.pins else [f"{net}{i}" for i in range(4)]
        small, large = (sum(x.total(n) for n in nets) / len(nets) for x in (e, wide))
        inside = out["tail_sae"] if net == "SAE" else 0
        out[name] = large - small - inside
        out[f"{name}_end"] = 2 * small - large

    # --- predecoded address lines: end + rows * line + drivers * load. With 4, 8 and 16 rows an XA line feeds 2, 2
    # and 4 drivers, an XB line 2, 4 and 4
    for name in ("xa", "xb"):
        c = []
        for x in (e, tall, taller):
            nets = [p for p in x.pins if p.startswith(name.upper())]
            c.append(sum(x.total(n) for n in nets) / len(nets))
        if name == "xa":
            line = (c[1] - c[0]) / 4
            load = (c[2] - c[1] - 8 * line) / 2
        else:
            line = (c[2] - c[1]) / 8
            load = (c[1] - c[0] - 4 * line) / 2
        out |= {name: line, f"{name}_load": load - out["wlb_in"], f"{name}_end": c[0] - 4 * line - 2 * load}
    return out


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(3) as pool:
        found = list(pool.map(measure, LEVELS))
    for name in found[0]:
        print(f'    "{name}": ({", ".join(f"{f[name]:.4g}" for f in found)}),')
