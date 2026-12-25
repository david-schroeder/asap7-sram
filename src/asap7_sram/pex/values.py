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
    "bl_end": (0.2158, 0.4942, 0.601),
    "bl_pre_ohm": (34.22, 119.5, 119.5),
    "bl_wmux_ohm": (61.23, 213.9, 213.9),
    "bl_rmux_ohm": (133.5, 384.3, 512.5),
    "bl_stub_ohm": (47.25, 80.86, 212.9),
    # wordline: per column, then from the driver to the first column. wlb is the net between the driver's two stages
    "wl_ohm": (14.41, 50.33, 50.33),
    "wl": (0.03721, 0.0934, 0.1167),
    "wl_end": (0.06675, 0.08179, 0.1123),
    "wl_lead_ohm": (46.23, 147.7, 188.3),
    "wlb": (0.05675, 0.4291, 0.5141),
    "wlb_wl": (0.00558, 0.3343, 0.3891),
    "wlb_in": (0.006306, 0.06888, 0.08102),
    # sense lines, from the farthest of the 4 columns to the amplifier. tail is the net above its foot
    "rdl_ohm": (260.6, 507.1, 1055),
    "rdl": (0.3714, 0.9393, 1.14),
    "rdl_rdlb": (0.06542, 0.321, 0.3801),
    "tail": (0.06008, 0.0706, 0.09164),
    "tail_sae": (0, 0.1636, 0.1895),
    "tail_rdl": (0.03864, 0.1269, 0.1528),
    # write lines, from the farthest column to the driver, and its input. dn is the net between its two stages
    "wdl_ohm": (137.9, 246.8, 484.6),
    "wdl": (0.4385, 1.254, 1.515),
    "d_ohm": (178.8, 355.8, 746.1),
    "d": (0.1519, 0.9976, 1.184),
    "dn": (0.07441, 0.5429, 0.645),
    "dn_d": (0.01699, 0.1845, 0.2182),
    "dn_wdl": (0.01098, 0.3403, 0.3963),
    # the same with a write mask, and its input
    "masked_wdl_ohm": (144, 254.3, 503),
    "masked_wdl": (0.46, 1.443, 1.738),
    "masked_d_ohm": (186, 381, 771.2),
    "masked_d": (0.2062, 1.13, 1.358),
    "masked_dn": (0.09543, 0.5047, 0.605),
    "masked_dn_d": (0.01028, 0.176, 0.2061),
    "masked_dn_wdl": (0.006541, 0.335, 0.3894),
    "masked_wm_ohm": (273.4, 383.1, 1419),
    "masked_wm": (0.1146, 1.324, 1.567),
    # control lines over the column blocks: per bit of 4 columns, and what is left at the end where they are driven.
    # lead is the way from the pin to the wide line
    "pchb": (0.3317, 1.512, 1.845),
    "pchb_end": (0.07515, 0.2199, 0.281),
    "pchb_ohm": (10.13, 11.63, 14.68),
    "pchb_lead_ohm": (2.266, 20.07, 34.57),
    "spcb": (0.2162, 0.6295, 0.7739),
    "spcb_end": (0.0833, 0.09965, 0.1333),
    "spcb_ohm": (26.31, 28.14, 30.32),
    "spcb_lead_ohm": (8.806, 35.18, 83.54),
    "sae": (0.1888, 0.4531, 0.5663),
    "sae_end": (0.07029, 0.08474, 0.1146),
    "sae_ohm": (26.31, 28.06, 30.34),
    "sae_lead_ohm": (0, 20.68, 57.38),
    "yb": (0.3039, 0.6009, 0.7516),
    "yb_end": (0.05424, 0.06103, 0.07461),
    "yb_ohm": (19.3, 26.68, 27.25),
    "yb_lead_ohm": (5.206, 17.27, 39.04),
    "wy": (0.3315, 0.7997, 0.9928),
    "wy_end": (0.06088, 0.06824, 0.08296),
    "wy_ohm": (19.3, 26.68, 27.27),
    "wy_lead_ohm": (5.283, 17.83, 39.48),
    # predecoded address lines: per row they pass (with bl_ohm), and per wordline driver they feed
    "xa": (0.01884, 0.02541, 0.03126),
    "xa_load": (0.07004, 0.1873, 0.2345),
    "xa_end": (0.07755, 0.07311, 0.0934),
    "xb": (0.01719, 0.01964, 0.02455),
    "xb_load": (0.04843, 0.1451, 0.1803),
    "xb_end": (0.07379, 0.08433, 0.1054),
    # XA of 128 rows, where it runs on M4: per row, with the drivers it feeds
    "xa_m4_ohm": (3.467, 6.48, 7.452),
    "xa_m4": (0.029, 0.04837, 0.06028),
}


def values(level: str = "nominal") -> dict[str, float]:
    """ohm and fF by name, for one of LEVELS."""
    return {name: v[LEVELS.index(level)] for name, v in VALUES.items()}


def measure(level: str = "nominal") -> dict[str, float]:
    """The same from new extractions."""
    from .. import geom, macro  # these need the PDK's Python package only when something is measured
    from ..cells import BITCELLS, load_block, wl_driver
    from .extract import extract

    proc = process(level)

    def datapath(rows, cols, masked=False):
        layout = geom.new_layout()
        return extract(layout, macro.datapath(layout, BITCELLS["111"], rows, cols, masked), proc)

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
    def inner(x, gate, model):
        """The net other than a pin that a transistor with this gate net and polarity drives."""
        return next(n for m in x.devices if x.net[m.g] == gate and m.model[0] == model
                    for n in (x.net[m.d], x.net[m.s]) if n not in x.pins)

    wlb, tail = (e.couplings(inner(e, *at)) for at in (("XA0", "p"), ("SAE", "n")))
    out |= {"wlb_wl": wlb.get("WL0", 0), "wlb_in": (wlb.get("XA0", 0) + wlb.get("XB0", 0)) / 2,
            "tail_sae": tail.get("SAE", 0), "tail_rdl": (tail.get("RDL0", 0) + tail.get("RDLB0", 0)) / 2}
    out["wlb"] = sum(wlb.values()) - out["wlb_wl"] - 2 * out["wlb_in"]
    out["tail"] = sum(tail.values()) - out["tail_sae"] - 2 * out["tail_rdl"]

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
    def far(x, net, mux, ends):
        return max(x.resistance(a, ends[0]) for i in range(4) for a in on(x, net, f"{mux}{i}"))

    sense = [e.couplings(n) for n in ("RDL0", "RDLB0")]
    out["rdl_rdlb"] = sense[0]["RDLB0"]
    out["rdl"] = sum(sum(c.values()) for c in sense) / 2 - out["rdl_rdlb"] - out["tail_rdl"]
    out["rdl_ohm"] = sum(far(e, n, "YB", [m.g for m in e.devices if e.net[m.g] == n and m.model[0] == "n"])
                         for n in ("RDL0", "RDLB0")) / 2
    for x, kind in ((e, ""), (datapath(4, 4, True), "masked_")):
        inside = inner(x, "D0", "p")
        dn = x.couplings(inside)
        found = {"dn_d": dn.get("D0", 0), "dn_wdl": dn.get("WDL0", 0)}
        found["dn"] = sum(dn.values()) - sum(found.values())
        found["wdl"] = (x.total("WDL0") + x.total("WDLB0") - found["dn_wdl"]) / 2
        found["wdl_ohm"] = (far(x, "WDL0", "WY", on(x, "WDL0", inside, "p"))
                            + far(x, "WDLB0", "WY", on(x, "WDLB0", "D0", "p"))) / 2
        found["d"] = x.total("D0") - found["dn_d"]
        found["d_ohm"] = max(x.resistance("D0", n) for n in gates(x, "D0"))
        if kind:
            found["wm"], found["wm_ohm"] = x.total("WM0"), max(x.resistance("WM0", n) for n in gates(x, "WM0"))
        out |= {kind + name: value for name, value in found.items()}

    # --- control lines: per bit of 4 columns, and what one bit does not explain
    def along(x, net):
        """ohm of a control line per bit, and from its pin to the first bit. Compares the same gate in the bits 2 to 4
        of 0 to 5, where the ends of the line no longer matter."""
        same = defaultdict(list)
        for m in x.devices:
            if x.net[m.g] == net:
                same[round(4000 * m.x), round(4000 * m.y) % 3456].append((m.y, m.g))
        _, _, a, b, c, _ = (g for _, g in sorted(same[min(same)]))
        each = (x.resistance(net, c) - x.resistance(net, a)) / 2
        return each, max(x.resistance(net, a) - stub(x, net, a, b) - 3 * each, 0)

    for name, net, block in (("pchb", "PCHB", "precharge"), ("spcb", "SPCB", "sense_amp"), ("sae", "SAE", "sense_amp"),
                             ("yb", "YB", "read_mux"), ("wy", "WY", "write_mux")):
        nets = [net] if net in e.pins else [f"{net}{i}" for i in range(4)]
        small, large = (sum(x.total(n) for n in nets) / len(nets) for x in (e, wide))
        inside = out["tail_sae"] if net == "SAE" else 0
        out[name] = large - small - inside
        out[f"{name}_end"] = 2 * small - large
        layout = geom.new_layout()
        long = extract(layout, load_block(block).build(layout, 24), proc)
        ohms = [along(long, n) for n in nets]
        out[f"{name}_ohm"], out[f"{name}_lead_ohm"] = (sum(x) / len(nets) for x in zip(*ohms))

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
    # XA on M4, from the drivers for 128 rows, but with 64 of them. Every line feeds one row in 8
    layout, a, b = geom.new_layout(), 8, 8
    x = extract(layout, wl_driver.LongWlDriver.build(layout, a * b, (a, b)), proc)
    lines = [[m.g for m in sorted(x.devices, key=lambda m: m.x) if x.net[m.g] == f"XA{i}" and m.model[0] == "p"]
             for i in range(a)]
    out["xa_m4"] = sum(x.total(f"XA{i}") for i in range(a)) / a / (a * b) - out["wlb_in"] / a
    ohm = [stub(x, g[0], g[3], g[-1]) for g in lines]  # a way up from the gates
    out["xa_m4_ohm"] = sum(x.resistance(g[0], g[-1]) - 2 * s for g, s in zip(lines, ohm)) / a / (a * (b - 1))
    return out


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(3) as pool:
        found = list(pool.map(measure, LEVELS))
    for name in found[0]:
        print(f'    "{name}": ({", ".join(f"{f[name]:.4g}" for f in found)}),')
