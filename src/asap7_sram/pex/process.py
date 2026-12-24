"""Every number the extraction needs that is not in the layout or in the capacitance tables.

Each has a low, a nominal and a high value. Nominal follows the extraction the PDK's authors did themselves:
the standard cells come with netlists from Calibre xACT 3D (asap7sc7p5t_28/CDL/xAct3D_extracted, 2022), in
which every resistor carries its layer, width and length. Capacitances were fitted to ten of those cells; on
fourteen others, nets come out at 0.97 +- 0.07 of xACT. Low is an optimistic, high a pessimistic reading.

Sources
  xACT   those netlists; widths are drawn widths, values are medians over all segments of that width
  T2     Clark et al., Design Flows and Collateral for the ASAP7 PDK, table II: 1.2 ohm per square on M1 to
         M3, 0.77 on M4, 17.2 ohm per via
  VV     Vashishtha, Predictive Process Design Kits for the 7 nm and 5 nm Technology Nodes (ASU 2019),
         table 3.1 for thicknesses, fig. 7.3 for resistivity against width
  MEJ    Clark et al., ASAP7, Microelectronics Journal 53 (2016), text and fig. 2, which is drawn to scale
         (gate width, fin height and spacer all give 5.2 pixels per nm)

The transistor cards have no gate resistance (RGATEMOD 0), no diffusion resistance (RGEOMOD 0, RSHS and
RSHD 0) and no outer fringe capacitance (CFS and CFD 0, CGEOMOD 0). RDSW, 200 ohm um, is the resistance from
channel to contact.
"""
from dataclasses import dataclass, fields

LEVELS = ("low", "nominal", "high")

# Heights in nm above the fins' foot. Gate and contacts are read off MEJ fig. 2; metals and vias are VV
# table 3.1, where the dielectric between two metals is as thick as the lower one. V0 is assumed to be like V1.
Z = {"gate": (0, 56), "sdt": (38, 78), "lig": (56, 106), "lisd": (78, 106), "m1": (142, 178),
     "m2": (214, 250), "m3": (286, 322), "m4": (358, 406)}
EPS0 = 8.854e-3  # fF/um
EPS_METAL = 2.9  # dielectric between wires (T2). Only used for the plate part of wires wider than the tables


@dataclass(frozen=True)
class Process:
    """Resistance per length as (drawn width in nm, ohm/um) pairs; wider shapes keep the last sheet
    resistance. Contacts and vias in ohm um^2, so ohm = value / area."""
    m123: tuple[tuple[float, float], ...]
    m4: tuple[tuple[float, float], ...]
    lig: tuple[tuple[float, float], ...]
    lisd: tuple[tuple[float, float], ...]
    gate: tuple[tuple[float, float], ...]
    via: float
    lig_gate: float
    sdt: float
    metal_cap: float
    gate_sd: float
    gate_sdt: float
    contact_cap: float
    sti: float


SETS = {
    # name: low, nominal, high, unit, where from
    "m123": (((18, 66.7), (36, 33.3)), ((18, 233.0), (36, 35.5)), ((18, 233.0), (36, 35.5)), "ohm/um at width",
             "low T2; nominal and high xACT, 18 and 34 nm wide. M2 has the M1 value there; M3 is assumed to"),
    "m4": (((24, 32.1),), ((24, 60.0),), ((24, 69.0),), "ohm/um at width",
           "low T2; nominal: xACT resistivity of M1 near 24 nm (7 uohm cm) on 24 x 48 nm; high VV, Cu with 2 nm TaN"),
    "lig": (((16, 219.0), (22, 145.0)), ((16, 2331.0), (17.8, 469.0), (22, 261.0)),
            ((16, 3500.0), (17.8, 700.0), (22, 390.0)), "ohm/um at width",
            "low: cobalt fill, VV; nominal xACT; high assumed 1.5 times that"),
    "lisd": (((24, 216.0), (51, 92.0)), ((24, 589.0), (30, 378.0), (51, 264.0), (84, 83.0)),
             ((24, 880.0), (30, 570.0), (51, 400.0), (84, 125.0)), "ohm/um at width",
             "low: cobalt fill, VV; nominal xACT; high assumed 1.5 times that"),
    "gate": (((20, 357.0),), ((20, 357.0),), ((20, 2000.0),), "ohm/um at width",
             "xACT, 7.1 ohm per square; high assumed 40 ohm per square for a thin fill between work function metals"),
    "via": (0.00557, 0.00630, 0.0167, "ohm um^2",
            "low T2 (17.2 ohm); nominal xACT (19.4 ohm for V0 and V1); high: MEJ says up to 3 times without "
            "self-forming barriers"),
    "lig_gate": (0.0013, 0.0027, 0.0054, "ohm um^2", "nominal xACT, about 10 ohm per gate contact; rest assumed"),
    "sdt": (0.0, 0.0116, 0.113, "ohm um^2",
            "low xACT, which has none; nominal: 40 nm of tungsten at 29 uohm cm (VV, MEJ); high adds an assumed "
            "contact resistivity of 1e-9 ohm cm^2, although RDSW in the transistor cards should contain it"),
    "metal_cap": (0.7, 0.8, 1.0, "factor on the tables",
                  "nominal: best fit to xACT, and what a 3D field solution of the 111 bitcell with a permittivity of "
                  "2.9 (T2) gives; high: the tables as they are; low assumed"),
    "gate_sd": (0.0, 0.31, 0.36, "fF/um of gate along source or drain, per side",
                "nominal: fit to xACT, which adds this to the transistor cards; MEJ section 7 says its settings avoid "
                "counting anything twice. High assumed 15 % more. Low: all of it is already in CGSO and CGDO of the "
                "cards (0.38 to 0.42 fF per um of fin pitch); unlikely, but no measurement rules it out"),
    "gate_sdt": (0.0, 0.39, 0.45, "fF/um of gate facing SDT, per side, on top of gate_sd", "as gate_sd"),
    "contact_cap": (0.7, 0.9, 1.3, "factor on the M1 table, by height", "nominal: fit to xACT; rest assumed"),
    "sti": (100.0, 60.0, 32.0, "nm of oxide under gate and contacts", "high MEJ fig. 2; rest assumed"),
}


def process(level: str = "nominal", **change: str) -> Process:
    """The set of values for `level`. Keywords take single values from another level: gate_sdt="low"."""
    def pick(name):
        return SETS[name][LEVELS.index(change.get(name, level))]

    unknown = set(change) - set(SETS)
    if unknown:
        raise ValueError(f"no such value: {', '.join(sorted(unknown))}")
    return Process(**{f.name: pick(f.name) for f in fields(Process)})


def per_um(curve: tuple[tuple[float, float], ...], width: float) -> float:
    """ohm/um for a drawn width in nm."""
    if width <= curve[0][0]:
        return curve[0][1] * curve[0][0] / width
    for (w0, r0), (w1, r1) in zip(curve, curve[1:]):
        if width <= w1:
            return r0 * (r1 / r0) ** ((width - w0) / (w1 - w0))
    return curve[-1][1] * curve[-1][0] / width
