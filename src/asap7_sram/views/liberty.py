"""Liberty timing and power model, with the groups, units and arcs of the FakeRAM libraries in ORFS.

Additions to those: clk has an internal_power for each kind of cycle if their energies are known, and limits for
the time it is high and low."""
import re

from . import CYCLES, Macro, Table, check


def text(macro: Macro) -> str:
    check(macro)
    m, t, p = macro, macro.timing, macro.power
    corner = f"{m.process.lower()}_{m.voltage:g}_{m.temperature:g}"
    slews, loads, late = _list(t.slews), _list(t.loads), _list(t.constraint_index)

    def template(kind, name, *axes):
        body = [f"variable_{i} : {var};" for i, (var, _) in enumerate(axes, 1)]
        body += [f'index_{i} ("{index}");' for i, (_, index) in enumerate(axes, 1)]
        return _group(f"{kind}({m.name}_{name})", *body)

    def bus_type(name, bits):
        return _group(f"type({m.name}_{name})", "base_type : array;", "data_type : bit;",
                      f"bit_width : {bits};", f"bit_from : {bits - 1};", "bit_to : 0;", "downto : true;")

    def table(group, name, rows: Table, *indices):
        return _group(f"{group}({m.name}_{name})", *(f'index_{i} ("{x}");' for i, x in enumerate(indices, 1)),
                      "values (" + ", ".join(f'"{_list(r)}"' for r in rows) + ");")

    def energy(name, rise, fall, *when):
        n = len(t.slews)
        return _group("internal_power()", *when, *table("rise_power", name, ((rise,) * n,), slews),
                      *table("fall_power", name, ((fall,) * n,), slews))

    def constraints(pin):
        out = []
        for kind in ("setup", "hold"):
            rows = t.constraint(kind, pin)
            out += _group("timing()", "related_pin : clk;", f"timing_type : {kind}_rising;",
                          *(line for edge in ("rise", "fall")
                            for line in table(f"{edge}_constraint", "constraint_template", rows, late, late)))
        return out

    def data_input(name):
        bits, _ = m.signals[name]
        group = f"pin({name})" if bits is None else f"bus({name})"
        extra, conditions, own = [], ((),), m.own_bits(name)
        if name == "addr_in":
            extra = [f"bus_type : {m.name}_ADDRESS;"]
        elif name == "wd_in":
            extra = [f"bus_type : {m.name}_DATA;",
                     *_group("memory_write()", "address : addr_in;", 'clocked_on : "clk";')]
            conditions = (('when : "(! (we_in) )";',), ('when : "(we_in)";',))
        elif name == "w_mask_in":
            extra = [f"bus_type : {m.name}_MASK;"]
        both = "direction : input;", f"capacitance : {_num(p.of('input_cap', name))};"

        def values(key):
            return [*constraints(key),
                    *(line for when in conditions
                      for line in energy("energy_template_sigslew", *(p.of("input_energy", key),) * 2, *when))]

        if not own:
            return _group(group, *extra, *both, *values(name))
        return _group(group, *extra, *both, *(
            line for low, high, key in ((0, own - 1, f"{name}[{own - 1}:0]"), (own, bits - 1, name))
            for line in _group(f"pin({name}[{high}:{low}])" if high > low else f"pin({name}[{low}])", *both,
                               *values(key))))

    kinds = CYCLES.items() if isinstance(p.cycle_energy, dict) else (("", ""),)
    pulses = [f"min_pulse_width_{level} : {_num(v)};" for level, v in (("high", t.min_high), ("low", t.min_low)) if v]
    clk = _group("pin(clk)", "direction : input;", f"capacitance : {_num(p.clk_cap)};", "clock : true;",
                 f"min_period : {_num(t.min_period)};", *pulses,
                 *(line for kind, when in kinds
                   for line in energy("energy_template_clkslew", p.of("cycle_energy", kind), 0,
                                      *([f'when : "{when}";'] if when else []))))
    out = _group("bus(rd_out)", f"bus_type : {m.name}_DATA;", "direction : output;",
                 f"max_capacitance : {_num(t.loads[-1])};", *_group("memory_read()", "address : addr_in;"),
                 *_group("timing()", 'related_pin : "clk";', "timing_type : rising_edge;",
                         "timing_sense : non_unate;",
                         *(line for edge in ("rise", "fall")
                           for line in table(f"cell_{edge}", "mem_out_delay_template", t.clk_to_out, slews, loads)),
                         *(line for edge in ("rise", "fall")
                           for line in table(f"{edge}_transition", "mem_out_slew_template", (t.out_slew,), loads))))
    cell = _group(f"cell({m.name})", f"area : {m.width * m.height / 1e6:.3f};", "interface_timing : true;",
                  *_group("memory()", "type : ram;", f"address_width : {m.address_bits};",
                          f"word_width : {m.bits};"),
                  *_copies(m, [*clk, *out, *(line for name in m.data_inputs for line in data_input(name))]),
                  f"cell_leakage_power : {_num(p.leakage * m.copies)};")

    comment = "NOT A REAL MACRO, made up: " + m.made_up if m.made_up else m.note or "SRAM"
    library = _group(
        f"library({m.name if m.made_up else f'{m.name}_{m.corner}'})", "technology (cmos);",
        "delay_model : table_lookup;", "revision : 1.0;",
        f'comment : "{comment}";', 'time_unit : "1ns";', 'voltage_unit : "1V";', 'current_unit : "1uA";',
        'leakage_power_unit : "1uW";', "nom_process : 1;", f"nom_temperature : {m.temperature:.3f};",
        f"nom_voltage : {_num(m.voltage)};", "capacitive_load_unit (1,pf);", 'pulling_resistance_unit : "1kohm";',
        *_group(f"operating_conditions({corner})", "process : 1;", f"temperature : {m.temperature:.3f};",
                f"voltage : {_num(m.voltage)};", "tree_type : balanced_tree;"),
        "default_cell_leakage_power : 0;", "default_fanout_load : 1;", "default_inout_pin_cap : 0.0;",
        "default_input_pin_cap : 0.0;", "default_output_pin_cap : 0.0;",
        f"default_max_transition : {_num(t.slews[-1])};", f"default_operating_conditions : {corner};",
        "default_leakage_power_density : 0.0;", "slew_derate_from_library : 1.000;",
        *(f"slew_{end}_threshold_pct_{edge} : {pct};" for edge in ("fall", "rise")
          for end, pct in (("lower", "10.000"), ("upper", "90.000"))),
        *(f"{end}_threshold_pct_{edge} : 50.000;" for end in ("input", "output") for edge in ("fall", "rise")),
        *template("lu_table_template", "mem_out_delay_template",
                  ("input_net_transition", slews), ("total_output_net_capacitance", loads)),
        *template("lu_table_template", "mem_out_slew_template", ("total_output_net_capacitance", loads)),
        *template("lu_table_template", "constraint_template",
                  ("related_pin_transition", late), ("constrained_pin_transition", late)),
        *template("power_lut_template", "energy_template_clkslew", ("input_transition_time", slews)),
        *template("power_lut_template", "energy_template_sigslew", ("input_transition_time", slews)),
        "library_features(report_delay_calculation);",
        *bus_type("DATA", m.bits), *bus_type("ADDRESS", m.address_bits),
        *(bus_type("MASK", m.signals["w_mask_in"][0]) if m.mask else ()), *cell)
    return "\n".join(["/*", *(f" * {line}" for line in m.header()), " */", *library, ""])


def _copies(m: Macro, lines: list[str]) -> list[str]:
    """The pins of every copy. Each has the same arcs, from its own clk."""
    signal = re.compile(rf"\b({'|'.join(m.signals)})\b")
    return [signal.sub(rf"{prefix}\1", line) if prefix else line for prefix in m.prefixes for line in lines]


def _group(head: str, *body: str) -> list[str]:
    return [f"{head} {{", *(f"    {line}" for line in body), "}"]


def _num(v: float) -> str:
    return f"{v:.6g}"


def _list(values) -> str:
    return ", ".join(map(_num, values))
