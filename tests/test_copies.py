"""Several independent copies of a macro in one. Slow parts are shared: every kind of seam is in one of three blocks."""
import json
import re
from dataclasses import replace

import klayout.db as kdb
import pytest

from conftest import needs_klayout, needs_pdk, without
from test_views import ORFS, needs, needs_orfs, run

from asap7_sram import characterized, cli, geom, macro_layout, tech, views
from asap7_sram.cells import BITCELLS
from asap7_sram.macro_layout import assembly, copies
from asap7_sram.sim import characterize
from asap7_sram.verify import drc, lvs
from asap7_sram.views import SUPPLIES, liberty, verilog

pytestmark = [needs_pdk, needs("openroad")]
CELL = BITCELLS["111"]
# count of copies, arrangement, and the macro
BLOCKS = {
    "line": (4, (4, 1), dict(words=16, bits=2)),  # pins of two copies face each other
    "tall": (6, (2, 3), dict(words=16, bits=2, mask=1)),  # rows meet with their upper and with their lower edges
    "arrays": (4, (2, 2), dict(words=16, bits=4, count=4)),  # an Assembly
}


@pytest.fixture(scope="module")
def blocks():
    built = {}

    def get(name):
        if name not in built:
            count, shape, macro = BLOCKS[name]
            ly = geom.new_layout()
            built[name] = ly, copies.build(ly, assembly.build(ly, CELL, **macro), count, shape)
        return built[name]
    return get


@pytest.fixture(params=list(BLOCKS))
def block(request, blocks):
    return blocks(request.param)


def matches(block, ly=None, cell=None):
    own, b = block
    return lvs.check(ly or own, cell or b.cell, *copies.reference(b, CELL)).match


def markers(ly, cell, path):
    return drc.run(geom.write_gds(ly, cell, path))


@needs_klayout
def test_block_is_drc_clean(block, tmp_path):
    ly, b = block
    found = markers(ly, b.cell, tmp_path / "block.gds")
    assert not found, drc.summary(found)


def test_block_matches(block):
    assert matches(block)


def test_views_accept_the_layout(block, tmp_path):
    ly, b = block
    views.write(copies.describe(b), ly, b.cell, tmp_path)


def test_every_copy_is_the_whole_macro(block):
    _, b = block
    signals = {net: rects for net, rects in b.one.pins.items() if net not in SUPPLIES}
    assert set(b.pins) == {f"c{k}_{net}" for k in range(len(b.copies)) for net in signals} | set(SUPPLIES)
    for k, copy in enumerate(b.copies):
        for net, rects in signals.items():
            for (x0, y0, x1, y1), pin in zip(rects, b.pins[f"c{k}_{net}"], strict=True):
                assert pin[3] - pin[1] == y1 - y0
                assert pin[0] == copy.x0 or pin[2] == copy.x0 + b.one.width
                if pin[0] == 0 or pin[2] == b.width:
                    assert pin[2] - pin[0] == x1 - x0
                else:
                    assert copies.ONE_TRACK <= pin[2] - pin[0] <= copies.INNER_PIN
    assert b.width * b.height < 1.1 * len(b.copies) * b.one.width * b.one.height


def test_pins_face_out_where_they_can(blocks):
    _, line = blocks("line")
    assert [c.left for c in line.copies] == [True, False, True, False]
    _, tall = blocks("tall")
    signals = [r for net, rects in tall.pins.items() if net not in SUPPLIES for r in rects]
    assert all(x0 == 0 or x1 == tall.width for x0, _, x1, _ in signals)


def test_pins_that_stripes_can_hide_give_a_warning(blocks, monkeypatch, recwarn):
    ly, line = blocks("line")
    copies.build(ly, line.one, 4, (4, 1))
    assert not recwarn
    monkeypatch.setattr(copies, "INNER_PIN", 600)  # enough for pins that have no other near them
    with pytest.warns(UserWarning, match="does not reach") as found:
        copies.build(ly, line.one, 4, (4, 1))
    warning, = found
    short = set(str(warning.message).split("does not reach ")[1].split(", "))
    assert {"c1_wd_in[0]", "c2_ce_in"} <= short and not {"c0_ce_in", "c1_addr_in[0]", "c1_clk"} & short


# --- damage --------------------------------------------------------------------------------------------

def test_undamaged_copy_matches(blocks):
    ly, b = blocks("tall")
    assert matches((ly, b), *without(ly, b.cell, "m3"))


def seam(b, row):
    """y0 and y1 of the gap above a row."""
    def edges(row, k):
        return {c.rect((0, 0, 0, b.one.height))[k] for c in b.copies if c.row == row}
    (y0,), (y1,) = edges(row, 3), edges(row + 1, 1)
    return y0, y1


@pytest.mark.parametrize("row", [0, 1])
def test_open_supplies_between_rows_fail_lvs(blocks, row):
    ly, b = blocks("tall")
    y0, y1 = seam(b, row)
    middle = (y0 + y1) / 2
    assert not matches((ly, b), *without(ly, b.cell, "m3", (0, middle - 20, b.width, middle + 20)))


def test_open_clk_of_one_copy_fails_lvs(blocks):
    ly, b = blocks("tall")
    (x0, y0, x1, y1), = b.pins["c3_clk"]
    x = x0 + 150 if x0 == 0 else x1 - 150
    assert not matches((ly, b), *without(ly, b.cell, "m4", (x - 20, y0 - 5, x + 20, y1 + 5)))


def test_swapped_copies_fail_lvs(blocks):
    """The devices are the same, only the names of two pins change places."""
    ly, b = blocks("tall")
    for swap in (False, True):
        copy, cell = without(ly, b.cell, "m3")
        labels = cell.shapes(copy.layer(tech.LAYERS["m4"][0], tech.LABEL_DATATYPE))
        for s in [s for s in labels.each(kdb.Shapes.STexts) if swap and s.text_string in ("c0_clk", "c5_clk")]:
            text = s.text
            text.string = {"c0_clk": "c5_clk", "c5_clk": "c0_clk"}[s.text_string]
            s.text = text
        assert matches((ly, b), copy, cell) is not swap


@needs_klayout
def test_gaps_need_their_fill(blocks, tmp_path):
    ly, b = blocks("tall")
    (y0, y1), x = seam(b, 1), b.copies[0].x0 + b.one.width
    for name, layer, rect in (("row", "fin", (1000, y0 + 20, 2000, y1 - 20)),
                              ("column", "gate", (x, 2000, x + 54, 2500))):
        assert not markers(*without(ly, b.cell, layer), tmp_path / f"{name}_good.gds")
        assert markers(*without(ly, b.cell, layer, rect), tmp_path / f"{name}_bad.gds")


# --- arrangement ---------------------------------------------------------------------------------------

@pytest.mark.parametrize("count,size,shape", [
    (4, (5562, 9726), (2, 2)), (4, (11178, 35358), (4, 1)), (2, (5562, 9726), (2, 1)), (16, (5562, 9726), None),
    (2, (21546, 14766), (1, 2)), (7, (5562, 9726), (7, 1))])
def test_shape_is_close_to_a_square(count, size, shape):
    columns, rows = copies.arrange(count, *size)
    assert columns * rows == count
    assert shape in (None, (columns, rows))
    ratio = columns * size[0] / (rows * size[1])
    others = [c * size[0] / (count // c * size[1]) for c in range(1, count + 1) if count % c == 0]
    assert max(ratio, 1 / ratio) == min(max(r, 1 / r) for r in others)


@pytest.mark.parametrize("count,shape,message", [
    (1, None, "2 to 16 copies"), (17, None, "2 to 16 copies"), (4, (3, 1), "no arrangement"),
    (4, (-2, -2), "no arrangement")])
def test_impossible_blocks_are_rejected(blocks, count, shape, message):
    ly, b = blocks("line")
    with pytest.raises(ValueError, match=message):
        copies.build(ly, b.one, count, shape)


@pytest.mark.parametrize("arguments,message", [
    (["--copies", "17"], "2 to 16 copies"), (["--copies", "0"], "2 to 16 copies"),
    (["--copies", "4", "--arrange", "3x1"], "no arrangement"), (["--arrange", "2"], "like 2x2")])
def test_clear_error_on_the_command_line(arguments, message, capsys):
    with pytest.raises(SystemExit) as error:
        cli.main(["macro", "--words", "16", "--bits", "2", *arguments])
    assert message in f"{error.value} {capsys.readouterr().err}"


# --- views ---------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def files(blocks, tmp_path_factory):
    """Views of a row of four, with the numbers of a macro that nobody has simulated."""
    ly, b = blocks("line")
    m = copies.describe(b)
    out = views.write(m, ly, b.cell, tmp_path_factory.mktemp("views"))
    return m, {p.name.removeprefix(f"MADE_UP_{m.name}"): p for p in out}


def ports(m):
    out = []
    for k in range(m.copies):
        for signal, (bits, direction) in m.signals.items():
            out.append(f"{direction} {'' if bits is None else f'[{bits - 1}:0] '}c{k}_{signal}")
    return out


def top(m):
    """A design with nothing but the block, and all of its pins as ports."""
    names = [p.split()[-1] for p in ports(m)]
    pins = ", ".join(f".{n}({n})" for n in names)
    return f"module top ({', '.join(ports(m))});\n  {m.name} ram ({pins});\nendmodule\n"


def test_names_are_the_same_in_all_views(files):
    m, f = files
    lef, lib, model, box = (f[s].read_text() for s in (".lef", ".lib", ".v", "_blackbox.sv"))
    names = [n for n in m.pin_names() if n not in SUPPLIES]
    assert re.findall(r"^  PIN (\S+)$", lef, re.M) == [*names, *SUPPLIES]
    signals = {n.split("[")[0] for n in names}
    assert set(re.findall(r"(?:pin|bus)\((\S+)\)", lib)) == signals
    for text in (model, box):
        head = text[text.index(f"module {m.name} ("):].split(");")[0]
        assert set(re.findall(r"(\w+)(?:,|\n)", head.split("(", 1)[1])) == signals
    for k in range(4):  # each clk is a clock, and nothing depends on that of another copy
        assert re.search(rf"PIN c{k}_clk\n    DIRECTION INPUT ;\n    USE CLOCK ;", lef)
        for bus in ("wd_in", "addr_in", "rd_out"):
            group = lib[lib.index(f"bus(c{k}_{bus})"):]
            group = group[:group.index("\n        }\n")] if "\n        }\n" in group else group
            assert set(re.findall(r'related_pin : "?(\w+)"?;', group)) == {f"c{k}_clk"}


def alone(m, name):
    """The first copy as a macro of its own, with the outline of the block."""
    return replace(m, name=name, copies=1, pins=tuple(
        replace(p, name=p.name.removeprefix("c0_")) for p in m.pins if p.name in SUPPLIES or p.name.startswith("c0_")))


def assert_same_arcs(m, block, single):
    """The Liberty files of a block and of a single macro."""
    def groups(text, prefix):
        parts = re.split(r"^        (?=(?:pin|bus)\()", text, flags=re.M)[1:]
        parts[-1] = parts[-1].split("        cell_leakage_power")[0]
        return [p.replace(prefix, "") for p in parts if p.split("(")[1].startswith(prefix)]

    want = groups(single, "")
    assert len(want) == len(m.signals)
    for k in range(m.copies):
        assert groups(block, f"c{k}_") == want
    leak = [float(re.search(r"cell_leakage_power : (\S+);", t.split("cell(")[1])[1]) for t in (single, block)]
    assert leak[1] == pytest.approx(m.copies * leak[0])


def test_arcs_are_those_of_one_copy(files):
    m, f = files
    assert_same_arcs(m, f[".lib"].read_text().replace(m.name, "one"), liberty.text(alone(m, "one")))


def test_simulated_numbers_are_those_of_one_copy(blocks, tmp_path):
    """The numbers of 64 x 8, where some address bits have times of their own, on smaller copies."""
    ly, b = blocks("line")
    results = json.loads((characterized.FOLDER / "asram_64x8.json").read_text())["corners"]
    corners = [copies.describe(b, characterized.describe(macro_layout.description(b.one), c, results[c.process]))
               for c in characterize.CORNERS]
    files = {p.name: p.read_text() for p in views.write(corners, ly, b.cell, tmp_path)}
    assert not any("MADE_UP" in name for name in files)
    for m in corners:
        block = files[f"{m.name}_{m.corner}_sim.lib"]
        assert "pin(c3_addr_in[1:0])" in block and 'when : "(c3_ce_in & !c3_we_in)";' in block
        assert_same_arcs(m, block.replace(m.name, "one"), liberty.text(alone(m, "one")))


@needs("sta")
def test_opensta_times_every_copy_from_its_own_clk(files, tmp_path):
    m, f = files
    (tmp_path / "top.v").write_text(top(m))
    clocks = "\n".join(f"create_clock -name k{k} -period {20 + k} [get_ports c{k}_clk]" for k in range(4))
    (tmp_path / "x.tcl").write_text(f"""
read_liberty {f['.lib']}
read_verilog top.v
link_design top
{clocks}
foreach k {{0 1 2 3}} {{ puts "PATH $k"; report_checks -to c${{k}}_rd_out[1] -unconstrained
  puts "SETUP $k"; report_checks -from c${{k}}_wd_in[0] -unconstrained }}
""")
    code, out = run("sta", "-no_splash", "-exit", "x.tcl", cwd=tmp_path)
    assert code == 0 and not re.search(r"Error|Warning", out), out
    for k, part in enumerate(re.split(r"PATH \d", out)[1:]):
        assert f"ram/c{k}_rd_out[1]" in part and f"clocked by k{k})" in part, part
        assert not re.search(rf"clocked by k[^{k}]\)", part), part


@needs("yosys")
def test_yosys_takes_the_block_as_a_blackbox(files, tmp_path):
    m, f = files
    (tmp_path / "top.v").write_text(top(m))
    for read in (f"read_liberty -overwrite -setattr liberty_cell -lib {f['.lib']}",
                 f"read_verilog -sv {f['_blackbox.sv']}"):
        code, out = run("yosys", "-p", f"{read}; read_verilog top.v; hierarchy -check -top top; synth -top top; stat",
                        cwd=tmp_path)
        assert code == 0 and "ERROR" not in out, out[-2000:]
        assert re.search(rf"1\s.*\b{m.name}\b", out.split("Printing statistics")[-1]), out[-2000:]


@needs("iverilog", "vvp")
def test_model_is_independent_memories(files, tmp_path):
    """Every copy with a clock and random inputs of its own, against a model of a single macro each."""
    m, f = files
    (tmp_path / "block.v").write_text(f[".v"].read_text())
    (tmp_path / "single.v").write_text(verilog.model(alone(m, "single")))
    signals = {"clk": 1, "ce_in": 1, "we_in": 1, "addr_in": 4, "wd_in": 2}
    names = [(k, n) for k in range(4) for n in signals]
    (tmp_path / "bench.v").write_text("module bench;\n" + "".join(
        f"  reg [{signals[n] - 1}:0] c{k}_{n} = 0;\n" for k, n in names) + "".join(
        f"  wire [1:0] c{k}_rd_out, want{k};\n  single s{k} (.rd_out(want{k}), "
        + ", ".join(f".{n}(c{k}_{n})" for n in signals) + ");\n" for k in range(4))
        + f"  {m.name} block (" + ", ".join(f".{p}({p})" for p in (x.split()[-1] for x in ports(m))) + ");\n"
        + "  integer i, seed = 3, differ = 0, reads = 0;\n  initial begin\n"
        + "    for (i = 0; i < 20000; i = i + 1) begin\n"
        + "".join(f"""      #1 c{k}_clk = 0; c{k}_ce_in = ($random(seed) & 7) != 0; c{k}_we_in = $random(seed);
      c{k}_addr_in = $random(seed); c{k}_wd_in = $random(seed); #1 c{k}_clk = $random(seed);
      #1 if (c{k}_rd_out !== want{k}) differ = differ + 1; if (^c{k}_rd_out !== 1'bx) reads = reads + 1;
""" for k in range(4))
        + '    end\n    $display("DIFFER %0d READS %0d", differ, reads);\n    $finish;\n  end\nendmodule\n')
    code, out = run("iverilog", "-g2012", "-o", "sim", "bench.v", "block.v", "single.v", cwd=tmp_path)
    assert code == 0, out
    code, out = run("vvp", "sim", cwd=tmp_path)
    differ, reads = map(int, re.search(r"DIFFER (\d+) READS (\d+)", out).groups())
    assert code == 0 and differ == 0 and reads > 10000, out[-500:]


ROUTE = """
read_lef {orfs}/lef/asap7_tech_1x_201209.lef
read_lef {orfs}/lef/asap7sc7p5t_28_R_1x_220121a.lef
read_lef {lef}
read_liberty {lib}
read_verilog top.v
link_design top
initialize_floorplan -die_area {{0 0 {x} {y}}} -core_area {{1.08 1.08 {cx} {cy}}} -site asap7sc7p5t
source {orfs}/openRoad/make_tracks.tcl
place_macro -macro_name ram -location {{{at} 5.4}} -orientation R0
place_pins -hor_layers M4 -ver_layers M5
source {orfs}/openRoad/pdn/grid_strategy-M1-M2-M5-M6.tcl
pdngen
set_routing_layers -signal M2-M7
pin_access
global_route
detailed_route -output_drc drc.rpt
write_def routed.def
"""


@needs_orfs
@pytest.mark.parametrize("stripes", ["beside", "over"])
def test_openroad_reaches_the_pins_between_the_copies(files, tmp_path, stripes):
    """Under the platform's power grid, whose M5 stripes can also lie over the pins of two copies next to each other."""
    m, f = files
    at = {"beside": 5400, "over": 6264}[stripes]
    inner = [p for p in m.pins if p.name not in SUPPLIES and any(r[0] in m.inner or r[2] in m.inner for r in p.shapes)]
    assert len(inner) > 20
    x, y = (270 * round(v / 270) for v in (m.width + at + 5400, m.height + 10800))
    (tmp_path / "top.v").write_text(top(m))
    (tmp_path / "route.tcl").write_text(ROUTE.format(orfs=ORFS, lef=f[".lef"], lib=f[".lib"], at=at / 1000, x=x / 1000,
                                                     y=y / 1000, cx=(x - 1080) / 1000, cy=(y - 1080) / 1000))
    code, out = run("openroad", "-exit", "-no_splash", "route.tcl", cwd=tmp_path, timeout=900)
    assert code == 0 and "ERROR" not in out, out[-3000:]
    assert set(re.findall(r"#macroNoAp\s+= (\d+)", out)) == {"0"}
    assert (tmp_path / "drc.rpt").read_text().strip() == ""
    special, nets = (part.split("END ")[0] for part in (tmp_path / "routed.def").read_text().split("NETS ")[1:3])
    routed = {n.split()[0] for n in re.split(r"^\s*- ", nets, flags=re.M)[1:] if "+ ROUTED" in n}
    assert routed == {n for n in m.pin_names() if n not in SUPPLIES}
    # The stripes are where the name of the test says. The edge of the pins between two copies is under them, or not
    lines = [int(v) - at for v in re.findall(r"M5 120 \+ SHAPE STRIPE \( (\d+) ", special)]
    middle = sum(m.inner[2:4]) / 2
    assert (min(abs(v - middle) for v in lines) < 200) is (stripes == "over")
