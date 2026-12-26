"""LEF, Liberty and Verilog of a macro, read by the tools that will use them.

There is no finished macro yet. These tests put invented pins, straps and numbers around a real data path,
which is enough to test the generators and nothing else.
"""
import os
import re
import shutil
import subprocess
from dataclasses import replace
from pathlib import Path

import klayout.db as kdb
import pytest

from conftest import needs_klayout, without

from asap7_sram import config, geom, macro as macros, tech
from asap7_sram.cells import BITCELLS
from asap7_sram.views import SUPPLIES, Macro, Pin, Power, Timing, check, lef, liberty, verilog, write

ORFS = config.ORFS / "flow" / "platforms" / "asap7"
needs_orfs = pytest.mark.skipif(not ORFS.exists(), reason="OpenROAD-flow-scripts not found, set ORFS")


def needs(*tools):
    missing = [t for t in tools if not shutil.which(t)]
    return pytest.mark.skipif(bool(missing), reason=f"not on PATH: {', '.join(missing)}")


def run(*cmd, cwd, stdin=None, timeout=100):
    p = subprocess.run([str(c) for c in cmd], cwd=cwd, input=stdin, capture_output=True, text=True, timeout=timeout)
    return p.returncode, p.stdout + p.stderr


SLEWS, LOADS = (0.01, 0.05, 0.2), (0.001, 0.01, 0.1)
TIMING = Timing(
    slews=SLEWS, loads=LOADS,
    clk_to_out=((0.101, 0.111, 0.211), (0.102, 0.112, 0.212), (0.103, 0.113, 0.213)),
    out_slew=(0.011, 0.021, 0.121),
    setup={"we_in": 0.031, "ce_in": 0.032, "addr_in": 0.033,
           "wd_in": ((0.041, 0.042, 0.043), (0.044, 0.045, 0.046), (0.047, 0.048, 0.049))},
    hold={"we_in": 0.006, "ce_in": 0.007, "addr_in": 0.008, "wd_in": -0.009}, min_period=0.25)
POWER = Power(leakage=1.5, cycle_energy=0.75, input_energy=0.002, clk_cap=0.004, input_cap=0.001)
WIDTH, HEIGHT = 5724, 10608
DX, DY = 270, 1680  # of the data path; keeps its M4 on the tracks


MASKED = replace(TIMING, setup=TIMING.setup | {"w_mask_in": 0.051}, hold=TIMING.hold | {"w_mask_in": 0.012})


def description(**changes):
    names = Macro("made_up_64x8", 64, 8, WIDTH, HEIGHT, (), TIMING, POWER, mask=changes.get("mask")).pin_names()
    pins = [Pin(n, ((0, 48 * (4 * i + 1), 84, 48 * (4 * i + 1) + 24),)) for i, n in enumerate(names[:-2])]
    for net, y in (("VDD", 624), ("VSS", 96)):
        ys = [DY + 864 * bit + y for bit in range(8)]
        pins.append(Pin(net, tuple((168, y, WIDTH - 24, y + 120) for y in ys)))
    times = MASKED if "mask" in changes else TIMING
    return replace(Macro("made_up_64x8", 64, 8, WIDTH, HEIGHT, tuple(pins), times, POWER,
                         made_up="all pins, supply straps, timing and power"), **changes)


def draw(m):
    ly = geom.new_layout()
    core = macros.datapath(ly, BITCELLS["111"], 16, 32)
    c = geom.Canvas(ly, m.name)
    c.cell.insert(kdb.CellInstArray(core.cell_index(), kdb.Trans(kdb.Vector(geom.dbu(DX), geom.dbu(DY)))))
    c.rect("boundary", 0, 0, m.width, m.height)
    c.rect("m2", 5500.25, 10500.25, 5600.75, 10518.75)  # off the 1 nm grid of the LEF
    for pin in m.pins:
        for r in pin.shapes:
            c.rect("m4", *r)
            if pin.name not in SUPPLIES:  # the wire goes on inside, where it is an obstruction next to the pin
                c.rect("m4", r[0], r[1], 128, r[3])
        r = pin.shapes[0]
        c.label("m4", (r[0] + r[2]) / 2, (r[1] + r[3]) / 2, pin.name)
    return ly, c.cell


@pytest.fixture(scope="module")
def demo():
    m = description()
    return m, *draw(m)


@pytest.fixture(scope="module")
def files(demo, tmp_path_factory):
    out = write(*demo, tmp_path_factory.mktemp("views"))
    return {"".join(p.name.partition("64x8")[2]): p for p in out}


def test_made_up_views_say_so(files):
    assert set(files) == {".lef", ".lib", ".v", "_blackbox.sv"}
    for path in files.values():
        assert path.name.startswith("MADE_UP_")
        assert "NOT A REAL MACRO" in "\n".join(path.read_text().splitlines()[:4])


# --- description ---------------------------------------------------------------------------------------

def moved(name, dx=0, dy=0, grow=0):
    def change(m):
        def move(pin):
            return replace(pin, shapes=tuple((a + dx, b + dy, c + dx, d + dy + grow) for a, b, c, d in pin.shapes))
        return replace(m, pins=tuple(move(p) if p.name == name else p for p in m.pins))
    return change


def timing(**changes):
    return lambda m: replace(m, timing=replace(m.timing, **changes))


@pytest.mark.parametrize("change,message", [
    (moved("clk", dy=24), "clk at .* is off the M4 tracks"),
    (moved("clk", dy=0.5), "not on the 1 nm grid"),
    (moved("clk", dx=48), "clk .* does not reach the left or right edge"),
    (moved("clk", dx=-48), "leaves the outline"),
    (moved("clk", grow=24), "clk .* is 48 nm wide"),
    (moved("wd_in[0]", dy=-192), r"rd_out\[7\] and wd_in\[0\] overlap"),
    (moved("VDD", dy=24), "VDD .* must have its lower edge on 48 k"),
    (moved("VDD", grow=24), "VDD .* is 144 nm wide"),
    (moved("VDD", dy=-384), "VDD and VSS are too close"),
    (lambda m: replace(m, pins=m.pins[1:]), r"no pin rd_out\[0\]"),
    (lambda m: replace(m, pins=(*m.pins, m.pins[0])), r"rd_out\[0\] is given twice"),
    (lambda m: replace(m, pins=(*m.pins, replace(m.pins[0], name="test"))), "unknown pin test"),
    (lambda m: replace(m, words=48), "48 words is not a power of two"),
    (lambda m: replace(m, width=5724.5), "outline"),
    (timing(clk_to_out=TIMING.clk_to_out[:2]), "clk_to_out must be a table of 3 x 3"),
    (timing(clk_to_out=((0.2, 0.1, 0.3),) * 3), "falls with a rising load"),
    (timing(slews=(0.05, 0.01, 0.2)), "slews must be"),
    (timing(setup={"we_in": 0.03}), "setup must be given for"),
    (timing(hold={**TIMING.hold, "we_in": float("nan")}), "hold of we_in has values"),
    (timing(setup={**TIMING.setup, "addr_in[1:0]": 0.05}), r"hold must be given for .*addr_in\[1:0\], addr_in"),
    (timing(**{kind: {**getattr(TIMING, kind), "addr_in[5:0]": 0.05} for kind in ("setup", "hold")}),
     "addr_in has no bits besides the lowest 6"),
    (timing(setup={**TIMING.setup, "addr_in[2:1]": 0.05}), "setup must be given for"),
    (timing(min_period=0), "min_period is 0"),
    (timing(constraint_slews=(0.01, 0.3)), "setup of wd_in must be a table of 2 x 2"),
    (timing(min_low=-0.1), "min_low is -0.1"),
    (lambda m: replace(m, power=replace(POWER, leakage=-1)), "leakage is -1"),
    (lambda m: replace(m, power=replace(POWER, cycle_energy={"read": 1})), "cycle_energy must be given for read"),
    (lambda m: replace(m, power=replace(POWER, input_cap=dict.fromkeys(TIMING.setup, 0.0))), "input_cap of we_in is 0"),
])
def test_wrong_descriptions_are_rejected(change, message):
    check(description())
    with pytest.raises(ValueError, match=message):
        check(change(description()))


def shorten(m, net, end):
    def cut(pin):
        return replace(pin, shapes=tuple((x0, y0, end, y1) for x0, y0, _, y1 in pin.shapes))
    return replace(m, pins=tuple(cut(p) if p.name == net else p for p in m.pins))


def test_macro_that_the_power_grid_can_miss_gives_a_warning():
    m = description()
    with pytest.warns(UserWarning, match="without VSS"):
        check(shorten(m, "VSS", 5000))


# --- LEF -----------------------------------------------------------------------------------------------

def lef_rects(text, layer):
    """(pin rectangles by name, obstructions) on a layer, in nm."""
    pins, blocked, pin, current = {}, [], None, None
    for line in text.splitlines():
        word = line.split() or [""]
        if word[0] == "PIN":
            pin = word[1]
        elif word[0] == "OBS":
            pin = None
        elif word[0] == "LAYER":
            current = word[1]
        elif word[0] == "RECT" and current == layer:
            rect = [round(float(v) * 1000, 3) for v in word[1:5]]
            (blocked if pin is None else pins.setdefault(pin, [])).append(rect)
    return pins, blocked


def test_lef_blocks_the_whole_macro(demo, files):
    m, *_ = demo
    for layer in ("M1", "M2", "M3", "M4"):
        pins, blocked = lef_rects(files[".lef"].read_text(), layer)
        assert blocked == [[0, 0, m.width, m.height]]
        assert pins == ({p.name: [list(r) for r in p.shapes] for p in m.pins} if layer == "M4" else {})


@pytest.mark.parametrize("layer,rect,message", [
    ("m4", (0, 48, 84, 72), r"there is no M4 under all of rd_out\[0\]"),
    ("m4", (5000, 1776, 5100, 1896), "there is no M4 under all of VSS"),
    ("boundary", (5500, 0, WIDTH, HEIGHT), "the boundary layer spans"),
])
def test_layout_that_lacks_something_is_rejected(demo, layer, rect, message):
    m, ly, cell = demo
    lef.text(m, *without(ly, cell, layer))
    with pytest.raises(ValueError, match=message):
        lef.text(m, *without(ly, cell, layer, rect))


def test_layout_that_contradicts_the_description_is_rejected():
    m = description()
    ly, cell = draw(m)
    lef.text(m, ly, cell)
    swap = {"rd_out[0]": "rd_out[1]", "rd_out[1]": "rd_out[0]"}
    with pytest.raises(ValueError, match=r"the M4 of rd_out\[0\] carries the label rd_out\[1\]"):
        lef.text(replace(m, pins=tuple(replace(p, name=swap.get(p.name, p.name)) for p in m.pins)), ly, cell)
    with pytest.raises(ValueError, match="ORFS looks for other in the GDS"):
        lef.text(replace(m, name="other"), ly, cell)
    cell.shapes(ly.layer(*tech.LAYERS["m5"])).insert(kdb.Box(0, 0, 100, 1000))
    with pytest.raises(ValueError, match="M5 is used"):
        lef.text(m, ly, cell)
    ly, cell = draw(m)
    labels = cell.shapes(ly.layer(tech.LAYERS["m4"][0], tech.LABEL_DATATYPE))
    labels.erase(next(s for s in labels.each() if s.text_string == "clk"))
    with pytest.raises(ValueError, match="no M4 label clk on that pin"):
        lef.text(m, ly, cell)


@needs_orfs
def test_lef_in_klayout(demo, files, tmp_path):
    m, *_ = demo
    options = kdb.LoadLayoutOptions()
    options.lefdef_config.dbu = tech.DBU
    options.lefdef_config.read_lef_with_def = False
    options.lefdef_config.lef_files = [str(ORFS / "lef" / "asap7_tech_1x_201209.lef")]
    options.lefdef_config.macro_resolution_mode = 1
    ly = kdb.Layout()
    ly.read(str(files[".lef"]), options)
    assert [c.name for c in ly.top_cells()] == [m.name]


OPENROAD = """
read_lef {tech}
read_lef {lef}
set block_lib [lindex [[ord::get_db] getLibs] end]
set master [$block_lib findMaster made_up_64x8]
puts "SIZE [$master getWidth] [$master getHeight] [$master getType]"
puts "SYMMETRY [$master getSymmetryX] [$master getSymmetryY] [$master getSymmetryR90]"
puts "OBSTRUCTIONS [llength [$master getObstructions]]"
foreach term [$master getMTerms] {{
  set count 0
  foreach pin [$term getMPins] {{ incr count [llength [$pin getGeometry]] }}
  puts "PIN [$term getName] [$term getIoType] [$term getSigType] $count"
}}
"""

PLACES = [(2160, 2160), (10800, 2160), (2211, 15120), (12345, 15120)]
# A die with four macros, the platform's own tracks and power grid, and nothing else
POWER_GRID = """
read_lef {tech}
read_lef {cells}
read_lef {lef}
read_def {def}
source {orfs}/openRoad/make_tracks.tcl
source {orfs}/openRoad/pdn/grid_strategy-M1-M2-M5-M6.tcl
pdngen
write_def pdn.def
"""


@needs_orfs
@needs("openroad")
def test_openroad_reads_the_lef(demo, files, tmp_path):
    m, *_ = demo
    script = tmp_path / "read.tcl"
    script.write_text(OPENROAD.format(tech=ORFS / "lef" / "asap7_tech_1x_201209.lef", lef=files[".lef"]))
    code, out = run("openroad", "-exit", "-no_splash", script, cwd=tmp_path)
    assert code == 0 and not re.search(r"ERROR|WARNING", out), out
    assert f"SIZE {WIDTH} {HEIGHT} BLOCK" in out and "SYMMETRY 1 1 0" in out
    pins = dict(re.findall(r"^PIN (\S+) (\w+ \w+ \d+)$", out, re.M))
    assert list(pins) == m.pin_names()
    assert pins["clk"] == "INPUT CLOCK 1" and pins["rd_out[7]"] == "OUTPUT SIGNAL 1"
    assert pins["VDD"] == "INOUT POWER 8" and pins["VSS"] == "INOUT GROUND 8"


def grid_vias(lef_file, folder, orient):
    """Vias from M4 to the M5 stripes of the platform's power grid: {(net, macro position): count}"""
    placed = [f"- u{i} made_up_64x8 + FIXED ( {x} {y} ) {orient} ;" for i, (x, y) in enumerate(PLACES)]
    rows = [f"ROW ROW_{i} asap7sc7p5t 1080 {1080 + 270 * i} {'FS' if i % 2 else 'N'} DO 360 BY 1 STEP 54 0 ;"
            for i in range(92)]
    (folder / "in.def").write_text("\n".join([
        "VERSION 5.8 ;", 'DIVIDERCHAR "/" ;', 'BUSBITCHARS "[]" ;', "DESIGN top ;", "UNITS DISTANCE MICRONS 1000 ;",
        "DIEAREA ( 0 0 ) ( 21600 27000 ) ;", *rows, f"COMPONENTS {len(placed)} ;", *placed, "END COMPONENTS",
        "END DESIGN", ""]))
    (folder / "pdn.tcl").write_text(POWER_GRID.format(
        tech=ORFS / "lef" / "asap7_tech_1x_201209.lef", cells=ORFS / "lef" / "asap7sc7p5t_28_R_1x_220121a.lef",
        lef=lef_file, orfs=ORFS, **{"def": folder / "in.def"}))
    code, out = run("openroad", "-exit", "-no_splash", "pdn.tcl", cwd=folder)
    assert code == 0 and "ERROR" not in out, out
    nets = re.split(r"^\s*- ", (folder / "pdn.def").read_text().split("SPECIALNETS")[1], flags=re.M)[1:]
    assert {n.split()[0] for n in nets} == set(SUPPLIES)
    counts = {}
    for net in nets:
        vias = [(int(x), int(y)) for x, y in re.findall(r"M4 0 \+ SHAPE STRIPE \( (\d+) (\d+) \) VIA45", net)]
        for x0, y0 in PLACES:
            counts[net.split()[0], (x0, y0)] = sum(x0 < x < x0 + WIDTH and y0 < y < y0 + HEIGHT for x, y in vias)
    return counts


@needs_orfs
@needs("openroad")
@pytest.mark.parametrize("orient", ["N", "S", "FN", "FS"])
def test_platform_power_grid_connects_the_macro(files, tmp_path, orient):
    counts = grid_vias(files[".lef"], tmp_path, orient)
    assert min(counts.values()) >= 8, counts  # every strap of both nets, wherever the macro is


@needs_orfs
@needs("openroad")
def test_platform_power_grid_misses_short_straps_without_a_word(tmp_path):
    """The reason for the warning about the width. VDD keeps its length and shows that the check works."""
    m = shorten(description(), "VSS", 2000)
    with pytest.warns(UserWarning, match="without VSS"):
        (tmp_path / "short.lef").write_text(lef.text(m, *draw(m)))
    counts = grid_vias(tmp_path / "short.lef", tmp_path, "N")
    assert min(n for (net, _), n in counts.items() if net == "VSS") == 0
    assert min(n for (net, _), n in counts.items() if net == "VDD") >= 8


ROUTE = """
read_lef {orfs}/lef/asap7_tech_1x_201209.lef
read_lef {orfs}/lef/asap7sc7p5t_28_R_1x_220121a.lef
read_lef {lef}
read_liberty {lib}
read_verilog top.v
link_design top
initialize_floorplan -die_area {{0 0 16.2 21.6}} -core_area {{1.08 1.08 15.12 20.52}} -site asap7sc7p5t
source {orfs}/openRoad/make_tracks.tcl
place_macro -macro_name ram -location {{5.4 5.4}} -orientation R0
place_pins -hor_layers M4 -ver_layers M5
source {orfs}/openRoad/pdn/grid_strategy-M1-M2-M5-M6.tcl
pdngen
set_routing_layers -signal M2-M7
global_route
detailed_route -output_drc drc.rpt
write_def routed.def
"""


@needs_orfs
@needs_klayout
@needs("openroad")
def test_openroad_routes_to_the_pins_and_the_gds_fits_in(demo, files, tmp_path):
    """The macro alone in a small design, up to the point where ORFS puts the GDS into the routed layout."""
    m, ly, cell = demo
    (tmp_path / "top.v").write_text(TOP)
    (tmp_path / "route.tcl").write_text(ROUTE.format(orfs=ORFS, lef=files[".lef"], lib=files[".lib"]))
    code, out = run("openroad", "-exit", "-no_splash", "route.tcl", cwd=tmp_path)
    assert code == 0 and "ERROR" not in out, out[-3000:]
    assert (tmp_path / "drc.rpt").read_text().strip() == ""

    geom.write_gds(ly, cell, tmp_path / "good.gds")
    copy = kdb.Layout()
    copy.read(str(tmp_path / "good.gds"))
    copy.top_cell().name = "other"
    copy.write(str(tmp_path / "wrong_name.gds"))
    lefs = [ORFS / "lef" / "asap7_tech_1x_201209.lef", ORFS / "lef" / "asap7sc7p5t_28_R_1x_220121a.lef",
            files[".lef"]]
    technology = re.sub("<lef-files>.*</lef-files>", "".join(f"<lef-files>{f}</lef-files>" for f in lefs),
                        (ORFS / "KLayout" / "asap7.lyt").read_text())
    (tmp_path / "klayout.lyt").write_text(technology)
    for name, errors in (("good", 0), ("wrong_name", 1)):
        settings = {"design_name": "top", "in_def": tmp_path / "routed.def", "in_files": tmp_path / f"{name}.gds",
                    "seal_file": "", "out_file": tmp_path / f"{name}_merged.gds", "layer_map": "",
                    "tech_file": tmp_path / "klayout.lyt"}
        arguments = [a for k, v in settings.items() for a in ("-rd", f"{k}={v}")]
        script = ORFS.parents[1] / "util" / "def2stream.py"
        code, out = run(config.tool("klayout"), "-zz", *arguments, "-r", script, cwd=tmp_path)
        assert code == errors, out
    merged = kdb.Layout()
    merged.read(str(tmp_path / "good_merged.gds"))
    ram, = (i for i in merged.cell("top").each_inst() if i.cell.name == m.name)
    # every signal pin has a wire of the router on it
    wires = kdb.Region(merged.cell("top").shapes(merged.layer(*tech.LAYERS["m4"])))
    vias = kdb.Region(merged.cell("top").begin_shapes_rec(merged.layer(*tech.LAYERS["v4"])))
    for pin in m.pins:
        shapes = kdb.Region([kdb.Box(*map(geom.dbu, r)) for r in pin.shapes]).transformed(ram.trans)
        assert not shapes.interacting(wires + vias).is_empty(), pin.name


# --- Liberty -------------------------------------------------------------------------------------------

def liberty_tree(text):
    """Groups of a Liberty file as {(group, argument): subtree}, attributes as {name: value}."""
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S).replace("\\\n", " ")
    tokens = iter(re.findall(r'(\w+)\s*\(([^()]*)\)\s*(\{)?|(\w+)\s*:\s*("[^"]*"|[^;"\s]+)\s*;?|(\})', text))

    def group():
        out = []
        for name, arg, opens, attribute, value, closes in tokens:
            if closes:
                return out
            if attribute:
                out.append((attribute, value.strip('"'), None))
            else:
                out.append((name, " ".join(arg.split()), group() if opens else None))
        return out
    return group()


def structure(tree, cell):
    """Every group and attribute with the path to it, without numbers and names of this one memory."""
    paths = set()
    for name, value, body in tree:
        value = value.strip('"').replace(cell, "CELL")
        keep = body is not None and name not in ("operating_conditions",) or name in (
            "timing_type", "timing_sense", "related_pin", "time_unit", "voltage_unit", "current_unit", "direction",
            "leakage_power_unit", "capacitive_load_unit", "bus_type", "address", "clocked_on", "type",
            "delay_model")
        key = f"{name} {value}" if keep else name
        paths.add(key)
        paths |= {f"{key} / {p}" for p in structure(body or [], cell)}
    return paths


@needs_orfs
@pytest.mark.parametrize("name", ["fakeram7_64x21", "fakeram7_256x32", "fakeram7_2048x39"])
def test_liberty_has_the_structure_of_fakeram(files, name):
    ours = structure(liberty_tree(files[".lib"].read_text()), "made_up_64x8")
    theirs = structure(liberty_tree((ORFS / "lib" / "NLDM" / f"{name}.lib").read_text()), name)
    assert len(theirs) > 200
    assert ours == theirs - {"library CELL / date"}  # no date, so that the same input gives the same file


STA = """
read_liberty {lib}
read_verilog top.v
link_design top
create_clock -name clk -period 1 [get_ports clk]
set_clock_transition {clk_slew} [get_clocks clk]
set_input_transition {pin_slew} [get_ports {{a* we ce d*}}]
set_input_delay 0 -clock clk [get_ports {{a* we ce d*}}]
set_output_delay 0 -clock clk [get_ports q*]
set_load -pin_load {load} [get_ports q*]
foreach {{from to delay}} {{
  clk q[3] max a[2] clk max we clk max ce clk max d[5] clk max a[2] clk min d[5] clk min
}} {{
  puts "PATH $from $delay"
  if {{ $from == "clk" }} {{ report_checks -to $to -format full_clock_expanded -digits 5
  }} else {{ report_checks -from $from -path_delay $delay -digits 5 }}
}}
report_check_types -min_period -digits 5
"""
TOP = """module top (input clk, input [5:0] a, input we, input ce, input [7:0] d, output [7:0] q);
  made_up_64x8 ram (.clk(clk), .addr_in(a), .we_in(we), .ce_in(ce), .wd_in(d), .rd_out(q));
endmodule
"""


@needs("sta")
@pytest.mark.parametrize("i,j", [(0, 2), (1, 0), (2, 1)])
def test_opensta_reads_back_the_numbers(files, tmp_path, i, j):
    (tmp_path / "top.v").write_text(TOP)
    (tmp_path / "x.tcl").write_text(STA.format(lib=files[".lib"], clk_slew=SLEWS[i], pin_slew=SLEWS[j],
                                               load=LOADS[j]))
    code, out = run("sta", "-no_splash", "-exit", "x.tcl", cwd=tmp_path)
    assert code == 0 and not re.search(r"Error|Warning", out), out
    paths = {tuple(p.split()[:2]): p for p in out.split("PATH ")[1:]}

    def number(path, text):
        return float(re.search(rf"^\s*(-?[\d.]+)\s.*{text}", paths[path], re.M)[1])

    assert number(("clk", "max"), r"ram/rd_out\[3\]") == pytest.approx(TIMING.clk_to_out[i][j], abs=2e-5)
    for path, kind, pin in ((("a[2]", "max"), "setup", "addr_in"), (("we", "max"), "setup", "we_in"),
                            (("ce", "max"), "setup", "ce_in"), (("d[5]", "max"), "setup", "wd_in"),
                            (("a[2]", "min"), "hold", "addr_in"), (("d[5]", "min"), "hold", "wd_in")):
        want = TIMING.constraint(kind, pin)[i][j] * (-1 if kind == "setup" else 1)
        assert number(path, f"library {kind} time") == pytest.approx(want, abs=2e-5), (path, paths[path])
    assert re.search(r"\b0\.25000\b", out.split("PATH ")[-1]), out


# A macro whose numbers are known, with what only that has: energy for each kind of cycle, values for each input,
# limits for clk, own slews for setup and hold, and one Liberty file for each corner
KNOWN = replace(TIMING, constraint_slews=(0.02, 0.3), min_high=0.061, min_low=0.072,
                setup=TIMING.setup | {"wd_in": ((0.041, 0.042), (0.043, 0.044)), "addr_in[1:0]": 0.055},
                hold=TIMING.hold | {"addr_in[1:0]": 0.013})
ENERGY = {"read": 0.7, "write": 0.8, "idle": 0.1}
KNOWN_POWER = replace(POWER, cycle_energy=ENERGY,
                      input_energy={"we_in": 0.01, "ce_in": 0.02, "addr_in": 0.03, "addr_in[1:0]": 0.05,
                                    "wd_in": 0.04},
                      input_cap={"we_in": 0.0011, "ce_in": 0.0012, "addr_in": 0.0013, "wd_in": 0.0014})
CORNERS = (("SS", 0.63, 100.0), ("TT", 0.7, 25.0))
KNOWN_STA = """
read_liberty {lib}
read_verilog top.v
link_design top
create_clock -name clk -period 1 [get_ports clk]
set_clock_transition 0.3 [get_clocks clk]
set_input_transition 0.02 [get_ports {{a* we ce d*}}]
set_input_delay 0 -clock clk [get_ports {{a* we ce d*}}]
report_checks -from d[5] -path_delay max -digits 5
foreach bit {{0 1 2 5}} {{ foreach delay {{max min}} {{
  puts "PATH a[$bit] $delay"
  report_checks -from a[$bit] -path_delay $delay -digits 5
}} }}
puts "PATHS END"
foreach fall {{0.1 0.9}} {{
  create_clock -name clk -period 1 -waveform "0 $fall" [get_ports clk]
  report_check_types -min_pulse_width -digits 5 -verbose
}}
foreach pin {{we_in ce_in addr_in[1] addr_in[2] wd_in[1]}} {{
  puts "CAP $pin [get_property [get_lib_pins */made_up_64x8/$pin] capacitance]"
}}
set_power_activity -input -activity 0 -duty 0
foreach {{kind we ce}} {{read 0 1 write 1 1 idle 1 0}} {{
  set_power_activity -input_ports we -activity 0 -duty $we
  set_power_activity -input_ports ce -activity 0 -duty $ce
  puts "POWER $kind"
  report_power -instances ram -digits 6
}}
foreach bit {{1 2}} {{
  set_power_activity -input_ports a[$bit] -activity 1 -duty 0.5
  puts "POWER idle a[$bit]"
  report_power -instances ram -digits 6
  set_power_activity -input_ports a[$bit] -activity 0 -duty 0
}}
"""


@pytest.fixture(scope="module")
def known(demo, tmp_path_factory):
    m, ly, cell = demo
    macros = [replace(m, made_up=None, timing=KNOWN, power=KNOWN_POWER, process=p, voltage=v, temperature=t)
              for p, v, t in CORNERS]
    return write(macros, ly, cell, tmp_path_factory.mktemp("known"))


def test_every_corner_gets_a_file(known):
    libraries = [f"made_up_64x8_{corner}_sim.lib" for corner in ("SS_0P63V_100C", "TT_0P7V_25C")]
    assert {p.name for p in known} == {*libraries, "made_up_64x8.lef", "made_up_64x8.v", "made_up_64x8_blackbox.sv"}
    for path in known:
        assert "Made up" not in path.read_text() and "NOT A REAL" not in path.read_text()
        if path.name in libraries:
            assert f"library({path.name.removesuffix('_sim.lib')})" in path.read_text()


@needs("sta")
def test_opensta_reads_back_what_only_known_macros_have(known, tmp_path):
    (tmp_path / "top.v").write_text(TOP)
    (tmp_path / "x.tcl").write_text(KNOWN_STA.format(lib=known[2]))
    code, out = run("sta", "-no_splash", "-exit", "x.tcl", cwd=tmp_path)
    assert code == 0 and not re.search(r"Error|Warning", out), out
    assert float(re.search(r"(-[\d.]+)\s.*library setup time", out)[1]) == pytest.approx(-0.043, abs=2e-5)
    paths = out.split("PATHS END")[0].split("PATH ")[1:]
    assert len(paths) == 8
    for path in paths:  # each bit has its own values, or those of the rest of the bus
        bit, kind = re.match(r"a\[(\d)\] (max|min)", path).groups()
        name = "addr_in[1:0]" if int(bit) < 2 else "addr_in"
        kind, sign = ("setup", -1) if kind == "max" else ("hold", 1)
        found = float(re.search(rf"(-?[\d.]+)\s.*library {kind} time", path)[1])
        assert found == pytest.approx(sign * getattr(KNOWN, kind)[name], abs=2e-5), path
    for level, ns in (("high", KNOWN.min_high), ("low", KNOWN.min_low)):
        assert float(re.search(rf"([\d.]+)\s+required pulse width \({level}\)", out)[1]) == ns
    for pin, pF in KNOWN_POWER.input_cap.items():
        assert float(re.search(rf"CAP {pin}\S* (\S+)", out)[1]) == pytest.approx(pF, rel=1e-3), out
    def internal(report: str) -> float:
        return float(re.search(r"^\s*(\d\S+)\s.*\bram$", report, re.M)[1])  # W, at 1 GHz

    *cycles, column, row = out.split("POWER ")[1:]
    for kind, report in zip(ENERGY, cycles, strict=True):
        assert report.startswith(kind) and internal(report) == pytest.approx(ENERGY[kind] * 1e-3, rel=1e-3), report
    for report, name in ((column, "addr_in[1:0]"), (row, "addr_in")):  # which changes once in every cycle
        fJ = ENERGY["idle"] + KNOWN_POWER.input_energy[name]
        assert internal(report) == pytest.approx(fJ * 1e-3, rel=1e-3), report


@needs("yosys")
def test_yosys_takes_the_macro_as_a_blackbox(files, known, tmp_path):
    (tmp_path / "top.v").write_text(TOP)
    for ports in (f"read_liberty -overwrite -setattr liberty_cell -lib {files['.lib']}",
                  f"read_liberty -overwrite -setattr liberty_cell -lib {known[2]}",
                  f"read_verilog -sv {files['_blackbox.sv']}"):
        script = f"{ports}; read_verilog top.v; hierarchy -check -top top; synth -top top; stat"
        code, out = run("yosys", "-p", script, cwd=tmp_path)
        assert code == 0 and "ERROR" not in out, out[-2000:]
        assert re.search(r"1\s.*\bmade_up_64x8\b", out.split("Printing statistics")[-1]), out[-2000:]
        assert "$_DFF" not in out.split("Printing statistics")[-1]


# --- Verilog -------------------------------------------------------------------------------------------

BENCH = """
module bench;
  reg clk = 0, we = 0, ce = 0;
  reg [5:0] a = 0;
  reg [7:0] d = 0, m = 0;
  wire [7:0] q0, q1;
  integer i, seed = {seed}, differ = 0, reads = 0, writes = 0;
  {ours} ours (.clk(clk), .addr_in(a), .we_in(we), .ce_in(ce), .wd_in(d), .rd_out(q0){mask});
  {theirs} theirs (.clk(clk), .addr_in(a), .we_in(we), .ce_in(ce), .wd_in(d), .rd_out(q1){every});
  always #5 clk = ~clk;
  initial begin
    {init}
    for (i = 0; i < 20000; i = i + 1) begin
      @(negedge clk);
      if (i > 0 && q0 !== q1) differ = differ + 1;
      a = $random(seed); d = $random(seed); we = $random(seed); ce = ($random(seed) & 7) != 0;
      m = $random(seed);
      reads = reads + (ce & ~we); writes = writes + (ce & we);
    end
    @(negedge clk);
    for (i = 0; i < 64; i = i + 1) if (ours.mem[i] !== theirs.mem[i]) differ = differ + 1;
    $display("DIFFER %0d READS %0d WRITES %0d", differ, reads, writes);
    $finish;
  end
endmodule
"""


def compare(tmp_path, ours, theirs, names, init="", mask=("", "")):
    (tmp_path / "ours.v").write_text(ours)
    (tmp_path / "theirs.v").write_text(theirs)
    (tmp_path / "bench.v").write_text(BENCH.format(seed=7, ours=names[0], theirs=names[1], init=init,
                                                  mask=mask[0], every=mask[1]))
    code, out = run("iverilog", "-g2012", "-o", "sim", "bench.v", "ours.v", "theirs.v", cwd=tmp_path)
    assert code == 0, out
    code, out = run("vvp", "sim", cwd=tmp_path)
    differ, reads, writes = map(int, re.search(r"DIFFER (\d+) READS (\d+) WRITES (\d+)", out).groups())
    assert code == 0 and reads > 5000 and writes > 5000
    return differ


def fakeram(name="fakeram7_64x8", fix=True, mask=False, keeps=True):
    """ORFS's own model, cut down to our size. With fix=True a write replaces the word, and with `keeps` the output
    stays as it is without ce_in. With a mask it is what FakeRAM's generator makes: ORFS has only taken the mask out."""
    text = (ORFS / "verilog" / "fakeram7_64x21.v").read_text().replace("fakeram7_64x21", name)
    text = text.replace("BITS = 21", "BITS = 8").replace("(posedge clk *> rd_out)", "(clk *> rd_out)")
    if keeps:
        assert text.count("rd_out <= 'x;") == 1
        text = text.replace("rd_out <= 'x;", "rd_out <= rd_out;")
    if fix:
        assert text.count("(wd_in) | (mem[addr_in])") == 1
        text = text.replace("(wd_in) | (mem[addr_in])",
                            "(wd_in & w_mask_in) | (mem[addr_in] & ~w_mask_in)" if mask else "wd_in")
    if mask:
        text = text.replace("   wd_in,\n", "   wd_in,\n   w_mask_in,\n", 1)
        text = text.replace("wd_in;\n", "wd_in;\n   input  [BITS-1:0]        w_mask_in;\n", 1)
        assert text.count("w_mask_in") == 4
    return text


NAMES = ("made_up_64x8", "fakeram7_64x8")


@needs_orfs
@needs("iverilog", "vvp")
def test_model_behaves_like_fakeram(tmp_path):
    ours = verilog.model(description())
    assert compare(tmp_path, ours, fakeram(), NAMES) == 0
    # the comparison notices a wrong model
    wrong = ours.replace("mem[addr_in] <= wd_in", "mem[addr_in] <= wd_in ^ 8'h01")
    assert wrong != ours and compare(tmp_path, wrong, fakeram(), NAMES) > 100
    # as shipped, the output of FakeRAM is unknown in the cycles without ce_in, one of eight
    assert 2000 < compare(tmp_path, ours, fakeram(keeps=False), NAMES) < 3000


@needs_orfs
@needs("iverilog", "vvp")
@pytest.mark.parametrize("bits,ours,every", [(1, "m", "m"), (4, "m[1:0]", "{{4{m[1]}}, {4{m[0]}}}"),
                                             (8, "m[0]", "{8{m[0]}}")])
def test_mask_behaves_like_fakeram(tmp_path, bits, ours, every):
    """FakeRAM gets a mask bit for every bit. Where several bits share one, that is the same for all of them."""
    model, mask = verilog.model(description(mask=bits)), (f", .w_mask_in({ours})", f", .w_mask_in({every})")
    assert compare(tmp_path, model, fakeram(mask=True), NAMES, mask=mask) == 0
    assert compare(tmp_path, model.replace("~mask", "mask"), fakeram(mask=True), NAMES, mask=mask) > 100


@needs("iverilog", "yosys", "verilator")
def test_views_with_a_mask(tmp_path):
    """Lint, a blackbox for yosys from the Liberty file, and the constraints of the mask."""
    m = description(mask=4)
    assert m.pin_names()[16:18] == ["w_mask_in[0]", "w_mask_in[1]"]
    (tmp_path / "ram.v").write_text(verilog.model(m))
    (tmp_path / "ram.lib").write_text(liberty.text(m))
    code, out = run("verilator", "--lint-only", "-Wno-fatal", "-Wno-DECLFILENAME", "ram.v", cwd=tmp_path)
    assert code == 0 and "%Error" not in out, out
    script = "read_liberty -lib ram.lib; select -assert-count 1 =made_up_64x8/i:w_mask_in =made_up_64x8/s:2 %i"
    code, out = run("yosys", "-p", script, cwd=tmp_path)
    assert code == 0, out[-2000:]
    mask = liberty.text(m).split("bus(w_mask_in)")[1].split("bus(")[0]
    assert "made_up_64x8_MASK" in mask
    values = [set(re.findall(r"[\d.]+", v)) for v in re.findall(r"values \((.*)\)", mask)]
    assert values[:4] == [{"0.051"}, {"0.051"}, {"0.012"}, {"0.012"}]
    with pytest.raises(ValueError, match="setup must be given for wd_in, w_mask_in"):
        check(replace(m, timing=TIMING))


@needs_orfs
@needs("iverilog", "vvp")
def test_fakeram_itself_never_clears_a_bit(tmp_path):
    """Why the test above has to patch FakeRAM: as shipped, it ORs new data into the old word."""
    zero = "for (i = 0; i < 64; i = i + 1) begin ours.mem[i] = 0; theirs.mem[i] = 0; end"
    assert compare(tmp_path, verilog.model(description()), fakeram(fix=False), NAMES, zero) > 1000
    ored = verilog.model(description()).replace("mem[addr_in] <= wd_in", "mem[addr_in] <= wd_in | mem[addr_in]")
    assert compare(tmp_path, ored, fakeram(fix=False), NAMES, zero) == 0


DIRECTED = """
module bench;
  reg clk = 0, we = 1, ce = 1;
  reg [5:0] a = 5;
  reg [7:0] d = 8'hA5;
  wire [7:0] q;
  made_up_64x8 ram (.clk(clk), .addr_in(a), .we_in(we), .ce_in(ce), .wd_in(d), .rd_out(q));
  task tick; begin #5 clk = 1; #5 clk = 0; end endtask
  initial begin
    tick; d = 8'h0F; tick; $display("WRITE %h", q);
    we = 0; tick; $display("READ %h", q);
    ce = 0; we = 1; d = 0; tick; a = 9; tick; $display("IDLE %h", q);
    ce = 1; we = 0; a = 5; tick; $display("KEPT %h", q);
    ce = 1'bx; tick; ce = 1; tick; $display("LOST %h", q);
  end
endmodule
"""


@needs("iverilog", "vvp")
@pytest.mark.parametrize("old,after_write", [(True, "a5"), (False, "xx")])
def test_model_step_by_step(tmp_path, old, after_write):
    (tmp_path / "ram.v").write_text(verilog.model(description(old_data_on_write=old)))
    (tmp_path / "bench.v").write_text(DIRECTED)
    assert run("iverilog", "-g2012", "-o", "sim", "bench.v", "ram.v", cwd=tmp_path)[0] == 0
    _, out = run("vvp", "sim", cwd=tmp_path)
    seen = dict(re.findall(r"^([A-Z]+) (\w+)$", out, re.M))
    assert seen == {"WRITE": after_write, "READ": "0f", "IDLE": "0f", "KEPT": "0f", "LOST": "xx"}


@needs("verilator")
def test_verilator_accepts_both_files(files, tmp_path):
    for name in (".v", "_blackbox.sv"):
        code, out = run("verilator", "--lint-only", "-Wno-fatal", "-Wno-DECLFILENAME", files[name], cwd=tmp_path)
        assert code == 0 and "%Error" not in out, out


def test_mask_has_to_fit_the_bits():
    with pytest.raises(ValueError, match="8 bits cannot share mask bits by 3"):
        check(description(mask=3))


def test_liberty_and_verilog_check_the_description():
    broken = description(words=48)
    for make in (liberty.text, verilog.model, verilog.blackbox):
        with pytest.raises(ValueError, match="48 words"):
            make(broken)
