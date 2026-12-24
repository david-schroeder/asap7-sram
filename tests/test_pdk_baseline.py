"""Run our checks on the PDK's own standard cells, which should pass."""
import klayout.db as kdb
import pytest
from conftest import needs_klayout, needs_pdk

from asap7_sram import config, geom, tech
from asap7_sram.verify import drc, lvs

# The PDK's layout and netlist put the transistors of a series stack in a different order.
# Same logic, but a different circuit, so LVS rightly objects.
SERIES_ORDER_DIFFERS = {"SDFLx1", "SDFLx2", "SDFLx3", "OAI221xp5", "AOI211xp5", "A2O1A1O1Ixp25", "OAI21x1"}
# These only differ in which input drives which transistor of a stack. Without looking at pin names they
# match. The flip-flop's layout spells RESETn and SETn with a capital N.
INPUT_ORDER_DIFFERS = {"AND4x1", "AO21x1", "AO21x2", "AOI32xp33", "DFFASRHQNx1", "FAx1", "OAI31xp33",
                       "OAI31xp67", "OAI322xp33", "OAI32xp33", "OAI33xp33", "OR2x6", "XNOR2x1", "XOR2x2"}
# In these, some SDT is a fin taller than the ACTIVE under it, which SDT.ACTIVE.AUX.2 forbids.
SDT_PAST_ACTIVE = {"AO33x2", "BUFx2", "BUFx4", "BUFx4f", "CKINVDCx9p33", "ICGx2p67DC", "ICGx4DC", "ICGx5p33DC",
                   "ICGx6p67DC", "OAI22xp33"}
NO_NETLIST = {"TAPCELL", "TAPCELL_WITH_FILLER", "FILLER", "FILLERxp5"}


def library(vt):
    ly = kdb.Layout()
    ly.read(str(config.STDCELL / "GDS" / f"asap7sc7p5t_28_{vt}_220121a.gds"))
    return ly


@needs_pdk
@pytest.mark.parametrize("vt", ["R", "SRAM"])
def test_lvs_agrees_with_pdk_netlists(vt):
    ly = library(vt)
    cdl = lvs.read_cdl(config.STDCELL / "CDL" / "LVS" / f"asap7sc7p5t_28_{vt}.cdl")
    suffix = f"_ASAP7_75t_{vt}"
    differ, order_differs, missing = set(), set(), set()
    for cell in ly.top_cells():
        name = cell.name.removesuffix(suffix)
        if cell.name not in cdl:
            missing.add(name)
            continue
        ref = lvs.reference(cell.name, *cdl[cell.name])
        got = lvs.extract(ly, cell, ("VDD", "VSS"))
        if not lvs.compare(got, ref).match:
            (order_differs if lvs.compare(got, ref, pins=False).match else differ).add(name)
    assert missing == NO_NETLIST
    assert differ == SERIES_ORDER_DIFFERS
    assert order_differs == INPUT_ORDER_DIFFERS


@needs_pdk
@needs_klayout
def test_drc_on_abutted_standard_cells(tmp_path):
    """The whole library, in lines of three rows: each cell between two mirror images of itself."""
    src = library("R")
    boundary = src.layer(*tech.LAYERS["boundary"])
    tap = src.cell("TAPCELL_ASAP7_75t_R")
    cells = [c for c in src.top_cells() if c.name != tap.name]
    ly = geom.new_layout()
    top = ly.create_cell("rows")
    sites, per_line, line_pitch = [], 24, 1890  # more than 1 um between lines, where the deck looks for gates
    for line in range(0, len(cells), per_line):
        x, y = 0, geom.dbu(line_pitch * (line // per_line))
        for cell in [tap, *cells[line:line + per_line], tap]:
            copy = ly.cell(cell.name)
            if copy is None:
                copy = ly.create_cell(cell.name)
                copy.copy_tree(cell)
            for mirrored, dy in ((True, 0), (False, 0), (True, geom.dbu(540))):
                top.insert(kdb.CellInstArray(copy.cell_index(), kdb.Trans(0, mirrored, x, y + dy)))
            box = cell.bbox(boundary).moved(x, y) * (ly.dbu * 1000)
            sites.append((cell.name.removesuffix("_ASAP7_75t_R"), box.enlarged(0, 280)))
            x += cell.bbox(boundary).right
    failing = {}
    for m in drc.run(geom.write_gds(ly, top, tmp_path / "rows.gds")):
        middle = kdb.DBox(*m.bbox).center()
        failing.setdefault(m.rule, set()).update(name for name, box in sites if box.contains(middle))
    assert failing == {"SDT.ACTIVE.AUX.2": SDT_PAST_ACTIVE}
