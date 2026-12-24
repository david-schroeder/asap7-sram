"""Run our checks on the PDK's own standard cells, which should pass."""
import klayout.db as kdb
import pytest
from conftest import needs_klayout, needs_pdk

from asap7_sram import config, geom, tech
from asap7_sram.verify import drc, lvs

# The PDK's layout and netlist put the transistors of a series stack in a different order.
# Same logic, but a different circuit, so LVS rightly objects.
SERIES_ORDER_DIFFERS = {"SDFLx1", "SDFLx2", "SDFLx3", "OAI221xp5", "AOI211xp5", "A2O1A1O1Ixp25", "OAI21x1"}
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
    differ, missing = set(), set()
    for cell in ly.top_cells():
        name = cell.name.removesuffix(suffix)
        if cell.name not in cdl:
            missing.add(name)
            continue
        ref = lvs.reference(cell.name, *cdl[cell.name])
        if not lvs.compare(lvs.extract(ly, cell, ("VDD", "VSS")), ref).match:
            differ.add(name)
    assert missing == NO_NETLIST
    assert differ == SERIES_ORDER_DIFFERS


@needs_pdk
@needs_klayout
def test_drc_on_abutted_standard_cells(tmp_path):
    src = library("R")
    ly = geom.new_layout()
    top = ly.create_cell("rows")
    boundary = src.layer(*tech.LAYERS["boundary"])
    for row in range(4):
        x = 0
        for name in ("TAPCELL", "INVx1", "NAND2xp5", "NOR2xp33", "DFFHQNx1", "BUFx4", "TAPCELL"):
            cell = src.cell(f"{name}_ASAP7_75t_R")
            copy = ly.cell(cell.name)
            if copy is None:
                copy = ly.create_cell(cell.name)
                copy.copy_tree(cell)
            y = geom.dbu(270 * (row + row % 2))
            top.insert(kdb.CellInstArray(copy.cell_index(), kdb.Trans(0, bool(row % 2), x, y)))
            x += cell.bbox(boundary).right
    markers = drc.run(geom.write_gds(ly, top, tmp_path / "rows.gds"))
    # Two rules of the deck misfire on known-good cells.
    assert {m.rule for m in markers} <= {"LIG.S.4-5", "V1.S.4"}, drc.summary(markers)
