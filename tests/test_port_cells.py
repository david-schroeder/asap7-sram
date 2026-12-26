"""Bitcells with several ports. test_bitcell.py and test_array.py check that they are clean and match, for every cell in
BITCELLS. Here each one is damaged on purpose, to show that the checks would notice. The undamaged copy goes
through the same steps in the same test."""
import pytest
from conftest import needs_klayout, needs_sim, without

from asap7_sram import array, geom, macro
from asap7_sram.cells import BITCELLS, Bitcell1R1W, Bitcell2R1W, Bitcell2R2W
from asap7_sram.cells.bitcell import reference_devices
from asap7_sram.ports import SINGLE, CellType, Port
from asap7_sram.sim import margins, port_margins
from asap7_sram.verify import drc, lvs

ROWS, COLS = 4, 2  # and one dummy row and column on each side


def finished(bitcell):
    ly = geom.new_layout()
    return ly, array.array(ly, bitcell, ROWS, COLS)


def matches(ly, top, bitcell):
    return lvs.check(ly, top, *reference_devices(bitcell, ROWS, COLS, 1, 1)).match


def first_cell(bitcell, *rects):
    """The rectangles, given in a cell as it is drawn, for the cell in row 1 and column 1. Behind the dummies that is
    the first one which is not mirrored."""
    dx, dy = bitcell.ROW_END + 2 * bitcell.WIDTH, bitcell.COL_END + 2 * bitcell.HEIGHT
    return [(x0 + dx, y0 + dy, x1 + dx, y1 + dy) for x0, y0, x1, y1 in rects]


@pytest.mark.parametrize("bitcell,layer,rects", [
    (Bitcell1R1W, "gcut", [(0, 229, 54, 246)]),
    (Bitcell1R1W, "gate", [(71, 225, 91, 250)]),
    (Bitcell1R1W, "lvt", [(0, 240, 108, 297)]),
    (Bitcell1R1W, "v1", [(-9, 247, 9, 265)]),
    (Bitcell1R1W, "v0", [(29, 207, 47, 225)]),
    (Bitcell1R1W, "v2", [(63, 288, 81, 306)]),
    (Bitcell2R1W, "gcut", [(0, 310, 54, 327)]),
    (Bitcell2R1W, "gate", [(71, 305, 91, 325)]),
    (Bitcell2R1W, "lvt", [(0, 310, 108, 378)]),
    (Bitcell2R1W, "v1", [(-9, 328, 9, 346)]),
    (Bitcell2R1W, "m1", [(63, 240, 81, 260)]),
    (Bitcell2R2W, "gcut", [(0, 234.5, 54, 251.5)]),
    (Bitcell2R2W, "gcut", [(54, 126.5, 162, 143.5)]),
    (Bitcell2R2W, "lig", [(95, 60, 120, 80)]),
    (Bitcell2R2W, "lig", [(95, 176, 120, 197)]),
    (Bitcell2R2W, "v0", [(41, 42, 59, 60)]),
    (Bitcell2R2W, "v0", [(45, 215.5, 63, 233.5)]),
    (Bitcell2R2W, "lvt", [(0, 243, 216, 297)]),
    (Bitcell2R2W, "v2", [(-9, 252, 9, 270)]),
    (Bitcell2R2W, "v2", [(99, 102.5, 117, 120.5)]),
    (Bitcell2R2W, "m3", [(207, 241, 225, 251)]),  # between the vias to M2 and M4
], ids=["1r1w: wordlines shorted", "1r1w: stack cut off from Q", "1r1w: wrong threshold", "1r1w: no read bitline",
        "1r1w: one pass gate not driven", "1r1w: no read wordline", "2r1w: read wordlines shorted",
        "2r1w: second stack cut off from Q", "2r1w: wrong threshold in one stack", "2r1w: no second read bitline",
        "2r1w: write wordline cut", "2r2w: wordlines shorted", "2r2w: Q shorted to QB",
        "2r2w: no bar of QB", "2r2w: no bar of Q", "2r2w: Q in two halves", "2r2w: QB in two halves",
        "2r2w: wrong threshold", "2r2w: no read bitline", "2r2w: no VDD", "2r2w: landing cut in two"])
def test_broken_array_fails_lvs(bitcell, layer, rects):
    ly, top = finished(bitcell)
    assert matches(*without(ly, top, layer), bitcell)
    assert not matches(*without(ly, top, layer, *first_cell(bitcell, *rects)), bitcell)


@pytest.mark.parametrize("bitcell", [Bitcell1R1W, Bitcell2R1W, Bitcell2R2W])
def test_dummy_bitlines_have_to_be_tied(bitcell):
    """The ties sit in the row ends of the first column, which is a dummy."""
    ly, top = finished(bitcell)
    right, y = 2 * bitcell.ROW_END + (ROWS + 2) * bitcell.WIDTH, bitcell.COL_END
    ties = [(99, y + 20, 117, y + 50), (right - 117, y + 20, right - 99, y + 50)]  # V1 of the lowest bitline
    assert matches(*without(ly, top, "v1"), bitcell)
    assert not matches(*without(ly, top, "v1", *ties), bitcell)


@pytest.mark.parametrize("bitcell,layer,rects,rule", [
    (Bitcell1R1W, "gcut", [(0, 229, 54, 232)], "GCUT.W.1"),
    (Bitcell1R1W, "lig", [(22, 208, 30, 224)], "V0.LIG.A.1"),
    (Bitcell1R1W, "m3", [(9, 100, 32, 200)], "M3.W.1"),
    (Bitcell1R1W, "lvt", [(0, 237, 108, 250)], "SRAM.LVT.ACTIVE.EN.3-4"),
    (Bitcell2R1W, "m1", [(27, 312, 45, 321)], "M1.S.2"),
    (Bitcell2R1W, "gcut", [(0, 310, 54, 313)], "GCUT.W.1"),
    (Bitcell2R2W, "lig", [(76, 60, 80, 80)], "SRAM.LIG.GATE.OV.2"),
    (Bitcell2R2W, "lisd", [(46, 100, 55, 185.5)], "LISD.W.1"),
    (Bitcell2R2W, "m2", [(-20, 252, -13, 270), (13, 252, 20, 270)], "M2.A.1"),
    (Bitcell2R2W, "m4", [(50, -100, 70, 300)], "M4.S.2"),
])
@needs_klayout
def test_broken_array_fails_drc(bitcell, layer, rects, rule, tmp_path):
    ly, top = finished(bitcell)
    rules = {name: {m.rule for m in drc.run(geom.write_gds(*without(ly, top, layer, *cuts), tmp_path / f"{name}.gds"))}
             for name, cuts in (("whole", []), ("broken", first_cell(bitcell, *rects)))}
    assert rules["whole"] == set()
    assert rule in rules["broken"]


@pytest.mark.parametrize("start", [0, 54, 100, 1000])
@pytest.mark.parametrize("name", BITCELLS)
def test_m4_tracks_fit_over_every_column(name, start):
    """The tracks do not repeat with the columns, so all of them are looked at until they do."""
    cell, taken = BITCELLS[name], []
    for col in range(64):
        low = start + col * cell.HEIGHT
        tracks = array.m4_tracks(cell, col, start)
        globals_ = {f"{p.name}GL" for p in cell.TYPE.ports if p.kind == "r"}
        assert set(tracks) == set(cell.LANDINGS) | globals_ | ({"VDD"} if cell.VDD_M3 else set())
        for net, (_, a, b) in cell.LANDINGS.items():
            y = tracks[net] - low if col % 2 == 0 else low + cell.HEIGHT - tracks[net]
            assert a <= y <= b
        taken += tracks.values()
    assert len(set(taken)) == len(taken) and all(y % 48 == 12 for y in taken)


def test_dummy_read_bitlines_have_to_be_tied():
    ly, top = finished(Bitcell2R1W)
    right, y = 2 * Bitcell2R1W.ROW_END + (ROWS + 2) * Bitcell2R1W.WIDTH, Bitcell2R1W.COL_END
    ties = [(117, y + 228, 135, y + 244), (right - 135, y + 228, right - 117, y + 244)]  # M2 from VSS to the bitlines
    assert matches(*without(ly, top, "m2"), Bitcell2R1W)
    assert not matches(*without(ly, top, "m2", *ties), Bitcell2R1W)


@pytest.mark.parametrize("bitcell", [Bitcell1R1W, Bitcell2R1W, Bitcell2R2W])
def test_circuits_of_the_6t_cell_are_not_put_around_other_cells(bitcell):
    with pytest.raises(ValueError, match="no circuits"):
        macro.datapath(geom.new_layout(), bitcell, 16, 8)


def test_names_and_transistors_of_the_ports():
    cell = Bitcell2R2W.TYPE
    assert cell.wls == ("R0WL", "R1WL", "W0WL", "W1WL")
    assert cell.bls == ("R0BL", "R1BL", "W0BL", "W0BLB", "W1BL", "W1BLB")
    assert [len(c.TYPE.devices()) for c in (Bitcell1R1W, Bitcell2R1W, Bitcell2R2W)] == [8, 10, 12]
    assert (SINGLE.wls, SINGLE.bls, len(SINGLE.devices())) == (("WL",), ("BL", "BLB"), 6)
    low = CellType("x", (Port("R", "r", falls_on=0), Port("W", "w")))
    assert [m.g for m in low.devices() if m.s == "VSS"][-1] == "QB"
    with pytest.raises(ValueError):
        Port("R", "read")


@needs_sim
def test_margins_of_the_6t_cell_are_those_of_the_other_module():
    a, b = port_margins.analyse(SINGLE), margins.analyse((1, 1, 1))
    assert a.hold_snm == pytest.approx(b.hold_snm, abs=1)
    assert a.disturbed_snm[0] == pytest.approx(b.read_snm, abs=1)
    assert a.write_trip[0] == pytest.approx(b.write_trip, abs=3)


@needs_sim
@pytest.mark.parametrize("corner,vdd,celsius", [
    ("TT", 0.7, 27), ("SS", 0.7, 27), ("FF", 0.7, 27), ("SS", 0.63, 27), ("FF", 0.63, 100), ("FF", 0.77, 100)])
def test_margins_with_every_write_port_on(corner, vdd, celsius):
    """The 2R2W cell with both write wordlines on is nearly as stable as the 6T cell in a read, and still easy to
    write."""
    single = port_margins.analyse(SINGLE, corner, vdd, celsius)
    both = port_margins.analyse(Bitcell2R2W.TYPE, corner, vdd, celsius)
    assert both.hold_snm >= single.hold_snm - 1
    assert both.disturbed_snm[0] > both.disturbed_snm[1] > 0.9 * single.disturbed_snm[0]
    assert None not in both.write_trip and min(both.write_trip) > 110


@needs_sim
def test_margins_notice_pull_downs_that_are_too_weak():
    ports = Bitcell2R2W.TYPE.ports
    weak, strong = (port_margins.analyse(CellType("x", ports, pd=pd)).disturbed_snm[1] for pd in (1, 2))
    assert weak < strong - 15
