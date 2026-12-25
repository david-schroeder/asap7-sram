"""The finished macro: clean, matching, and every kind of joint between data path, control logic, bit slices and
pins is checked. The damaged versions are copies of a macro with two bits only, which is faster."""
from collections import Counter
from dataclasses import replace

import pytest
from conftest import needs_klayout, needs_pdk, without

from asap7_sram import geom, macro_layout, views
from asap7_sram.cells import BITCELLS
from asap7_sram.control import Timing
from asap7_sram.macro_layout import logic, openroad
from asap7_sram.macro_layout.floorplan import ROW, TAP
from asap7_sram.verify import drc, lvs

pytestmark = [needs_pdk, pytest.mark.skipif(not openroad.available(), reason="openroad not on PATH")]

CELL = BITCELLS["111"]
TIMINGS = {"default": Timing(), "one gate more": Timing(sense=(*Timing().sense, "AND2x2"))}


def build(rows, cols, *args, **kwargs):
    ly = geom.new_layout()
    return ly, macro_layout.build(ly, CELL, rows, cols, *args, **kwargs)


@pytest.fixture(scope="module", params=TIMINGS)
def full(request):
    return build(16, 32, TIMINGS[request.param])


@pytest.fixture(scope="module")
def small():
    ly, built = build(16, 8)
    return ly, built, macro_layout.reference(built, CELL)


def markers(ly, cell, path):
    return drc.run(geom.write_gds(ly, cell, path / "x.gds"))


@needs_klayout
def test_macro_is_drc_clean(full, tmp_path):
    ly, built = full
    found = markers(ly, built.cell, tmp_path)
    assert not found, drc.summary(found)


def test_macro_matches(full):
    ly, built = full
    res = lvs.check(ly, built.cell, *macro_layout.reference(built, CELL))
    assert res.match, res.log[:20]


def test_views_accept_the_layout(full, tmp_path):
    ly, built = full
    m = macro_layout.description(built)
    views.check(m)
    assert (m.words, m.bits, m.made_up) == (64, 8, "all timing and power")
    assert all(p.name.startswith("MADE_UP_") for p in views.write(m, ly, built.cell, tmp_path))


def test_every_wire_is_measured(full):
    _, built = full
    wires = built.wires()
    assert wires.keys() == logic.connect(built.parts).keys()
    assert all(sum(length.values()) > 0 for length in wires.values())


def test_timing_reaches_the_layout():
    gates = {name: Counter(g.cell for p in logic.parts(16, 8, t) for g in p.netlist.gates)
             for name, t in TIMINGS.items()}
    assert gates["one gate more"] - gates["default"] == {"AND2x2": 1}


def test_same_input_gives_the_same_file(small, tmp_path, monkeypatch):
    """Also with another number of threads for the router. The placer always has one: in the nearly full rows of the
    next test it found room for all cells with 8 threads, and not with one."""
    monkeypatch.setattr(openroad, "THREADS", 1)
    files = [geom.write_gds(ly, built.cell, tmp_path / name).read_bytes()
             for name, (ly, built) in {"a.gds": small[:2], "b.gds": build(16, 8)}.items()]
    assert files[0] == files[1]


@pytest.mark.parametrize("error,timing", [("DPL-0036", Timing(sense=("AND2x2",) * 5, hold=("HB1xp67",) * 2)),
                                          ("GPL-0301", Timing(sense=("AND2x2",) * 7))])
def test_nearly_full_rows_get_one_more(error, timing, tmp_path, monkeypatch):
    """Placement fails with either error when the control logic has just enough room by its width."""
    monkeypatch.setattr(macro_layout, "FILL", 1.0)
    monkeypatch.setattr(macro_layout, "ATTEMPTS", ((1.0, 1),))
    seen, place = [], openroad.place

    def watched(*args):
        try:
            return place(*args)
        except openroad.NoRoom as e:
            seen.append(str(e))
            raise

    monkeypatch.setattr(openroad, "place", watched)
    _, built = build(16, 32, timing, folder=tmp_path)
    assert len(seen) == 1 and error in seen[0]
    assert sum(r.x0 == 0 for r in built.plan.cell_rows) == 4


@needs_klayout
def test_cell_that_breaks_a_rule_is_noticed(small, tmp_path):
    """BUFx2 does, see tests/test_pdk_baseline.py."""
    assert not markers(*without(small[0], small[1].cell, "m1"), tmp_path)
    ly, built = build(16, 8, Timing(amplify=("AND2x2", "BUFx2")))
    assert {m.rule for m in markers(ly, built.cell, tmp_path)} == {"SDT.ACTIVE.AUX.2"}


def test_undamaged_copy_matches(small):
    ly, built, ref = small
    assert lvs.check(*without(ly, built.cell, "m1"), *ref).match


@pytest.mark.parametrize("net", ["XA0", "XB3", "WY2", "YB1", "SPCB", "RDL0", "RDLB1", "D1"])
def test_line_cut_at_the_edge_of_the_data_path_fails_lvs(small, net):
    """Control logic to data path, and from SAE on bit slices to data path."""
    ly, built, ref = small
    metal, (x0, y0, x1, y1) = built.joints[net]
    # inside the data path, just before its line ends
    cut = (x0 - 30, y0, x0 - 10, y1) if metal == "m2" else (x0, y1 + 10, x1, y1 + 30)
    assert not lvs.check(*without(ly, built.cell, metal, cut), *ref).match


@pytest.mark.parametrize("net", ["PCHB", "SAE"])
@pytest.mark.parametrize("layer", ["m3", "v1", "v2"])
def test_open_wide_line_fails_lvs(small, net, layer):
    """The lines that go down to their driver on wide M3, without that or without the vias to the driver."""
    ly, built, ref = small
    rects = [r for name, r in built.routes[net].shapes if name == layer]
    assert not lvs.check(*without(ly, built.cell, layer, *rects), *ref).match


@pytest.fixture(scope="module")
def tall():
    """128 rows, which have XA on M4 and decode XB in two steps."""
    ly, built = build(128, 8)
    return ly, built, macro_layout.reference(built, CELL)


@needs_klayout
def test_128_rows_are_clean_and_match(tall, tmp_path):
    ly, built, ref = tall
    res = lvs.check(*without(ly, built.cell, "m4"), *ref)
    assert res.match, res.log[:20]
    found = markers(ly, built.cell, tmp_path)
    assert not found, drc.summary(found)
    views.write(macro_layout.description(built), ly, built.cell, tmp_path)  # nothing may leave the outline


@pytest.mark.parametrize("net", ["XA0", "XA7", "XB15"])
def test_line_of_128_rows_cut_at_the_edge_fails_lvs(tall, net):
    ly, built, ref = tall
    metal, (x0, y0, _, y1) = built.joints[net]
    assert metal == ("m4" if net < "XB" else "m2")
    assert not lvs.check(*without(ly, built.cell, metal, (x0 - 30, y0, x0 - 10, y1)), *ref).match


@pytest.mark.parametrize("net", ["clk", "addr_in[5]", "wd_in[0]", "rd_out[1]", "bit1_qn", "ctl_wlen"])
def test_open_wire_fails_lvs(small, net):
    """Control logic to bit slices, pins to cells, and wires inside a part."""
    ly, built, ref = small
    metal, (x0, y0, x1, y1) = max(((m, r) for m, r in built.routes[net].shapes if m in ("m2", "m3", "m4")),
                                  key=lambda s: max(s[1][2] - s[1][0], s[1][3] - s[1][1]))
    x, y = (x0 + x1) / 2, (y0 + y1) / 2
    cut = (x0, y - 10, x1, y + 10) if metal == "m3" else (x - 10, y0, x + 10, y1)
    assert not lvs.check(*without(ly, built.cell, metal, cut), *ref).match


@pytest.mark.parametrize("part,a,b", [(0, "WY0", "WY1"), (0, "SAE", "SPCB"), (0, "XA1", "XB1"), (1, "RDL0", "RDLB0"),
                                      (1, "clk", "D0"), (0, "ce_in", "we_in")])
def test_swapped_lines_fail_lvs(small, part, a, b):
    """The netlist has two lines swapped where they enter the control logic or a bit slice."""
    ly, built, (_, pins) = small
    p = built.parts[part]
    swap = {a: b, b: a}
    names = {pin: swap.get(p.net(pin), p.net(pin)) for pin in p.netlist.pins}
    parts = [replace(q, names=names) if q is p else q for q in built.parts]
    wrong, _ = macro_layout.reference(replace(built, parts=parts), CELL)
    assert not lvs.check(ly, built.cell, wrong, pins).match


@pytest.mark.parametrize("net", ["VDD", "VSS"])
def test_rail_without_its_strap_fails_lvs(small, net):
    """One supply rail beside the column blocks loses its vias. The wells still join it to the others."""
    ly, built, ref = small
    row = built.plan.cell_rows[-2]
    y = dict(row.rails())[net]
    assert not lvs.check(*without(ly, built.cell, "v1", (row.x1 - TAP, y - 9, row.x1, y + 9)), *ref).match


@needs_klayout
@pytest.mark.parametrize("which", ["beside the column blocks", "one well"])
def test_missing_taps_are_found(small, which, tmp_path):
    ly, built, ref = small
    rows = [r for r in built.plan.cell_rows if r.x0 == built.plan.right]
    if which == "one well":  # shared by two rows with VDD in between
        rows = next([a, b] for a, b in zip(rows, rows[1:]) if not a.flipped and b.flipped)
    copy = without(ly, built.cell, "active", *((r.x0, r.y, r.x0 + TAP, r.y + ROW) for r in rows))
    assert not lvs.check(*copy, *ref).match
    assert not markers(*without(ly, built.cell, "active"), tmp_path)
    assert "ACTIVE.LUP.1" in {m.rule for m in markers(*copy, tmp_path)}


@pytest.mark.parametrize("rows,cols", [(12, 32), (256, 32), (16, 6)])
def test_impossible_sizes_are_rejected(rows, cols):
    with pytest.raises(ValueError):
        build(rows, cols)
