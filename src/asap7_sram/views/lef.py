"""LEF abstract of a macro: outline, pins and obstructions.

M1 to M4 are blocked over the whole macro, as in FakeRAM. Most of M4 is empty, but a wire of the router there
would couple into bitlines and wordlines, and the timing in the Liberty file does not know about it. The
blocks run over the pins too; OpenROAD still reaches those. With the pins cut out it finds end-of-line
violations between a pin and the block next to it."""
import klayout.db as kdb

from .. import tech
from ..geom import dbu
from . import SUPPLIES, Macro, check

_LAYERS = ("m1", "m2", "m3", "m4")
_ABOVE = ("v4", "m5")  # the power grid and the router use these over the macro


def text(macro: Macro, layout: kdb.Layout, cell: kdb.Cell) -> str:
    """LEF of the macro. The layout must have the outline and, under every pin, metal with the pin's name on
    it as a label. LVS checks the nets by the same labels."""
    check(macro)
    metal = {m: _shapes(layout, cell, m) for m in (*_LAYERS, *_ABOVE)}
    _check_layout(macro, layout, cell, metal)

    lines = [f"# {line}" for line in macro.header()]
    lines += ["VERSION 5.7 ;", 'BUSBITCHARS "[]" ;', "PROPERTYDEFINITIONS",
              *(f"  MACRO {p} INTEGER ;" for p in ("width", "depth", "banks")), "END PROPERTYDEFINITIONS",
              f"MACRO {macro.name}", f"  PROPERTY width {macro.bits} ;", f"  PROPERTY depth {macro.words} ;",
              "  PROPERTY banks 1 ;", f"  FOREIGN {macro.name} 0 0 ;",
              # FakeRAM also allows R90. Here gates have to stay vertical and M4 horizontal.
              "  SYMMETRY X Y ;",
              f"  SIZE {_um(macro.width)} BY {_um(macro.height)} ;", "  CLASS BLOCK ;"]
    shapes = {p.name: p.shapes for p in macro.pins}
    for name in macro.pin_names():
        supply = SUPPLIES.get(name)
        signal = next((name.removeprefix(p) for p in macro.prefixes if name.startswith(p)), name).split("[")[0]
        direction = "INOUT" if supply else macro.signals[signal][1].upper()
        lines += [f"  PIN {name}", f"    DIRECTION {direction} ;",
                  f"    USE {supply or ('CLOCK' if signal == 'clk' else 'SIGNAL')} ;"]
        lines += [] if supply else ["    SHAPE ABUTMENT ;"]
        lines += ["    PORT", "      LAYER M4 ;", *(f"      RECT {_rect(r)} ;" for r in shapes[name]),
                  "    END", f"  END {name}"]
    lines.append("  OBS")
    everything = _rect((0, 0, macro.width, macro.height))
    lines += [line for layer in _LAYERS for line in (f"    LAYER {layer.upper()} ;", f"    RECT {everything} ;")]
    lines += ["  END", f"END {macro.name}", "", "END LIBRARY", ""]
    return "\n".join(lines)


def _um(nm: float) -> str:
    return f"{nm / 1000:.3f}"


def _rect(r: tuple[float, float, float, float]) -> str:
    return " ".join(_um(v) for v in r)


def _region(rects) -> kdb.Region:
    return kdb.Region([kdb.Box(*map(dbu, r)) for r in rects]).merged()


def _shapes(layout: kdb.Layout, cell: kdb.Cell, layer: str) -> kdb.Region:
    li = layout.find_layer(*tech.LAYERS[layer])
    return kdb.Region() if li is None else kdb.Region(cell.begin_shapes_rec(li)).merged()


def _check_layout(macro: Macro, layout: kdb.Layout, cell: kdb.Cell, metal: dict[str, kdb.Region]) -> None:
    if layout.dbu != tech.DBU:
        raise ValueError(f"the layout has a database unit of {layout.dbu} um instead of {tech.DBU}")
    bad = []
    if cell.name != macro.name:
        bad.append(f"the cell is called {cell.name}, and ORFS looks for {macro.name} in the GDS")
    outline = kdb.Box(0, 0, dbu(macro.width), dbu(macro.height))
    drawn = _shapes(layout, cell, "boundary").bbox()
    if drawn != outline:
        bad.append(f"the boundary layer spans ({drawn}) and not ({outline}), in units of {tech.DBU} um")
    for layer, region in metal.items():
        if layer in _ABOVE and not region.is_empty():
            bad.append(f"{layer.upper()} is used, but the power grid runs over the macro there")
        if not (region - kdb.Region(outline)).is_empty():
            bad.append(f"{layer.upper()} leaves the outline")
    labels = {}  # (net, position)
    li = layout.find_layer(tech.LAYERS["m4"][0], tech.LABEL_DATATYPE)
    for s in cell.shapes(li).each(kdb.Shapes.STexts) if li is not None else ():
        labels.setdefault(s.text_string, []).append(s.text_pos)
    names = {p.name for p in macro.pins}
    for pin in macro.pins:
        area = _region(pin.shapes)
        if not (area - metal["m4"]).is_empty():
            bad.append(f"there is no M4 under all of {pin.name}")
        # the whole wire, because a label may sit next to the part that is offered as a pin
        wire = metal["m4"].interacting(area)
        here = {n for n in names for at in labels.get(n, ()) if _on(wire, at)}
        if pin.name not in here:
            bad.append(f"no M4 label {pin.name} on that pin")
        bad += [f"the M4 of {pin.name} carries the label {n}" for n in sorted(here - {pin.name})]
    if bad:
        raise ValueError(f"{macro.name}: " + "; ".join(bad))


def _on(region: kdb.Region, at: kdb.Point | kdb.Vector) -> bool:
    return not (region & kdb.Region(kdb.Box(at.x - 1, at.y - 1, at.x + 1, at.y + 1))).is_empty()
