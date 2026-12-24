"""Draw a cell to PNG."""
from pathlib import Path

import klayout.lay as lay

from . import tech

# bottom to top: layer, colour, klayout stipple index (0 solid, 1 hollow)
_STYLE = [
    ("well", 0xC9B458, 1), ("active", 0x3F9F50, 5), ("fin", 0x7D8A99, 3), ("gate", 0xD6453F, 5),
    ("gcut", 0x2A2F35, 9), ("lisd", 0xE3921C, 4), ("lig", 0xC4479C, 4), ("m1", 0x3A66D4, 6),
    ("m2", 0x8A5BD6, 10), ("v0", 0x20262C, 0), ("v1", 0x0B4D48, 0), ("v2", 0x20262C, 0),
    ("m3", 0x18A08A, 5), ("v3", 0x000000, 0), ("m4", 0xC2185B, 9), ("boundary", 0x000000, 1),
]


def png(gds: Path, out: Path, layers: list[str] | None = None, width: int = 900,
        height: int = 1500) -> Path:
    view = lay.LayoutView()
    view.set_config("background-color", "#ffffff")
    view.set_config("grid-visible", "false")
    view.set_config("text-visible", "true")
    view.load_layout(str(gds), False)
    view.clear_layers()
    for name, colour, stipple in _STYLE:
        if layers and name not in layers:
            continue
        props = lay.LayerProperties()
        props.source = "{}/{}".format(*tech.LAYERS[name])
        props.fill_color = props.frame_color = colour
        props.dither_pattern = stipple
        props.width = 2 if name == "boundary" else 1
        view.insert_layer(view.end_layers(), props)
    view.max_hier()
    view.zoom_fit()
    out.parent.mkdir(parents=True, exist_ok=True)
    view.save_image(str(out), width, height)
    return out
