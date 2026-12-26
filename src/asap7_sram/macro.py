"""Array and the circuits around it, put together into one layout.

The first row and first column of the array start at (0, 0). The wordline drivers sit below the array and
the column blocks to its right, see cells/periphery.py. The corner below the column blocks is still empty;
the control logic goes there.
"""
import klayout.db as kdb

from . import tech
from .array import array
from .cells import Bitcell, load_block, periphery, wl_driver
from .cells.bitcell import reference_devices
from .circuits import MUX
from .geom import Canvas, dbu
from .ports import SINGLE

COLUMN_BLOCKS = ("precharge", "write_mux", "read_mux", "sense_amp", "write_driver")
_METALS = ("m1", "m2", "m3", "m4")


def predecode(rows: int) -> tuple[int, int]:
    """How many XA and XB lines select one of `rows` rows. Only XA carries the timing, so it gets few lines."""
    bits = rows.bit_length() - 1
    if rows != 1 << bits or not 4 <= rows <= 128:
        raise ValueError("rows must be a power of two from 4 to 128")
    a = min(8, 1 << (bits + 1) // 2)
    return a, rows // a


def column_blocks(masked: bool = False) -> tuple[str, ...]:
    """COLUMN_BLOCKS, or with the write driver that has a write mask."""
    return (*COLUMN_BLOCKS[:-1], "masked_write_driver") if masked else COLUMN_BLOCKS


def datapath(layout: kdb.Layout, bitcell: type[Bitcell], rows: int, cols: int, masked: bool = False) -> kdb.Cell:
    """Everything from the predecoded address and the control lines to the sense lines. It has rows * MUX
    words of cols / MUX bits. With `masked`, WM of a bit has to be high to write it."""
    if cols < MUX or cols % MUX:
        raise ValueError(f"columns must be a multiple of {MUX}")
    if bitcell.TYPE.ports != SINGLE.ports:
        raise ValueError(f"{bitcell.NAME} has ports of its own for reads, and there are no circuits for those yet")
    lines = predecode(rows)
    c = Canvas(layout, f"datapath_{rows}x{cols}{'_masked' if masked else ''}")

    def place(cell: kdb.Cell, x: float, y: float) -> None:
        trans = kdb.Trans(kdb.Vector(dbu(x), dbu(y)))
        c.cell.insert(kdb.CellInstArray(cell.cell_index(), trans))
        for metal in _METALS:  # LVS reads the labels of the top cell only
            li = layout.layer(tech.LAYERS[metal][0], tech.LABEL_DATATYPE)
            for s in cell.shapes(li).each(kdb.Shapes.STexts):
                if not s.text_string.startswith("RDL"):  # these get their label at the far end, below
                    c.cell.shapes(li).insert(s.text.transformed(trans))

    place(array(layout, bitcell, rows, cols, dummies=1),
          -bitcell.ROW_END - bitcell.WIDTH, -bitcell.COL_END - bitcell.HEIGHT)
    driver = wl_driver.driver(rows)
    place(driver.build(layout, rows, lines), 0, -bitcell.COL_END - bitcell.HEIGHT - driver.DEPTH)
    at = {}
    x = bitcell.WIDTH * (rows + 1) + bitcell.ROW_END
    for name in column_blocks(masked):
        at[name] = x
        place(load_block(name).build(layout, cols), x, 0)
        x += load_block(name).DEPTH

    mux, sense, end = load_block("write_mux"), load_block("sense_amp"), at[column_blocks(masked)[-1]]
    for bit in range(cols // MUX):
        y0 = periphery.BIT * bit
        for net, y in periphery.WRITE_TRACKS.items():
            c.rect("m4", at["write_mux"] + mux.LANDING[net], y0 + y - 12, end + 189, y0 + y + 12)
        for net, y in sense.OUTPUTS.items():  # past the write driver, to where the output latch will be
            c.rect("m2", end - 30, y0 + y - 9, x - 16, y0 + y + 9)
            c.label("m2", x - 20, y0 + y, f"{net}{bit}")
    return c.cell


def reference(bitcell: type[Bitcell], rows: int, cols: int, masked: bool = False) -> tuple[list, list[str]]:
    """Intended netlist of the data path as (devices, pins), for LVS. Bitlines and wordlines are listed as
    pins too, so that each has to be the net with that name."""
    devices, pins = reference_devices(bitcell, rows, cols, 1, 1)
    driver, lines = wl_driver.driver(rows), predecode(rows)

    class Decoder(driver):
        @classmethod
        def nets(cls, i):
            return driver.nets(i, lines)

    for block, units in ((Decoder, rows), *((load_block(n), cols) for n in column_blocks(masked))):
        # every block numbers its internal nets from 0
        more, names = periphery.reference_devices(block, units)
        own = {n for m in more for n in (m.d, m.g, m.s)} - set(names)
        rename = {n: f"{block.NAME}_{n}" for n in own}
        devices += [type(m)(m.model, *(rename.get(n, n) for n in (m.d, m.g, m.s)), m.nfin) for m in more]
        pins += names
    return devices, list(dict.fromkeys(pins))
