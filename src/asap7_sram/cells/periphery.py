"""Blocks of circuits next to the array, and the contract that lets them abut.

A block is one kind of circuit from circuits.py, repeated along an array edge on the array's pitch and
finished with whatever end cells it needs. On its own it passes every DRC rule, outline included, and
four-terminal LVS. tests/test_blocks.py checks that for every block in cells.BLOCKS.

Frames, in nm. The first row or column starts at 0, the same as in the bitcell, and odd ones are mirrored.
  * Row blocks sit below the array: rows step along x every 108. The block covers y = 0 .. DEPTH and its
    top edge faces the array.
  * Column blocks sit to the right of the array: columns step along y every 216. The block covers
    x = 0 .. DEPTH and its left edge faces the array.
  * Along the array edge a block may extend up to END past its first and last unit, which is where the
    array has its dummy and end cells. That is the place for end cells and taps.
  * DEPTH is a multiple of 54 for column blocks, with gates centred on 27 + 54 k, and a multiple of 27 for
    row blocks, with fins centred on 27 k. Both match the array's grids.

Column blocks in order from the array: precharge, write_mux, read_mux, sense_amp, and write_driver or
masked_write_driver.
  * M2 supply rails cross every block from edge to edge, 18 wide: VSS at y = 216 k, VDD at 108 + 216 k.
  * Bitlines enter precharge on M2 at the bitcell's positions, 54 and 162. It moves them to BL_TRACKS, 18 nm
    closer to VSS, where they stay until they end in read_mux, the last block that needs them.
  * MUX = 4 columns make a bit, 864 tall. Within a bit, RDL (378) and RDLB (486) go from read_mux to
    sense_amp on M2, on the tracks that BL1 and BL2 leave free. WDL (396) and WDLB (492) go from
    write_driver to write_mux on M4, 24 wide. Both blocks have a V3 landing there, and the macro draws
    the M4 between them. No other block may use M4 there.
  * Minimum-width M4 must be on tracks 48 apart (M4.AUX.2). Ours are at 12 + 48 k, which holds as long as
    column 0 is at a multiple of 48.
  * Control lines run the full length of the block along y, so that they can be driven from one end. They are
    entered on 18 nm wide M1, and most of their length is a wide M3 line.

Row blocks: the wordline leaves at the top edge on M1, 18 wide, centred on x = 54 like in the bitcell.

At the edges that face another block (x for column blocks, y for row blocks):
  * Column blocks have a dummy gate centred 27 from the edge, and active stays 46 away from the edge.
  * Row blocks have a gate cut centred on the edge, 17 tall, which coincides with the neighbour's.
  * WELL reaches the edge either as in the bitcell (54 .. 162 of each column), over the full length of
    the edge, or not at all.
  * Metal and contacts that do not connect to the neighbour stay half their spacing rule from the edge.
  * Nothing is drawn on sramdrc or sramvt. Transistors are rvt, which has no marker layer.
"""
import klayout.db as kdb

from ..circuits import MUX, Circuit
from ..verify.lvs import Mos

END = 270
BIT = MUX * 216
BL_ENTRY = {"BL": 54, "BLB": 162}  # M2, y within a column, as in the bitcell
BL_TRACKS = {"BL": 36, "BLB": 180}  # the same from the right edge of precharge on
READ_TRACKS = {"RDL": 378, "RDLB": 486}  # M2, y within a bit
WRITE_TRACKS = {"WDL": 396, "WDLB": 492}  # M4, y within a bit


class Block:
    NAME: str
    CIRCUIT: Circuit
    SIDE: str  # "row" or "column"
    PER: int = 1  # rows or columns served by one copy of the circuit
    GROUP: int = MUX  # rows or columns must be a multiple of this
    DEPTH: float  # size of the block away from the array

    @classmethod
    def build(cls, layout: kdb.Layout, units: int) -> kdb.Cell:
        """Finished block for `units` rows or columns, with a label from `nets` on every pin."""
        raise NotImplementedError

    @classmethod
    def nets(cls, i: int) -> dict[str, str]:
        """Net in the block for each pin of the i-th copy of the circuit."""
        raise NotImplementedError


def reference_devices(block: type[Block], units: int) -> tuple[list[Mos], list[str]]:
    """Intended netlist of a block as (devices, pins), for LVS."""
    devices, pins = [], {}
    for i in range(units // block.PER):
        names = {"VDD": "VDD", "VSS": "VSS", **block.nets(i)}
        if missing := set(block.CIRCUIT.pins) - set(names):
            raise ValueError(f"{block.NAME}: nets() leaves out {sorted(missing)}")
        pins.update((names[p], None) for p in block.CIRCUIT.pins)
        for m in block.CIRCUIT.devices:
            d, g, s = (names.get(n, f"{n}_{i}") for n in (m.d, m.g, m.s))
            devices.append(Mos(m.model, d, g, s, m.nfin))
    return devices, list(pins)


def edge_pins(block: type[Block], units: int) -> list[tuple[str, float, float, str]]:
    """Where the contract above wants the pins that face a neighbour, as (metal, x, y, net)."""
    out = []
    if block.SIDE == "row":
        return [("m1", 108 * i + 54, block.DEPTH - 1, block.nets(i)["WL"]) for i in range(units)]
    for x in (1, block.DEPTH - 1):
        out += [("m2", x, 216 * c, "VSS") for c in range(units + 1)]
        out += [("m2", x, 216 * c + 108, "VDD") for c in range(units)]
    names = [block.nets(i) for i in range(units // block.PER)]
    if block.NAME in ("precharge", "write_mux", "read_mux"):
        ends = [(1, BL_ENTRY if block.NAME == "precharge" else BL_TRACKS)]
        if block.NAME != "read_mux":
            ends.append((block.DEPTH - 1, BL_TRACKS))
        for c in range(units):
            for x, tracks in ends:
                out += [("m2", x, 216 * c + (216 - y if c % 2 else y), names[c][net]) for net, y in tracks.items()]
    for i in range(0, units, MUX):
        at = 216 * i
        if block.NAME in ("read_mux", "sense_amp"):
            x = 1 if block.NAME == "sense_amp" else block.DEPTH - 1
            out += [("m2", x, at + y, names[i // block.PER][n]) for n, y in READ_TRACKS.items()]
    return out

