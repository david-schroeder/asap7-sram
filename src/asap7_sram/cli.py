"""asram: build and check SRAM layouts."""
import argparse
import sys
from concurrent.futures import ThreadPoolExecutor

from . import array, characterized, config, geom, macro, macro_layout, pex, render, tech, views
from .cells import BITCELLS, BLOCKS, load_block, periphery
from .cells.bitcell import reference_devices
from .circuits import MUX
from .macro_layout import assembly, copies
from .pex import spice
from .sim import margins, models, path
from .verify import drc, lvs

# A bare tile has no well taps; `asram array` does, and must pass every rule.
PENDING_RULES = {"ACTIVE.LUP.1"}


def _check(gds, layout, top, devices, pins) -> int:
    """DRC and LVS of a finished layout, side by side: DRC runs in a klayout process of its own."""
    with ThreadPoolExecutor(1) as pool:
        pending = pool.submit(drc.run, gds)
        res = lvs.check(layout, top, devices, pins)
        markers = pending.result()
    print(f"DRC, outline included: {drc.summary(markers)}")
    print(f"LVS, wells and substrate included: {'match' if res.match else 'MISMATCH'}")
    for line in res.log[:20]:
        print(f"  {line}")
    return int(bool(markers) or not res.match)


def cmd_bitcell(args) -> int:
    cell = BITCELLS[args.cell]
    ly = geom.new_layout()
    single = cell.build(ly)
    tile = array.tile(ly, cell, args.rows, args.cols)
    gds = geom.write_gds(ly, single, config.BUILD / f"{single.name}.gds")
    tile_gds = geom.write_gds(ly, tile, config.BUILD / f"{tile.name}.gds")
    print(f"{cell.NAME}: {cell.WIDTH} x {cell.HEIGHT} nm, {cell.WIDTH * cell.HEIGHT / 1e6:.4f} um2")
    print(f"  wrote {gds}\n  wrote {tile_gds}")

    markers = drc.run(tile_gds)
    inner = drc.interior(markers, cell.WIDTH * args.rows, cell.HEIGHT * args.cols, cell.WIDTH)
    bad = [m for m in inner if m.rule not in PENDING_RULES]
    print(f"DRC inside the {args.rows}x{args.cols} tile: {drc.summary(bad)}")
    print(f"  not counted: {len(markers) - len(inner)} markers on the unfinished outline, "
          f"{len(inner) - len(bad)} for missing well taps")

    res = lvs.compare(lvs.extract(ly, tile, ("VDD", "VSS")),
                      lvs.reference(tile.name, *reference_devices(cell, args.rows, args.cols)))
    print(f"LVS of the tile: {'match' if res.match else 'MISMATCH'}")
    for line in res.log[:20]:
        print(f"  {line}")
    return int(bool(bad) or not res.match)


def cmd_array(args) -> int:
    cell = BITCELLS[args.cell]
    ly = geom.new_layout()
    top = array.array(ly, cell, args.rows, args.cols, args.dummies)
    gds = geom.write_gds(ly, top, config.BUILD / f"{top.name}.gds")
    box = top.dbbox(ly.layer(*tech.LAYERS["boundary"]))
    bits = args.rows * args.cols
    share = bits * cell.WIDTH * cell.HEIGHT / 1e6 / box.area()
    print(f"{top.name}: {box.width():.3f} x {box.height():.3f} um, {bits} bits, "
          f"{share:.0%} of the area is used bitcells")
    print(f"  wrote {gds}")

    return _check(gds, ly, top, *reference_devices(cell, args.rows, args.cols, args.dummies, args.dummies))


def cmd_block(args) -> int:
    block = load_block(args.name)
    ly = geom.new_layout()
    top = block.build(ly, args.units)
    gds = geom.write_gds(ly, top, config.BUILD / f"{top.name}.gds")
    box = top.dbbox(ly.layer(*tech.LAYERS["boundary"]))
    print(f"{top.name}: {box.width():.3f} x {box.height():.3f} um\n  wrote {gds}")
    return _check(gds, ly, top, *periphery.reference_devices(block, args.units))


def cmd_datapath(args) -> int:
    cell = BITCELLS[args.cell]
    ly = geom.new_layout()
    top = macro.datapath(ly, cell, args.rows, args.cols, args.masked)
    gds = geom.write_gds(ly, top, config.BUILD / f"{top.name}.gds")
    box = top.dbbox(ly.layer(*tech.LAYERS["boundary"]))
    print(f"{top.name}: {box.width():.3f} x {box.height():.3f} um, {args.rows * args.cols} bits\n  wrote {gds}")
    return _check(gds, ly, top, *macro.reference(cell, args.rows, args.cols, args.masked))


def _build_macro(layout, args) -> macro_layout.MacroLayout | assembly.Assembly:
    if args.rows or args.cols:
        words, bits, split = (args.rows or 16) * MUX, (args.cols or 32) // MUX, (1, 1)
    else:
        words, bits = args.words, args.bits
        try:
            split = assembly.split(words, bits, args.mask)
        except ValueError as error:
            sys.exit(f"asram: {error}")
    number, count = split
    # a folder for each macro, so that several can be built at once
    folder = config.BUILD / "openroad" / views.name(words, bits, args.mask, not args.rvt)
    return assembly.build(layout, BITCELLS[args.cell], words, bits, folder=folder, lvt=not args.rvt, count=count,
                          number=number, mask=args.mask)


def cmd_macro(args) -> int:
    several = args.copies is not None or args.arrange
    if several:
        count = args.arrange[0] * args.arrange[1] if args.copies is None else args.copies
        try:
            copies.check(count, args.arrange)
        except ValueError as error:
            sys.exit(f"asram: {error}")
    ly = geom.new_layout()
    built = one = _build_macro(ly, args)
    kind = assembly
    if several:
        built, kind = copies.build(ly, one, count, args.arrange), copies
    gds = geom.write_gds(ly, built.cell, config.BUILD / f"{built.cell.name}.gds")
    print(f"{built.cell.name}: {built.width / 1000:.3f} x {built.height / 1000:.3f} um, "
          f"standard cells fill {built.fill:.0%} of their rows")
    print("  " + kind.summary(built))
    wires = macro_layout.write_wires(built, config.BUILD / f"{built.cell.name}_wires.json")
    try:
        described = characterized.views_of(one, ly)
        about = "timing and power are simulated, see characterized/"
    except characterized.Stale as stale:
        described = [macro_layout.description(one)]
        about = f"the views are not for use: {described[0].made_up} is made up, because {stale}"
    if several:
        described = [copies.describe(built, m) for m in described]
    print("\n".join(f"  wrote {p}" for p in [gds, wires, *views.write(described, ly, built.cell, config.BUILD)]))
    print(f"  {about}")
    return _check(gds, ly, built.cell, *kind.reference(built, BITCELLS[args.cell]))


def cmd_characterize(args) -> int:
    ly = geom.new_layout()
    built = _build_macro(ly, args)
    path = characterized.run(built, ly, lambda text: print(f"  {text}", flush=True))
    print(f"wrote {path}. `asram macro` uses it from now on")
    return 0


def cmd_margins(args) -> int:
    fins = BITCELLS[args.cell].FINS
    print(f"PU:PG:PD {fins}, {args.vdd} V, 27 C, no mismatch")
    for corner in models.CORNERS:
        m = margins.analyse(fins, corner, args.vdd)
        trip = "never" if m.write_trip is None else f"{m.write_trip:.0f} mV"
        print(f"  {corner}: hold SNM {m.hold_snm:.0f} mV, read SNM {m.read_snm:.0f} mV, "
              f"writes at BL = {trip}, read bump {m.read_bump:.0f} mV, "
              f"read current {m.read_current:.1f} uA")
    return 0


def _path_report(args, corner: str) -> tuple[bool, list[str]]:
    fins, size = BITCELLS[args.cell].FINS, (args.rows, args.cols, corner)
    needed = path.needed_split(corner, vdd=args.vdd)
    delay = path.sense_delay(*size, args.split, vdd=args.vdd, fins=fins)
    if delay is None:
        return False, [f"{corner}: the sense lines never get {args.split:g} mV apart"]
    reads = [path.read(*size, bit, delay, args.vdd, fins) for bit in (0, 1)]
    writes = [path.write(*size, bit, args.vdd, fins) for bit in (0, 1)]
    flips = [w.flip_time for w in writes]
    slowest = "never" if None in flips else f"after {max(flips):.0f} ps"
    return all(x.ok for x in reads + writes), [
        f"{corner}: wordline {reads[0].wl_delay:.0f} ps, {args.split:g} mV on the sense lines after {delay:.0f} ps "
        f"(the amplifier needs {needed} mV), cell flips {slowest}",
        f"    reads 0 and 1: {['FAIL', 'ok'][all(x.ok for x in reads)]}, "
        f"writes 0 and 1: {['FAIL', 'ok'][all(x.ok for x in writes)]}, "
        f"other cells on the row: {['LOST DATA', 'kept'][all(x.neighbours_kept for x in reads + writes)]}"]


def cmd_path(args) -> int:
    print(f"{args.rows} rows x {args.cols} columns, {args.vdd} V, 27 C, nominal extracted wires, "
          f"{1000 * path.OFFSET:.0f} mV assumed offset in the sense amplifier")
    models.osdi()
    with ThreadPoolExecutor(len(models.CORNERS)) as pool:
        results = list(pool.map(lambda c: _path_report(args, c), models.CORNERS))
    for _, lines in results:
        print("\n".join(f"  {line}" for line in lines))
    return int(not all(ok for ok, _ in results))


def cmd_extract(args) -> int:
    ly, cell = geom.new_layout(), BITCELLS[args.cell]
    if args.what == "bitcell":
        top = array.tile(ly, cell, 4, 4)
    elif args.what == "array":
        top = array.array(ly, cell, args.rows, args.cols)
    elif args.what == "datapath":
        top = macro.datapath(ly, cell, args.rows, args.cols)
    else:
        top = load_block(args.what).build(ly, args.cols)
    results = {level: pex.extract(ly, top, pex.process(level)) for level in pex.LEVELS}
    e = results["nominal"]
    print(f"{top.name}: {len(e.devices)} transistors, {len(e.resistors)} resistors, {len(e.caps)} capacitors")
    print(f"  {'net':10}{'fF (low, nominal, high)':>26}{'ohm, end to end':>26}   largest couplings, fF")
    for net in e.pins:
        c = " ".join(f"{x.total(net):7.3f}" for x in results.values())
        r = " ".join(f"{x.span(net):7.0f}" for x in results.values()) if net not in ("VDD", "VSS") else "-"
        most = sorted(e.couplings(net).items(), key=lambda kv: -kv[1])[:3]
        print(f"  {net:10}{c:>26}{r:>26}   {', '.join(f'{n} {v:.3f}' for n, v in most)}")
    out = config.BUILD / f"{top.name}.pex.sp"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(spice.subckt(e) + "\n")
    print(f"  wrote {out} with the nominal values")
    return 0


def cmd_fetch_models(args) -> int:
    print(models.fetch())
    print(models.osdi())
    return 0


def cmd_render(args) -> int:
    cell = BITCELLS[args.cell]
    gds = config.BUILD / f"{cell.NAME}.gds"
    if not gds.exists():
        ly = geom.new_layout()
        geom.write_gds(ly, cell.build(ly), gds)
    front = ["well", "active", "fin", "gate", "gcut", "lisd", "lig", "boundary"]
    metal = ["lisd", "lig", "v0", "m1", "v1", "m2", "boundary"]
    for suffix, layers in (("front", front), ("metal", metal)):
        print(render.png(gds, config.BUILD / f"{cell.NAME}_{suffix}.png", layers))
    return 0


def _columns_and_rows(text: str) -> tuple[int, int]:
    columns, x, rows = text.partition("x")
    if not (columns.isdecimal() and x and rows.isdecimal()):
        raise argparse.ArgumentTypeError(f"{text} has to be like 2x2")
    return int(columns), int(rows)


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="asram", description=__doc__)
    sub = ap.add_subparsers(required=True)
    for name, fn, text in (("bitcell", cmd_bitcell, "build a bitcell and a tile, then run DRC and LVS"),
                           ("array", cmd_array, "build a finished array, then run DRC and LVS"),
                           ("block", cmd_block, "build a block next to the array, then run DRC and LVS"),
                           ("datapath", cmd_datapath, "build an array with all its circuits, then run DRC and LVS"),
                           ("macro", cmd_macro, "build a macro with control logic and pins, then run DRC and LVS"),
                           ("characterize", cmd_characterize, "simulate timing and power of a macro (hours)"),
                           ("margins", cmd_margins, "simulate read and write margins"),
                           ("path", cmd_path, "simulate a read and a write through all circuits"),
                           ("extract", cmd_extract, "extract wire and contact resistance and capacitance"),
                           ("render", cmd_render, "draw a bitcell to PNG"),
                           ("fetch-models", cmd_fetch_models, "download and compile BSIM-CMG")):
        p = sub.add_parser(name, help=text)
        p.set_defaults(fn=fn)
        if fn is cmd_block:
            p.add_argument("name", choices=list(BLOCKS))
            p.add_argument("--units", type=int, default=8, help="rows or columns")
        elif fn is cmd_extract:
            p.add_argument("what", choices=["bitcell", "array", "datapath", *BLOCKS])
            p.add_argument("--cell", choices=sorted(BITCELLS), default="111")
            p.add_argument("--rows", type=int, default=16)
            p.add_argument("--cols", type=int, default=8, help="columns; rows for the wordline driver")
        elif fn is not cmd_fetch_models:
            p.add_argument("--cell", choices=sorted(BITCELLS), default="111")
        if fn in (cmd_bitcell, cmd_array):
            p.add_argument("--rows", type=int, default=8)
            p.add_argument("--cols", type=int, default=6)
        if fn is cmd_array:
            p.add_argument("--dummies", type=int, default=1, help="dummy rows and columns per side")
        if fn in (cmd_path, cmd_datapath):
            p.add_argument("--rows", type=int, default=16)
            p.add_argument("--cols", type=int, default=32)
        if fn is cmd_datapath:
            p.add_argument("--masked", action="store_true", help="with a write mask, one bit of it per bit of data")
        if fn in (cmd_macro, cmd_characterize):
            p.add_argument("--words", type=int, default=64)
            p.add_argument("--bits", type=int, default=8)
            p.add_argument("--rows", type=int, help="with this or --cols, one array of that size")
            p.add_argument("--cols", type=int)
            p.add_argument("--rvt", action="store_true",
                           help="no low threshold cells on the critical path, for less leakage")
            p.add_argument("--mask", type=int, metavar="BITS",
                           help="with a write mask that has one bit for every BITS bits of data")
        if fn is cmd_macro:
            p.add_argument("--copies", type=int, metavar="N",
                           help="so many independent copies next to each other in one macro, 2 to 16")
            p.add_argument("--arrange", type=_columns_and_rows, metavar="CxR",
                           help="the copies in C columns and R rows; by default as close to a square as possible")
        if fn is cmd_path:
            p.add_argument("--split", type=float, default=100, help="mV on the sense lines when SAE rises")
        if fn in (cmd_margins, cmd_path):
            p.add_argument("--vdd", type=float, default=0.7)
    return ap


def main(argv=None) -> int:
    args = parser().parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
