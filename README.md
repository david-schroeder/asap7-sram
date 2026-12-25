# asap7-sram

A generator for real SRAM layouts in the [ASAP7](https://github.com/The-OpenROAD-Project/asap7)
predictive 7 nm PDK, which ships SRAM transistors and SRAM design rules but no SRAM.

**Status:** a first complete macro exists, 64 words × 8 bits, with control logic, output latches and pins. Its layout
is clean and matches its netlist. The timing and power in its views come from simulations of the extracted layout, and
a small design with four of the macros goes through OpenROAD-flow-scripts (ORFS) from synthesis to final timing.
Nothing has been measured on silicon, and the PDK is a predictive one that nobody can manufacture.

| | |
|---|---|
| Bitcell | 6T, 1-1-1 fins, 108 × 216 nm (0.0233 µm²), drawn through M2 |
| Array | any even number of rows and columns, with dummy cells, edge cells, well taps and M3 supply straps |
| Example | 64 × 32 bits: 7.45 × 7.45 µm for the array alone, 9.56 × 8.86 µm with all circuits |
| Write mask | optional, one bit of it per bit of data; makes the circuits 54 nm wider |
| Macro | 64 words × 8 bits: 5.56 × 9.73 µm. Larger ones split each word over 1, 2, 4 or 8 arrays of up to 64 × 72 |
| Large macros | 256 × 23: 21.5 × 14.8 µm, 256 × 57: 21.5 × 33.6 µm, 256 × 120: 43.1 × 34.1 µm. DRC clean, and LVS matches |
@TIMING@
| The same for 256 words | 366 ps at TT, 420 ps at SS, 319 ps at FF for one array of 64 × 60, without the wires between the arrays; 333, 388 and 294 ps with `--lvt` |
| DRC | arrays with all circuits clean, outline included, checked up to 64 × 228 and 128 × 72 |
| LVS | arrays with all circuits match, wells and substrate included, checked up to 64 × 228 and 128 × 72 |
| Simulation | holds, reads and writes at TT, FF and SS, 0.7 V, without device mismatch |

## Setup

Needs Python 3.11+, KLayout, and the PDK and standard cell repositories under `~/asap7`
(or set `ASAP7_ROOT`). Simulation also needs ngspice and OpenVAF.

```
python3 -m venv .venv && .venv/bin/pip install -e '.[dev]'
.venv/bin/asram fetch-models   # once: downloads and compiles the BSIM-CMG transistor model
```

## Use

```
asram bitcell    # build the bitcell and a tile, run DRC and LVS
asram array --rows 16 --cols 32   # build a finished array, run DRC and LVS
asram block precharge --units 8   # the same for a block next to the array
asram datapath --rows 16 --cols 32   # an array with all its circuits, up to 128 rows; --masked for a write mask
asram macro --words 256 --bits 23   # a finished macro with its views, 64 × 8 by default, run DRC and LVS (needs
                                    # OpenROAD); --lvt for a faster one with more leakage
asram characterize   # simulate the macro's timing and power again, @HOURS@
asram margins    # read, hold and write margins at each corner
asram path --rows 16 --cols 32   # simulate a read and a write through all circuits
asram extract datapath   # wire and contact resistance and capacitance of a layout
asram render     # pictures of the cell
pytest
```

Results go to `build/`. Tool paths can be set with `KLAYOUT`, `NGSPICE` and `OPENVAF`. Set `ORFS` to an
OpenROAD-flow-scripts checkout for `asram extract` and to test the views.

## Timing and power

`asram macro` takes them from `src/asap7_sram/characterized/`. That file belongs to one layout, one set of models and
one version of the simulation code. If any of them changes, `asram macro` says so and writes views with made-up
numbers, whose names start with `MADE_UP_`, until `asram characterize` has run again. That can be interrupted: every
finished simulation is kept in `build/characterize/`. Only macros of one array can be characterized so far, so the
numbers for larger ones are made up.

| | SS, 0.63 V, 100 °C | TT, 0.7 V, 25 °C | FF, 0.77 V, 0 °C | FakeRAM, any size |
|---|---|---|---|---|
@TABLE@

The times contain the margins at the top of `characterized/__init__.py`, which cover the slowest wires that the PDK
can be read to have. Outputs drive 5.76 fF and all slews are 20 ps. Energy is without the load on the outputs.

## In OpenROAD-flow-scripts

`asram macro` writes LEF, GDS, Verilog and one Liberty file for each corner of the ASAP7 platform. Pins and behaviour
are those of a FakeRAM macro. `examples/orfs` is a design with four macros:

```
make -C $ORFS/flow DESIGN_CONFIG=$PWD/examples/orfs/config.mk WORK_HOME=$PWD/build/orfs
```

`CORNER=TC` or `WC` picks another corner than the platform's default BC, which is FF, and `CLOCK_PERIOD_PS` another
period. @ORFS@

## Roadmap

1. ~~Scaffold and 1-1-1 bitcell~~
2. ~~LVS, validated on the PDK's standard cells~~
3. ~~Array with dummy, edge and well-tap cells~~
4. ~~Circuits on the bitcell pitch: wordline driver and decoder, precharge, column muxes, sense amp, write driver~~
5. ~~First macro: 64 × 8, 4:1 column mux~~
6. ~~LEF, Liberty and Verilog views to replace FakeRAM in OpenROAD-flow-scripts~~
7. Larger and faster macros: ~~words split over several arrays~~, control logic for 128 rows and for write masks (the
   arrays and their circuits exist), a timing chosen by size, other column muxes, and one read plus one write per cycle

## Limits of the checks

- `decks/asap7.drc` is a corrected copy of the OpenROAD-flow-scripts deck; the changes are listed at its
  top. Up to M4 it has been audited against the design rule manual, and `tests/test_deck.py` and
  `tests/test_deck_logic.py` break 204 rules on purpose to show that it notices. M5 and above are not audited,
  and it is not the official Calibre deck.
- The standard cells are compared without wells, because they contain no taps. For 21 of
  the 273 with netlists, layout and netlist differ inside the PDK itself: 20 order the transistors or inputs
  of a series stack differently, and one spells two pin names differently.
- The PDK's transistor cards are for BSIM-CMG 107 and run here on version 111. On-current at TT is
  6 to 9 % below the ASAP7 paper.
- `asram extract` finds wire and contact resistance and capacitance, compared with OpenRCX and with the PDK's own
  standard cell netlists. The PDK leaves room for interpretation, so every value has a low, nominal and high
  setting in `pex/process.py`. The simulations use the nominal values, and for the control logic's wires their
  lengths in the 64 × 8 macro with the values of an average wire.
- The sense amplifier's 30 mV offset in the simulations is an assumption. So is the rest of the margin for mismatch
  and for the drop on the supply wires, which are ideal in all simulations.

## Licence

BSD-3-Clause, see `LICENSE`. `decks/asap7.drc` comes from OpenROAD-flow-scripts and stays under the
BSD-2-Clause licence in its header. The PDK and the BSIM-CMG source are not part of this repository.
