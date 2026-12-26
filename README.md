# asap7-sram

A generator for real SRAM layouts in the [ASAP7](https://github.com/The-OpenROAD-Project/asap7)
predictive 7 nm PDK, which ships SRAM transistors and SRAM design rules but no SRAM.

**Status:** a first complete macro exists, 64 words × 8 bits, with control logic, output latches and pins. Its layout
is clean and matches its netlist. Simulated with the lengths of its real wires, it takes 211 ps from clock to output
at TT and 0.7 V. The timing and power in its views are still made up and marked so. Do not use it in a design.

| | |
|---|---|
| Bitcell | 6T, 1-1-1 fins, 108 × 216 nm (0.0233 µm²), drawn through M2 |
| Cells with more ports | 1R1W, 108 × 297 nm (0.0321 µm², 1.38 times the 6T cell), 2R1W, 108 × 378 nm (0.0408 µm², 1.75 times), and 2R2W, 216 × 297 nm (0.0642 µm², 2.75 times), with real ports that all work at the same time. Only cells and arrays so far, no circuits around them |
| Array | any even number of rows and columns, with dummy cells, edge cells, well taps and M3 supply straps |
| Example | 64 × 32 bits: 7.45 × 7.45 µm for the array alone, 9.56 × 8.86 µm with all circuits |
| Write mask | optional, one bit of it for every bit of data or for a group of bits, as `w_mask_in` like in FakeRAM. Groups of any size work, also if they do not divide evenly among the arrays. Makes the circuits 54 nm wider, and with a bit for every bit of data each array of a macro with banks 0.43 µm |
| Macro | 64 words × 8 bits: 5.56 × 9.73 µm. Larger ones split each word over up to 16 arrays of up to 128 × 72 |
| Possible sizes | 16 to 512 words of up to 288 bits, and 1024 or 2048 words of up to 72 bits. The number of words has to be a power of two. Other sizes are refused with a message |
| Large macros | 256 × 23: 21.5 × 14.8 µm, 256 × 57: 21.5 × 33.6 µm, 256 × 120: 43.1 × 34.1 µm, 256 × 122: 43.1 × 35.8 µm, 512 × 72 with a mask bit for every 9 bits: 35.5 × 39.2 µm, 64 × 66 with one for every 11 bits: 11.3 × 37.1 µm, 64 × 256: 23.8 × 72.1 µm. DRC clean, and LVS matches |
| More words | 2 or 4 banks of 1 to 4 arrays, of 64 rows as long as that is enough. 512 × 32: 21.5 × 36.2 µm, 1024 × 32: 43.1 × 36.7 µm, 2048 × 32: 70.8 × 36.2 µm. DRC clean, and LVS matches |
| Largest macros | 256 × 256: 44.8 × 72.9 µm, 1024 × 72: 45.0 × 81.6 µm, 2048 × 39: 72.7 × 47.5 µm. DRC clean, and LVS matches |
| Several memories in one macro | 2 to 16 equal and independent copies side by side, each with its own pins and its own clk, so that place and route keeps only one halo free around all. 4 × (64 × 8): 11.2 × 19.6 µm, 4 × (64 × 64): 44.9 × 35.4 µm. DRC clean, LVS matches, and OpenROAD reaches the pins between the copies, also with stripes of the power grid over them |
| Clock to output | 211 ps at TT, 250 ps at SS, 183 ps at FF, 0.7 V; with `--rvt` 243, 291 and 208 ps |
| The same for 256 words | 303 ps at TT, 356 ps at SS, 264 ps at FF for one array of 64 × 60, without the wires between the arrays; with `--rvt` 344, 408 and 296 ps |
| The same for 512 words | 357 ps at TT, 422 ps at SS, 308 ps at FF for one array of 128 × 72; with `--rvt` 394, 470 and 338 ps |
| The same with banks | 314 ps at TT, 369 ps at SS, 273 ps at FF for 512 × 32, 331, 390 and 288 ps for 1024 × 32, and 393, 463 and 342 ps for 2048 × 32, from the pin for clk on; with `--rvt` 359, 380 and 443 ps at TT |
| The same for 2048 × 39 | 388 ps at TT, 457 ps at SS, 337 ps at FF for 4 banks of 3 arrays, from the pin for clk on |
| Shortest cycle | 295 ps at TT, 355 ps at SS, 250 ps at FF, 0.7 V, with less than 20 mV left of the access before; 365, 420 and 325 ps for one array of 64 × 60, 425, 480 and 385 ps for 128 × 72 |
| Setup of the address | 43 ps at TT for 64 × 4, without margin. The read mux follows the two column bits before the clock edge, so they need more than in earlier versions, and more in larger arrays |
| Leakage | 72 nA at TT for the control logic and output latches of 64 × 8, 22 nA with `--rvt`; without the array and the circuits next to it |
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
asram array --rows 16 --cols 32   # build a finished array, run DRC and LVS; --cell 1r1w, 2r1w or 2r2w for more ports
asram block precharge --units 8   # the same for a block next to the array
asram datapath --rows 16 --cols 32   # an array with all its circuits, up to 128 rows; --masked for a write mask
asram macro --words 256 --bits 23   # a finished macro with its views, 64 × 8 by default, run DRC and LVS (needs
                                    # OpenROAD); --rvt for less leakage and a longer delay, --words 1024 for banks,
                                    # --mask 9 for a write mask with one bit for every 9 bits of data,
                                    # --copies 4 for four independent memories in one macro, --arrange 2x2 to say how
asram margins    # read, hold and write margins at each corner
asram path --rows 16 --cols 32   # simulate a read and a write through all circuits
asram extract datapath   # wire and contact resistance and capacitance of a layout
asram render     # pictures of the cell
pytest
```

Results go to `build/`. Tool paths can be set with `KLAYOUT`, `NGSPICE` and `OPENVAF`. Set `ORFS` to an
OpenROAD-flow-scripts checkout for `asram extract` and to test the views.

## Roadmap

1. ~~Scaffold and 1-1-1 bitcell~~
2. ~~LVS, validated on the PDK's standard cells~~
3. ~~Array with dummy, edge and well-tap cells~~
4. ~~Circuits on the bitcell pitch: wordline driver and decoder, precharge, column muxes, sense amp, write driver~~
5. ~~First macro: 64 × 8, 4:1 column mux~~
6. LEF, Liberty and Verilog views to replace FakeRAM in OpenROAD-flow-scripts (the generators exist, real timing
   and power numbers are missing)
7. Larger and faster macros: ~~words split over several arrays~~, ~~banks for more words~~, ~~control logic for 128 rows
   and for write masks~~, ~~a timing chosen by size~~, ~~several memories in one macro~~, other column muxes
8. Several ports: ~~1R1W, 2R1W and 2R2W cells and arrays~~, then local sensing, control logic and views for them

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
  lengths in the layout (`pex/wires.py`) with the values of an average wire.
- The sense amplifier's 30 mV offset in the simulations is an assumption.

## Licence

BSD-3-Clause, see `LICENSE`. `decks/asap7.drc` comes from OpenROAD-flow-scripts and stays under the
BSD-2-Clause licence in its header. The PDK and the BSIM-CMG source are not part of this repository.
