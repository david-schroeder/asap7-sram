# asap7-sram

A generator for real SRAM layouts in the [ASAP7](https://github.com/The-OpenROAD-Project/asap7)
predictive 7 nm PDK, which ships SRAM transistors and SRAM design rules but no SRAM.

**Status:** the first bitcell exists. There is no macro yet.

| | |
|---|---|
| Bitcell | 6T, 1-1-1 fins, 108 × 216 nm (0.0233 µm²), drawn through M2 |
| DRC | clean inside a tiled array; the array outline and well taps are not drawn yet |
| LVS | matches, checked up to 64 × 32 cells |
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
asram margins    # read, hold and write margins at each corner
asram render     # pictures of the cell
pytest
```

Results go to `build/`. Tool paths can be set with `KLAYOUT`, `NGSPICE` and `OPENVAF`.

## Roadmap

1. ~~Scaffold and 1-1-1 bitcell~~
2. ~~LVS, validated on the PDK's standard cells~~ (bulk connections still to come, with the well taps)
3. Array with dummy, edge and well-tap cells, DRC clean including its outline
4. Periphery on the bitcell pitch: wordline driver and decoder, precharge, column mux, sense amp, write driver
5. First macro: 64 × 8, 4:1 column mux
6. LEF, Liberty and Verilog views to replace FakeRAM in OpenROAD-flow-scripts

## Limits of the checks

- `decks/asap7.drc` is a corrected copy of the OpenROAD-flow-scripts deck; the changes are listed at its
  top. It does not cover the whole design rule manual, and it is not the official Calibre deck.
- LVS compares three-terminal devices. 7 of the 273 standard cells with netlists do not match, because
  the PDK orders series transistors differently in layout and netlist.
- The PDK's transistor cards are for BSIM-CMG 107 and run here on version 111. On-current at TT is
  6 to 9 % below the ASAP7 paper.
- There is no parasitic extraction yet.

## Licence

BSD-3-Clause, see `LICENSE`. `decks/asap7.drc` comes from OpenROAD-flow-scripts and stays under the
BSD-2-Clause licence in its header. The PDK and the BSIM-CMG source are not part of this repository.
