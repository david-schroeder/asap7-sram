# asap7-sram

SRAM layout generator for ASAP7. Status and roadmap are in README.md.

## Commands
- `.venv/bin/asram bitcell` builds the bitcell and a tile and runs DRC and LVS
- `.venv/bin/asram array --rows 16 --cols 32` does the same for a finished array
- `.venv/bin/asram block precharge --units 8` does the same for a block next to the array
- `.venv/bin/asram datapath --rows 16 --cols 32` does the same for an array with all its circuits
- `.venv/bin/asram macro --words 64 --bits 8` builds a finished macro with its views and runs DRC and LVS (needs
  OpenROAD). 256 x 120 takes about half an hour
- `.venv/bin/asram characterize` simulates the timing and power in the macro's views. It takes about two hours and goes
  on where it was interrupted
- The files in `tests/` are independent, so run them in parallel, one `.venv/bin/pytest` each

## Conventions
- All drawing coordinates are nm, on a 0.25 nm grid. Draw through `geom.Canvas`.
- Fins are horizontal and gates vertical, fixed by the PDK. So wordlines run along y and bitlines along x,
  and an array *row* is a vertical stripe.
- SRAM cell edges sit on a fin centre. Moving them between fins breaks the pull-up spacing.
- Bitcells follow the contract in `cells/bitcell.py`, so arrays and periphery can take any of them.
- Blocks next to the array follow the contract in `cells/periphery.py` and match the netlists in `circuits.py`.
- Shapes on a cell edge are drawn in full, crossing the edge, and coincide with the mirrored neighbour's.

## Checks
- The rule source is `asap7_drm_201207a.pdf` in the PDK. The deck has had wrong rules before: when a result
  looks too good, read the manual and damage the layout to see whether the deck notices.
- Every new cell gets a DRC test, an LVS test, and tests that a damaged version fails. Check the undamaged
  copy the same way in the same test, or the failure may come from the copying.
- A layout that uses a new layer or rule needs a case for it in `tests/test_deck.py`
  (inside the SRAM marker) or `tests/test_deck_logic.py` (outside it).
- DRC runs flat. In KLayout's deep mode, markers come back in leaf-cell coordinates.
- `PENDING_RULES` in `cli.py` lists rules that are knowingly open. Do not add to it to make a test pass.

- The results in `characterized/` belong to one layout. After a change of the macro, of `pex/` or of the files in `sim/`
  that `characterized/__init__.py` lists, `tests/test_characterized.py` fails until `asram characterize` has run.

## Commits
- Never add a `Co-Authored-By` line for Claude, or a Claude session link, to a commit message.
- The rest of the rules are in CONTRIBUTING.md.
