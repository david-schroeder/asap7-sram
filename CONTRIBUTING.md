# Contributing

## Commits
- Do not credit Claude or other AI tools in commits: no `Co-Authored-By` line for them and no session links.
- Say what changed and why. State what was checked, and what is still open.

## Before you commit
- Run `pytest`. The three files in `tests/` are independent and can run in parallel.
- Every new cell needs a DRC test, an LVS test, and a test that a damaged version fails.
- The design rule manual (`asap7_drm_201207a.pdf` in the PDK) decides, not the DRC deck. If you change
  `decks/asap7.drc`, add the change to the list at its top.

Contributions are accepted under the repository's BSD-3-Clause licence.
