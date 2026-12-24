"""Leaf cells. BITCELLS maps a cell name to its class, so arrays can take any of them."""
from .bitcell import Bitcell, Bitcell111

BITCELLS: dict[str, type[Bitcell]] = {"111": Bitcell111}
