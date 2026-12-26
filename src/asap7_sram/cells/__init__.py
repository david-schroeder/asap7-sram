"""Leaf cells. BITCELLS maps a cell name to its class, so arrays can take any of them. BLOCKS names the
module and class of every block around the array."""
from importlib import import_module

from .bitcell import Bitcell, Bitcell111
from .periphery import Block
from .read_port import Bitcell1R1W, Bitcell2R1W
from .two_write import Bitcell2R2W

# The circuits next to the array exist only for the 6T cell "111" so far
BITCELLS: dict[str, type[Bitcell]] = {
    "111": Bitcell111, "1r1w": Bitcell1R1W, "2r1w": Bitcell2R1W, "2r2w": Bitcell2R2W}

BLOCKS = {
    "wl_driver": ("wl_driver", "WlDriver"),
    "precharge": ("column", "Precharge"),
    "write_mux": ("column", "WriteMux"),
    "read_mux": ("column", "ReadMux"),
    "sense_amp": ("sense_amp", "SenseAmp"),
    "write_driver": ("write_driver", "WriteDriver"),
    "masked_write_driver": ("write_driver", "MaskedWriteDriver"),
}


def load_block(name: str) -> type[Block]:
    module, cls = BLOCKS[name]
    return getattr(import_module(f".{module}", __name__), cls)
