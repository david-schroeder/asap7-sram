"""What a bitcell offers to the outside: its ports, their lines and its transistors.

A cell is two cross-coupled inverters with any number of ports. Every port has a wordline of its own.
  * A port of kind "rw" or "w" is a pair of pass gates onto a pair of bitlines. The 6T cell has one "rw" port.
  * A port of kind "r" is a stack of two NMOS between one bitline and VSS: the upper one on the wordline, the lower
    one on a storage node. It does not disturb the cell. Its bitline is precharged high and falls while the cell
    stores `falls_on`.

Net names come from the port's name: port "R0" has the wordline R0WL and the bitline R0BL, port "W" has WWL, WBL and
WBLB. The 6T cell's port has an empty name, so its nets are WL, BL and BLB. Arrays append the number of the row
or column.
"""
from dataclasses import dataclass

from .circuits import Circuit
from .verify.lvs import Mos


@dataclass(frozen=True)
class Port:
    name: str
    kind: str  # "rw", "r" or "w"
    falls_on: int = 1  # only for "r": the stored bit that pulls the bitline low
    fins: int = 1  # per transistor
    vt: str = "sram"  # only for "r": threshold of the stack

    def __post_init__(self):
        if self.kind not in ("rw", "r", "w"):
            raise ValueError(f"no such kind of port: {self.kind}")

    @property
    def reads(self) -> bool:
        return self.kind != "w"

    @property
    def writes(self) -> bool:
        return self.kind != "r"

    @property
    def wl(self) -> str:
        return f"{self.name}WL"

    @property
    def bls(self) -> tuple[str, ...]:
        """The bitlines, true one first."""
        return (f"{self.name}BL",) if self.kind == "r" else (f"{self.name}BL", f"{self.name}BLB")


@dataclass(frozen=True)
class CellType:
    """Schematic of a bitcell: ports, and fins of the pull-ups and pull-downs."""
    name: str
    ports: tuple[Port, ...]
    pu: int = 1
    pd: int = 1

    @property
    def read_ports(self) -> tuple[Port, ...]:
        return tuple(p for p in self.ports if p.reads)

    @property
    def write_ports(self) -> tuple[Port, ...]:
        return tuple(p for p in self.ports if p.writes)

    @property
    def wls(self) -> tuple[str, ...]:
        return tuple(p.wl for p in self.ports)

    @property
    def bls(self) -> tuple[str, ...]:
        return tuple(bl for p in self.ports for bl in p.bls)

    def port(self, name: str) -> Port:
        return next(p for p in self.ports if p.name == name)

    def devices(self) -> tuple[Mos, ...]:
        """Transistors of one cell between its bitlines, wordlines, Q, QB, VDD and VSS."""
        out = [Mos("pmos_sram", "Q", "QB", "VDD", self.pu), Mos("pmos_sram", "QB", "Q", "VDD", self.pu),
               Mos("nmos_sram", "Q", "QB", "VSS", self.pd), Mos("nmos_sram", "QB", "Q", "VSS", self.pd)]
        for p in self.ports:
            if p.kind == "r":
                mid, node = f"{p.name}M", "Q" if p.falls_on else "QB"
                out += [Mos(f"nmos_{p.vt}", p.bls[0], p.wl, mid, p.fins),
                        Mos(f"nmos_{p.vt}", mid, node, "VSS", p.fins)]
            else:
                out += [Mos("nmos_sram", bl, p.wl, node, p.fins) for bl, node in zip(p.bls, ("Q", "QB"))]
        return tuple(out)

    def circuit(self) -> Circuit:
        return Circuit(self.name, (*self.bls, *self.wls, "Q", "QB", "VDD", "VSS"), self.devices())


SINGLE = CellType("bitcell", (Port("", "rw"),))
