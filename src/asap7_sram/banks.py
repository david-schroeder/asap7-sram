"""What a macro of several banks needs besides the arrays, as standard cells inside each of them.

Every bank holds some of the words, picked by the upper address bits, and has complete arrays with their own control
logic. An access only starts in the bank that is addressed.

  * A gate per array decodes the upper address bits and ce. It has no time for the latch of ce behind it, see `latched`
    in control.py.
  * A flip-flop per array keeps whether its bank was the last one read. Its clock only runs when ce is high.
  * In place of the output inverter each bit has a gate that also gets this flip-flop, and drives a line of its own
    across the banks between it and the output. In the last bank a NAND puts the lines of all banks together.

A line is high while its bank is not the last one read. So rd_out keeps its value until the next access, as in a macro
of one bank. An access to another bank first shows what that bank read last, then the new word.

Why a line per bank: in a macro of 4 x 17.7 um, two gates per bank (AO21x2) take 51 ps longer, and a single NAND or NOR
per bank in turn 7 ps longer. A TBUFx1 per bank on a common line is slower too, even without the capacitance inside it.
"""
from dataclasses import dataclass, replace

from . import control
from .control import Netlist, Timing

MOST = 4


@dataclass(frozen=True)
class Bank:
    index: int  # counted from the inputs of the macro to its outputs
    count: int

    @property
    def last(self) -> bool:
        """Next to the outputs."""
        return self.index == self.count - 1

    @property
    def address_bits(self) -> int:
        return self.count.bit_length() - 1

    def passing(self) -> list[str]:
        """Lines of other banks that cross this one."""
        return [] if self.last else [f"line{k}" for k in range(self.index)]

    def ending(self) -> list[str]:
        """Lines of other banks that end here."""
        return [f"line{k}" for k in range(self.index)] if self.last else []


def control_logic(rows: int, bank: Bank, timing: Timing = Timing(), lvt: bool = True, cols: int = 32) -> Netlist:
    """The control logic of an array with everything that picks the bank. The upper address bits follow the others."""
    n = control.control(rows, timing, lvt, cols, latched=False)
    first = sum(p.startswith("addr") for p in n.pins)
    upper = [f"addr{first + i}" for i in range(bank.address_bits)]
    # The array's own logic gets `pick` as its ce
    n.gates = [replace(g, nets={p: "pick" if net == "ce" else net for p, net in g.nets.items()}) for g in n.gates]
    n.pins = tuple(q for p in n.pins for q in ([p, *upper] if p == f"addr{first - 1}" else [p])) + ("off",)

    n.part = "bank"

    def bit(i: int, value: int) -> str:
        """Net that is high when an upper address bit has this value."""
        return upper[i] if value else n.add("INVx2", f"other{i}", upper[i])

    if bank.count == 2:
        n.add("AND2x2", "pick", "ce", bit(0, bank.index))
    else:  # an AND3x1 takes 12 ps longer
        n.add("NAND2x1", "half", "ce", bit(0, bank.index & 1))
        n.add("NOR2x1p5", "pick", "half", bit(1, not bank.index >> 1))
    # At SS, ICGx1 wants ENA about 40 ps before CLK, so CLK is late. Then `pick`, which goes away with the inputs, has
    # to be late as well: the flip-flop wants it from 11 ps before to 14 ps after its clock
    n.add("BUFx3", "late_clk", "clk")
    n.add("ICGx1", "bank_clk", CLK="late_clk", ENA="ce", SE="ce")
    n.add("HB1xp67", "picked", "pick")
    n.add("DFFHQNx1", "offq", "bank_clk", "picked")
    n.add("BUFx3", "off", "offq")
    return n


def bit_slice(bank: Bank, lvt: bool = True, masked: bool = False) -> Netlist:
    """That of control.py with the lines between the banks."""
    n = control.bit_slice(False, masked)
    n.gates = [replace(g, name=f"g{i}") for i, g in enumerate(g for g in n.gates if g.nets.get("Y") != "rd")]
    if bank.last:  # the gate for rd leaves no room for a wider one, and from here it is not far to the outputs
        n.gates = [replace(g, cell="NAND2xp5") if g.nets.get("Y") == "qn" else g for g in n.gates]
    own = f"line{bank.index}"
    n.pins = tuple(p for p in n.pins if p != "rd") + ("off",)
    # RDLB skips the output latch, which would make a 1 the slower value
    n.add("AOI21x1", "found", A1="RDLB", A2="qn", B="off")
    if bank.last:
        n.pins += (*bank.ending(), "rd")
        n.add("INVx2", own, "found")
        n.add({2: "NAND2x1p5", 4: "NAND4xp75"}[bank.count], "rd", *bank.ending(), own)
    else:
        n.pins += (own,)
        n.add("INVx4", own, "found")
    return n.with_lvt() if lvt else n
