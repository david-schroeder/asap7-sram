"""Verilog of a macro: a model to simulate, and an empty module for tools that only need its ports.

The model does what FakeRAM's does, cycle by cycle, except where that would hide a mistake in a design:
  * A write replaces the word. FakeRAM ORs the new data into the old, so there a bit never goes back to 0.
  * If ce_in is unknown, the memory is lost, as with an unknown address. FakeRAM keeps it.
  * Without old_data_on_write, rd_out is unknown after a write instead of showing the word from before.
And with ce_in low rd_out keeps its value, because the latches at the outputs do. In FakeRAM it is unknown then.

A macro of several copies has a module for one of them, and one that puts them side by side.
"""
from dataclasses import replace

from . import Macro, check

_ORDER = "rd_out", "addr_in", "we_in", "wd_in", "w_mask_in", "clk", "ce_in"  # FakeRAM's


def _ports(m: Macro, prefix: str = "") -> str:
    lines = []
    for copy in m.prefixes:
        for name in (n for n in _ORDER if n in m.signals):
            bits, direction = m.signals[name]
            kind = "input " if direction == "input" else "output reg" if m.copies == 1 else "output"
            lines.append(f"   {kind} {'' if bits is None else f'[{bits - 1}:0] '}{copy}{name}")
    return f"{prefix}module {m.name} (\n" + ",\n".join(lines) + "\n);\n"


def _header(m: Macro) -> str:
    return "".join(f"// {line}\n" for line in m.header())


def blackbox(macro: Macro) -> str:
    """Ports only. The slang frontend of yosys needs this; the default one takes them from the Liberty file."""
    check(macro)
    return _header(macro) + _ports(macro, "(* blackbox *)\n") + "endmodule\n"


def model(macro: Macro) -> str:
    check(macro)
    if macro.copies == 1:
        return _header(macro) + _NOTE + _memory(macro)
    one = replace(macro, name=f"{macro.name}_copy", copies=1)  # a name that no other macro has
    wires = {copy: ", ".join(f".{n}({copy}{n})" for n in _ORDER if n in macro.signals) for copy in macro.prefixes}
    copies = "".join(f"   {one.name} {copy[:-1]} ({pins});\n" for copy, pins in wires.items())
    return _header(macro) + _NOTE + _ports(macro) + "\n" + copies + "\nendmodule\n\n" + _memory(one)


_NOTE = "// Behaviour only: every delay is 0. Use the Liberty file for timing.\n"


def _memory(m: Macro) -> str:
    after_write = "mem[addr_in]" if m.old_data_on_write else f"we_in ? {m.bits}'bx : mem[addr_in]"
    checks = "\n".join(f"      $setuphold (posedge clk, {n}, 0, 0, notifier);" for n in m.data_inputs)
    new, mask = "wd_in", ""
    if m.mask:
        new = "(wd_in & mask) | (mem[addr_in] & ~mask)"
        mask = f"""   wire [{m.bits - 1}:0] mask;
   genvar i;
   generate
      for (i = 0; i < {m.bits}; i = i + 1) begin : spread
         assign mask[i] = w_mask_in[i / {m.mask}];
      end
   endgenerate

"""
    return _ports(m) + f"""
   reg [{m.bits - 1}:0] mem [0:{m.words - 1}];
   integer j;

{mask}   always @(posedge clk) begin
      if (ce_in === 1'b0) begin
         // nothing happens, and the latches at the outputs keep rd_out
      end else if (ce_in !== 1'b1 || (^we_in) === 1'bx || (^addr_in) === 1'bx) begin
         // any word may have been written
         for (j = 0; j < {m.words}; j = j + 1)
            mem[j] <= {m.bits}'bx;
         rd_out <= {m.bits}'bx;
         $display("warning: %m at %0t: ce_in = %b, we_in = %b, addr_in = %b, memory lost",
                  $time, ce_in, we_in, addr_in);
      end else begin
         if (we_in)
            mem[addr_in] <= {new};
         rd_out <= {after_write};
      end
   end

   // Placeholders for back-annotation, as in FakeRAM. Its path from "posedge clk" is not standard Verilog
   // without a data source, and iverilog rejects it.
   reg notifier;
   specify
      (clk *> rd_out) = (0, 0);
      $width     (posedge clk, 0, 0, notifier);
      $width     (negedge clk, 0, 0, notifier);
      $period    (posedge clk, 0, notifier);
{checks}
   endspecify

endmodule
"""
