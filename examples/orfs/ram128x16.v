// 128 words of 16 bits from four 64 x 8 macros, with a register on every input and output.
`ifndef RAM
`define RAM asram_64x8
`endif

module ram128x16 (
   input             clk,
   input             ce,
   input             we,
   input      [6:0]  addr,
   input      [15:0] wd,
   output reg [15:0] rd
);
   reg        ce_q, we_q, bank;
   reg [6:0]  addr_q;
   reg [15:0] wd_q;
   wire [15:0] word [0:1];

   always @(posedge clk) begin
      ce_q   <= ce;
      we_q   <= we;
      addr_q <= addr;
      wd_q   <= wd;
      bank   <= addr_q[6];  // of the word that the macros show next
      rd     <= word[bank];
   end

   genvar b, i;
   generate
      for (b = 0; b < 2; b = b + 1) begin : banks
         for (i = 0; i < 2; i = i + 1) begin : bytes
            `RAM ram (.clk(clk), .ce_in(ce_q & (addr_q[6] == b)), .we_in(we_q), .addr_in(addr_q[5:0]),
                      .wd_in(wd_q[8*i+:8]), .rd_out(word[b][8*i+:8]));
         end
      end
   endgenerate
endmodule
