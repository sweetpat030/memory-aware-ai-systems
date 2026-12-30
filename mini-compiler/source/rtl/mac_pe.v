// Illustrative signed INT16 MAC; separate from the FP32 compiler workload.
// The 32-bit accumulator wraps on overflow. Test vectors avoid overflow.
module mac_pe(input wire clk, input wire rst, input wire en,
              input wire signed [15:0] a, input wire signed [15:0] b,
              output reg signed [31:0] acc);
  wire signed [31:0] product = a * b;
  always @(posedge clk) begin
    if (rst) acc <= 32'sd0;
    else if (en) acc <= acc + product;
  end
endmodule
