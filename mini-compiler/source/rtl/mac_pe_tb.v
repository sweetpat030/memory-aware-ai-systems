`timescale 1ns/1ps
module mac_pe_tb;
  reg clk=0, rst=1, en=0;
  reg signed [15:0] a=0,b=0;
  wire signed [31:0] acc;
  mac_pe dut(clk,rst,en,a,b,acc);
  always #5 clk=~clk;
  initial begin
    @(posedge clk); #1;
    if (acc!==0) $fatal(1,"reset failed");
    @(negedge clk); rst=0;en=1;a=2;b=3;
    @(posedge clk); #1;
    if (acc!==6) $fatal(1,"2*3 failed");
    @(negedge clk); a=-4;b=5;
    @(posedge clk); #1;
    if (acc!==-14) $fatal(1,"signed accumulation failed");
    @(negedge clk); en=0;a=100;b=100;
    @(posedge clk); #1;
    if (acc!==-14) $fatal(1,"enable hold failed");
    @(negedge clk); rst=1;
    @(posedge clk); #1;
    if (acc!==0) $fatal(1,"second reset failed");
    $display("PASS: reset, positive product, signed accumulation, enable hold, reset again (5 checks)");
    $finish;
  end
endmodule
