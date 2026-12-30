`timescale 1ns/1ps

module rr_arbiter(
    input clk, input rst,
    input [1:0] req,
    input accept,
    output [1:0] grant
);
    reg prefer1;

    assign grant[0] = rst && req[0] && (!req[1] || !prefer1);
    assign grant[1] = rst && req[1] && (!req[0] || prefer1);

    always @(posedge clk or negedge rst) begin
        if (!rst)
            prefer1 <= 1'b0;
        else if (accept && (|grant))
            prefer1 <= grant[0];
    end
endmodule
