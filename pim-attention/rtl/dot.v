`timescale 1ns/1ps
// Fixed 16-element signed Q1.7 dot. Configuration is frozen during requests.
module dot_bank(input clk, input rst_n,
    input we, input [10:0] addr, input [7:0] wdata, input [127:0] q,
    input push, input [6:0] row, input [7:0] tag, output full,
    output reg done, input take, output reg [7:0] tid,
    output reg signed [19:0] sum);
    wire [31:0] head;
    wire empty;
    reg busy, valid;
    reg [3:0] idx, delayed;
    reg [6:0] base;
    wire pop = !empty && !busy && !done && !valid;
    sync_fifo queue(clk,rst_n,push,{17'b0,tag,row},pop,head,full,empty);
    (* ram_style="block" *) reg signed [7:0] mem [0:2047];
    reg signed [7:0] kval;
    wire signed [7:0] qval = q[8*delayed +: 8];
    wire signed [15:0] prod = qval * kval;
    always @(posedge clk) begin
        if (we) mem[addr] <= wdata;
        if (busy) kval <= mem[{base,idx}];
    end
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            busy<=0; valid<=0; done<=0; sum<=0; base<=0; tid<=0; idx<=0; delayed<=0;
        end else begin
            if (take) done <= 0;
            valid <= busy;
            if (pop) begin
                busy<=1; base<=head[6:0]; tid<=head[14:7]; idx<=0; sum<=0;
            end
            if (busy) begin
                delayed <= idx;
                idx <= idx+1'b1;
                if (idx == 15) busy <= 0;
            end
            if (valid) begin
                sum <= sum + {{4{prod[15]}},prod};
                if (delayed == 15) done <= 1;
            end
        end
    end
endmodule

module dual_dot(input clk, input rst_n, input cfg_we, input cfg_bank,
    input [10:0] cfg_addr, input [7:0] cfg_data, input [127:0] q,
    input in_valid, output in_ready, input in_bank, input [6:0] in_row,
    input [7:0] in_tag, output reg out_valid, input out_ready,
    output reg [7:0] out_tag, output reg signed [19:0] out_sum);
    wire [1:0] done,grant,full;
    wire [7:0] tags [0:1];
    wire signed [19:0] sums [0:1];
    wire space = !out_valid || out_ready;
    assign in_ready = rst_n && !cfg_we && !full[in_bank];
    genvar b;
    generate for (b=0;b<2;b=b+1) begin: banks
        dot_bank engine(clk,rst_n,cfg_we && cfg_bank==b,cfg_addr,cfg_data,q,
            in_valid && in_ready && in_bank==b,in_row,in_tag,full[b],
            done[b],grant[b] && space,tags[b],sums[b]);
    end endgenerate
    rr_arbiter arb(clk,rst_n,done,space,grant);
    // Capture the grant before a stalled consumer can see a changing payload.
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin out_valid<=0; out_tag<=0; out_sum<=0; end
        else if (space) begin
            out_valid <= |grant;
            if (|grant) begin
                out_tag <= tags[grant[1]];
                out_sum <= sums[grant[1]];
            end
        end
    end
endmodule
