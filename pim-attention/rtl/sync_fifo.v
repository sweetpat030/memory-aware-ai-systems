`timescale 1ns/1ps

module sync_fifo(
    input clk, input rst,
    input wr_en, input [31:0] wr_data,
    input rd_en, output [31:0] rd_data,
    output full, output empty
);
    reg [31:0] mem [0:7];
    reg [2:0] wr_ptr, rd_ptr;
    reg [3:0] count;
    wire wr_fire, rd_fire;

    assign full = (count == 4'd8);
    assign empty = (count == 4'd0);
    assign wr_fire = wr_en && !full;
    assign rd_fire = rd_en && !empty;
    assign rd_data = mem[rd_ptr];

    always @(posedge clk or negedge rst) begin
        if (!rst) begin
            wr_ptr <= 3'd0;
            rd_ptr <= 3'd0;
            count <= 4'd0;
        end else begin
            if (wr_fire) wr_ptr <= wr_ptr + 3'd1;
            if (rd_fire) rd_ptr <= rd_ptr + 3'd1;
            case ({wr_fire, rd_fire})
                2'b10: count <= count + 4'd1;
                2'b01: count <= count - 4'd1;
                default: count <= count;
            endcase
        end
    end

    always @(posedge clk) begin
        if (rst && wr_fire) mem[wr_ptr] <= wr_data;
    end
endmodule
