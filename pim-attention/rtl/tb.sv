`timescale 1ns/1ps
module tb;
    reg clk=0,rst_n=0,cfg_we=0,cfg_bank=0,in_valid=0,in_bank=0,out_ready=1;
    reg [10:0] cfg_addr;
    reg [7:0] cfg_data,in_tag;
    reg [127:0] q;
    reg [6:0] in_row;
    wire in_ready,out_valid;
    wire [7:0] out_tag;
    wire signed [19:0] out_sum;
    dual_dot dut(.*);
    always #5 clk=~clk;
    integer expected[0:255],issued[0:255],previous[0:1];
    reg live[0:255],which[0:255];
    integer cyc=0,sent=0,received=0,blocked=0,stalled=0,contended=0;
    integer i,j,r,b,latency;
    reg frozen=0;
    reg [27:0] hold_data;
    function automatic integer kval(input integer bank,input integer row,input integer pos);
        if(row==0) kval=-128;
        else if(row==1) kval=127;
        else kval=((row*37+pos*13+bank*29)%256)-128;
    endfunction
    function automatic integer golden(input integer bank,input integer row);
        integer t;
        begin
            golden=0;
            for(t=0;t<16;t=t+1)
                golden=golden+$signed(q[8*t +: 8])*kval(bank,row,t);
        end
    endfunction
    task automatic send(input integer bank,input integer row,input integer tag);
        begin
            @(negedge clk);
            in_bank=bank; in_row=row; in_tag=tag; in_valid=1;
            @(posedge clk);
            while(!in_ready) @(posedge clk);
            @(negedge clk); in_valid=0;
        end
    endtask
    always @(posedge clk) begin
        cyc=cyc+1;
        if(cyc>5000) $fatal(1,"timeout");
        if(!rst_n) begin
            frozen=0; sent=0; received=0;
            previous[0]=-1;previous[1]=-1;
            for(j=0;j<256;j=j+1) live[j]=0;
        end else begin
            if(in_valid && !in_ready) blocked=blocked+1;
            if(frozen && (!out_valid || hold_data !== {out_tag,out_sum})) $fatal(1,"unstable");
            frozen=out_valid && !out_ready;
            hold_data={out_tag,out_sum};
            if(frozen) stalled=stalled+1;
            if(dut.done==2'b11) contended=contended+1;
            if(in_valid && in_ready) begin
                if(live[in_tag]) $fatal(1,"tag reuse");
                expected[in_tag]=golden(in_bank,in_row);
                which[in_tag]=in_bank;
                issued[in_tag]=cyc; live[in_tag]=1; sent=sent+1;
            end
            if(out_valid && out_ready) begin
                if(live[out_tag]!==1 || $signed(out_sum)!==expected[out_tag])
                    $fatal(1,"bad tag=%0d sum=%0d expected=%0d",out_tag,out_sum,expected[out_tag]);
                if(issued[out_tag]<=previous[which[out_tag]]) $fatal(1,"reordered inside bank");
                previous[which[out_tag]]=issued[out_tag];
                if(out_tag==0) begin
                    latency=cyc-issued[0];
                    $display("Isolated handshake analytical=20 simulated=%0d cycles raw_sum=%0d",latency,out_sum);
                    if(latency!=20) $fatal(1,"cycle mismatch");
                end
                live[out_tag]=0; received=received+1;
            end
        end
    end
    initial begin
        q={16{8'h80}};
        repeat(3) @(negedge clk);
        rst_n=1; cfg_we=1;
        for(b=0;b<2;b=b+1) for(r=0;r<16;r=r+1) for(i=0;i<16;i=i+1) begin
            cfg_bank=b; cfg_addr=r*16+i; cfg_data=kval(b,r,i);
            @(negedge clk);
        end
        cfg_we=0;
        send(1,3,200);
        send(0,2,201);
        repeat(4) @(negedge clk);
        rst_n=0;
        repeat(2) @(negedge clk);
        rst_n=1;
        send(0,0,0);
        wait(received==1);
        send(1,1,1);
        wait(received==2);
        @(negedge clk);
        for(i=0;i<16;i=i+1) q[8*i +: 8]=i*17-128;
        fork
            begin
                for(i=2;i<66;i=i+1) send(i<6 ? i%2 : (i<25 ? 0 : (i*7/3)%2),(i*5)%16,i);
            end
            begin
                out_ready=0;
                repeat(85) @(negedge clk);
                repeat(650) begin out_ready=(cyc%7)>2; @(negedge clk); end
                out_ready=1;
            end
        join
        wait(received==66);
        repeat(40) @(negedge clk);
        if(sent!=received || !blocked || !stalled || !contended || out_valid) $fatal(1,"coverage");
        $display("PIM_SIM_PASS sent=%0d received=%0d full_stalls=%0d output_stalls=%0d contention=%0d",sent,received,blocked,stalled,contended);
        $finish;
    end
endmodule
