// axil_bridge: AXI4-Lite slave (32-bit data) -> the simple cfg/rd/start port of dmm_par and quant_mlp.
//
// Register map (byte offsets):
//   0x00 CTRL    write: bit0 = start pulse, bit1 = auto-increment ADDR after every word write
//                read : bit0 busy, bit1 done, bit2 auto-increment
//   0x04 SEL     cfg_sel / rd_sel (4 bit)
//   0x08 ADDR    cfg_addr / rd_addr (32 bit)
//   0x0C WLO     write data [31:0]
//   0x10 WHI     write data [63:32]; writing WHI issues one cfg_we pulse with {WHI, WLO} at SEL/ADDR
//                (then ADDR += 1 if auto-increment is on). Bulk load: set SEL/ADDR once, then WLO, WHI per word.
//   0x14 RLO     rd_data [31:0]  (rd_sel = SEL, rd_addr = ADDR; registered, valid one clock after ADDR/SEL change)
//   0x18 RHI     rd_data [63:32]
//   0x1C ID      core identifier (parameter)
`timescale 1ns/1ps
module axil_bridge #(
    parameter [31:0] CORE_ID = 32'h444d4d50       // "DMMP"
) (
    input  wire        aclk,
    input  wire        aresetn,
    // AXI4-Lite slave
    input  wire [5:0]  s_axi_awaddr,
    input  wire        s_axi_awvalid,
    output reg         s_axi_awready,
    input  wire [31:0] s_axi_wdata,
    input  wire [3:0]  s_axi_wstrb,
    input  wire        s_axi_wvalid,
    output reg         s_axi_wready,
    output reg  [1:0]  s_axi_bresp,
    output reg         s_axi_bvalid,
    input  wire        s_axi_bready,
    input  wire [5:0]  s_axi_araddr,
    input  wire        s_axi_arvalid,
    output reg         s_axi_arready,
    output reg  [31:0] s_axi_rdata,
    output reg  [1:0]  s_axi_rresp,
    output reg         s_axi_rvalid,
    input  wire        s_axi_rready,
    // core side
    output reg         cfg_we,
    output reg  [3:0]  cfg_sel,
    output reg  [31:0] cfg_addr,
    output wire [63:0] cfg_wdata,
    output wire [3:0]  rd_sel,
    output wire [31:0] rd_addr,
    input  wire [63:0] rd_data,
    output reg         start,
    input  wire        busy,
    input  wire        done
);
    reg [31:0] wlo, whi;
    reg        autoinc;
    reg [63:0] rd_q;
    assign cfg_wdata = {whi, wlo};
    assign rd_sel  = cfg_sel;
    assign rd_addr = cfg_addr;

    reg [5:0] awaddr_q;
    reg       aw_have, w_have;
    reg [31:0] wdata_q;

    always @(posedge aclk) begin
        if (!aresetn) begin
            s_axi_awready <= 1'b0; s_axi_wready <= 1'b0; s_axi_bvalid <= 1'b0; s_axi_bresp <= 2'b00;
            s_axi_arready <= 1'b0; s_axi_rvalid <= 1'b0; s_axi_rresp <= 2'b00; s_axi_rdata <= 32'd0;
            aw_have <= 1'b0; w_have <= 1'b0; cfg_we <= 1'b0; start <= 1'b0;
            cfg_sel <= 4'd0; cfg_addr <= 32'd0; wlo <= 32'd0; whi <= 32'd0; autoinc <= 1'b0; rd_q <= 64'd0;
        end else begin
            cfg_we <= 1'b0;
            start  <= 1'b0;
            if (cfg_we && autoinc) cfg_addr <= cfg_addr + 1;
            rd_q <= rd_data;
            // write address / data channels (accepted independently)
            s_axi_awready <= !aw_have && s_axi_awvalid && !s_axi_awready;
            if (s_axi_awvalid && s_axi_awready) begin awaddr_q <= s_axi_awaddr; aw_have <= 1'b1; end
            s_axi_wready <= !w_have && s_axi_wvalid && !s_axi_wready;
            if (s_axi_wvalid && s_axi_wready) begin wdata_q <= s_axi_wdata; w_have <= 1'b1; end
            if (aw_have && w_have && !s_axi_bvalid) begin
                case (awaddr_q[5:2])
                    4'd0: begin start <= wdata_q[0]; autoinc <= wdata_q[1]; end
                    4'd1: cfg_sel  <= wdata_q[3:0];
                    4'd2: cfg_addr <= wdata_q;
                    4'd3: wlo <= wdata_q;
                    4'd4: begin whi <= wdata_q; cfg_we <= 1'b1; end
                    default: ;
                endcase
                aw_have <= 1'b0; w_have <= 1'b0;
                s_axi_bvalid <= 1'b1; s_axi_bresp <= 2'b00;
            end
            if (s_axi_bvalid && s_axi_bready) s_axi_bvalid <= 1'b0;
            // read channel
            s_axi_arready <= s_axi_arvalid && !s_axi_arready && !s_axi_rvalid;
            if (s_axi_arvalid && s_axi_arready) begin
                case (s_axi_araddr[5:2])
                    4'd0: s_axi_rdata <= {29'd0, autoinc, done, busy};
                    4'd1: s_axi_rdata <= {28'd0, cfg_sel};
                    4'd2: s_axi_rdata <= cfg_addr;
                    4'd3: s_axi_rdata <= wlo;
                    4'd4: s_axi_rdata <= whi;
                    4'd5: s_axi_rdata <= rd_q[31:0];
                    4'd6: s_axi_rdata <= rd_q[63:32];
                    4'd7: s_axi_rdata <= CORE_ID;
                    default: s_axi_rdata <= 32'd0;
                endcase
                s_axi_rvalid <= 1'b1; s_axi_rresp <= 2'b00;
            end
            if (s_axi_rvalid && s_axi_rready) s_axi_rvalid <= 1'b0;
        end
    end
endmodule
