// dmm_par_axil: dmm_par behind the AXI4-Lite bridge (register map in axil_bridge.v), for the Vivado block design.
`timescale 1ns/1ps
module dmm_par_axil #(
    parameter P = 32, parameter NMAX = 512, parameter GMAX = 2048, parameter XF = 22,
    parameter RAM_CW = "block", parameter RAM_XS = "block", parameter RAM_XL = "block", parameter RAM_CB = "block"
) (
    input  wire        aclk,
    input  wire        aresetn,
    input  wire [5:0]  s_axi_awaddr,
    input  wire        s_axi_awvalid,
    output wire        s_axi_awready,
    input  wire [31:0] s_axi_wdata,
    input  wire [3:0]  s_axi_wstrb,
    input  wire        s_axi_wvalid,
    output wire        s_axi_wready,
    output wire [1:0]  s_axi_bresp,
    output wire        s_axi_bvalid,
    input  wire        s_axi_bready,
    input  wire [5:0]  s_axi_araddr,
    input  wire        s_axi_arvalid,
    output wire        s_axi_arready,
    output wire [31:0] s_axi_rdata,
    output wire [1:0]  s_axi_rresp,
    output wire        s_axi_rvalid,
    input  wire        s_axi_rready
);
    wire        cfg_we, start, busy, done;
    wire [3:0]  cfg_sel, rd_sel;
    wire [31:0] cfg_addr, rd_addr;
    wire [63:0] cfg_wdata, rd_data;
    axil_bridge #(.CORE_ID(32'h444d4d50)) bridge (
        .aclk(aclk), .aresetn(aresetn),
        .s_axi_awaddr(s_axi_awaddr), .s_axi_awvalid(s_axi_awvalid), .s_axi_awready(s_axi_awready),
        .s_axi_wdata(s_axi_wdata), .s_axi_wstrb(s_axi_wstrb), .s_axi_wvalid(s_axi_wvalid), .s_axi_wready(s_axi_wready),
        .s_axi_bresp(s_axi_bresp), .s_axi_bvalid(s_axi_bvalid), .s_axi_bready(s_axi_bready),
        .s_axi_araddr(s_axi_araddr), .s_axi_arvalid(s_axi_arvalid), .s_axi_arready(s_axi_arready),
        .s_axi_rdata(s_axi_rdata), .s_axi_rresp(s_axi_rresp), .s_axi_rvalid(s_axi_rvalid), .s_axi_rready(s_axi_rready),
        .cfg_we(cfg_we), .cfg_sel(cfg_sel), .cfg_addr(cfg_addr), .cfg_wdata(cfg_wdata),
        .rd_sel(rd_sel), .rd_addr(rd_addr), .rd_data(rd_data), .start(start), .busy(busy), .done(done));
    dmm_par #(.P(P), .NMAX(NMAX), .GMAX(GMAX), .XF(XF),
              .RAM_CW(RAM_CW), .RAM_XS(RAM_XS), .RAM_XL(RAM_XL), .RAM_CB(RAM_CB)) core (
        .clk(aclk), .rst(!aresetn), .cfg_we(cfg_we), .cfg_sel(cfg_sel), .cfg_addr(cfg_addr), .cfg_wdata(cfg_wdata),
        .rd_sel(rd_sel), .rd_addr(rd_addr), .rd_data(rd_data), .start(start), .busy(busy), .done(done));
endmodule
