// lane_ram: simple dual-port RAM (one write port, one registered read port) with a selectable
// implementation, so that each per-lane memory of dmm_par can go to block RAM, UltraRAM or LUTs.
//   STYLE = "block" | "ultra" | "distributed" | anything else = let Vivado choose.
`timescale 1ns/1ps
module lane_ram #(
    parameter W = 16, parameter D = 1024, parameter STYLE = "block"
) (
    input  wire                 clk,
    input  wire                 we,
    input  wire [$clog2(D)-1:0] waddr,
    input  wire [W-1:0]         wdata,
    input  wire [$clog2(D)-1:0] raddr,
    output reg  [W-1:0]         rdata
);
    generate
        if (STYLE == "ultra") begin : u
            (* ram_style = "ultra" *) reg [W-1:0] m [0:D-1];
            always @(posedge clk) begin if (we) m[waddr] <= wdata; rdata <= m[raddr]; end
        end else if (STYLE == "block") begin : b
            (* ram_style = "block" *) reg [W-1:0] m [0:D-1];
            always @(posedge clk) begin if (we) m[waddr] <= wdata; rdata <= m[raddr]; end
        end else if (STYLE == "distributed") begin : d
            (* ram_style = "distributed" *) reg [W-1:0] m [0:D-1];
            always @(posedge clk) begin if (we) m[waddr] <= wdata; rdata <= m[raddr]; end
        end else begin : a
            reg [W-1:0] m [0:D-1];
            always @(posedge clk) begin if (we) m[waddr] <= wdata; rdata <= m[raddr]; end
        end
    endgenerate
endmodule
