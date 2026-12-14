// quant_mlp: integer K -> 32 -> 3 MLP with saturating ACC-bit accumulators, bit-exact to mlp_int.py.
// One multiply-accumulate per cycle: K*32 + 32*3 cycles per classification (+ requantisation).
//
// Host interface: cfg_we/cfg_sel/cfg_addr/cfg_wdata
//   sel 0 params: addr 0 K (must be 1..KMAX, K = 0 never finishes), addr 1 S (requantisation shift)
//   sel 1 W1[i][j] at addr i*32 + j (int8)      sel 2 B1[j] (signed, already within ACC bits)
//   sel 3 W2[j][c] at addr j*4 + c (int8)       sel 4 B2[c]
//   sel 5 MQ[j] (unsigned requantisation multiplier)     sel 6 input code[i] (uint8)
// start (pulse) -> done; read: rd_sel 0 class, 1 logit[c] (sign-extended), 2 hidden h[j]
`timescale 1ns/1ps
module quant_mlp #(
    parameter KMAX = 64,
    parameter ACC = 24
) (
    input  wire        clk,
    input  wire        rst,
    input  wire        cfg_we,
    input  wire [3:0]  cfg_sel,
    input  wire [15:0] cfg_addr,
    input  wire [63:0] cfg_wdata,
    input  wire [3:0]  rd_sel,
    input  wire [15:0] rd_addr,
    output reg  [63:0] rd_data,
    input  wire        start,
    output reg         busy,
    output reg         done
);
    localparam H = 32;
    localparam signed [63:0] LIM = 64'sd1 <<< (ACC - 1);

    reg signed [7:0]  W1 [0:KMAX*H-1];
    reg signed [63:0] B1 [0:H-1];
    reg signed [7:0]  W2 [0:H*4-1];
    reg signed [63:0] B2 [0:3];
    reg        [31:0] MQ [0:H-1];
    reg        [7:0]  X  [0:KMAX-1];
    reg        [7:0]  hq [0:H-1];
    reg signed [63:0] logit [0:2];
    reg [15:0] K;
    reg [5:0]  S;
    reg [1:0]  cls;

    function signed [63:0] sat(input signed [63:0] x);
        sat = (x < -LIM) ? -LIM : (x > LIM - 1) ? (LIM - 1) : x;
    endfunction

    localparam T_IDLE = 3'd0, T_L1 = 3'd1, T_RQ = 3'd2, T_L2 = 3'd3, T_OUT = 3'd4, T_ARG = 3'd5;
    reg [2:0]  st;
    reg [15:0] i, j;
    reg signed [63:0] acc;

    wire signed [63:0] x_i   = {56'd0, X[i]};
    wire signed [63:0] w1_ij = W1[i * H + j];
    wire signed [63:0] h_j   = {56'd0, hq[j]};
    wire signed [63:0] w2_jc = W2[j * 4 + i];          // in layer 2, i is the class index
    wire signed [63:0] relu  = (acc > 0) ? acc : 64'sd0;
    wire signed [63:0] rq    = (relu * $signed({32'd0, MQ[j]}) + (64'sd1 <<< (S - 1))) >>> S;

    always @(*) begin
        case (rd_sel)
            4'd0: rd_data = {62'd0, cls};
            4'd1: rd_data = logit[rd_addr];
            4'd2: rd_data = {56'd0, hq[rd_addr]};
            default: rd_data = 64'd0;
        endcase
    end

    always @(posedge clk) begin
        if (rst) begin
            st <= T_IDLE; busy <= 1'b0; done <= 1'b0; i <= 0; j <= 0; acc <= 0; cls <= 0;
        end else begin
            if (cfg_we && st == T_IDLE) begin
                case (cfg_sel)
                    4'd0: if (cfg_addr == 0) K <= cfg_wdata[15:0]; else S <= cfg_wdata[5:0];
                    4'd1: W1[cfg_addr] <= cfg_wdata[7:0];
                    4'd2: B1[cfg_addr] <= cfg_wdata;
                    4'd3: W2[cfg_addr] <= cfg_wdata[7:0];
                    4'd4: B2[cfg_addr] <= cfg_wdata;
                    4'd5: MQ[cfg_addr] <= cfg_wdata[31:0];
                    4'd6: X[cfg_addr]  <= cfg_wdata[7:0];
                    default: ;
                endcase
            end
            case (st)
                T_IDLE: if (start) begin
                    busy <= 1'b1; done <= 1'b0; i <= 0; j <= 0; acc <= sat(B1[0]); st <= T_L1;
                end
                T_L1: begin                                   // acc += X[i] * W1[i][j]
                    acc <= sat(acc + x_i * w1_ij);
                    if (i == K - 1) begin i <= 0; st <= T_RQ; end else i <= i + 1;
                end
                T_RQ: begin                                   // requantise unit j to uint8
                    hq[j] <= (rq > 255) ? 8'd255 : (rq < 0) ? 8'd0 : rq[7:0];
                    if (j == H - 1) begin j <= 0; i <= 0; acc <= sat(B2[0]); st <= T_L2; end
                    else begin j <= j + 1; acc <= sat(B1[j + 1]); st <= T_L1; end
                end
                T_L2: begin                                   // class i: acc += h[j] * W2[j][i]
                    acc <= sat(acc + h_j * w2_jc);
                    if (j == H - 1) begin j <= 0; st <= T_OUT; end else j <= j + 1;
                end
                T_OUT: begin
                    logit[i] <= acc;
                    if (i == 2) st <= T_ARG;
                    else begin i <= i + 1; acc <= sat(B2[i + 1]); st <= T_L2; end
                end
                T_ARG: begin                                  // first maximum wins (numpy argmax)
                    cls <= (logit[0] >= logit[1] && logit[0] >= logit[2]) ? 2'd0 : (logit[1] >= logit[2]) ? 2'd1 : 2'd2;
                    busy <= 1'b0; done <= 1'b1; st <= T_IDLE;
                end
                default: st <= T_IDLE;
            endcase
        end
    end
endmodule
