// dmm_core: clause-based digital memcomputing machine (weighted MAX-2-SAT), fixed point.
// Bit-exact to dmm_int.py (see its header for the equations and formats).
//
// Reference architecture for Gate 2: one clause per cycle (P = 1), state in register arrays.
// Cycles per step ~ N (clear) + M (clauses) + N (max) + k + N (v) + M (memories) [+ M + N on check steps].
// A P-way parallel version with BRAMs is the next step once this is verified.
//
// Host interface (all synchronous to clk):
//   cfg_we/cfg_sel/cfg_addr/cfg_wdata  write: sel 0 params, 1 clause, 2 v, 3 x_s, 4 x_l
//   rd_sel/rd_addr -> rd_data          read : sel 2 v, 3 x_s, 4 x_l, 5 best x bit, 6 status
//   start (1-cycle pulse) runs STEPS Euler steps from the loaded state; done goes high when finished.
// Params (sel 0, addr): 0 N, 1 M, 2 STEPS, 3 CHECK, 4 ALPHA (Q8.8), 5 BETA (Q8.8), 6 ZETA (Q4.12),
//   7 GAMMA (Q2.14), 8 DELTA (Q2.14), 9 DVMAX (Q2.14), 10 EPS (Q1.15), 11 KMAX
// Clause word: [15:0] var a, [31:16] var b, [33:32] q_a, [35:34] q_b (2'b01 = +1, 2'b11 = -1, 2'b00 = unused),
//   [51:36] weight (Q1.15)
// Status (sel 6, addr): 0 best violated weight, 1 best valid, 2 last k, 3 steps done
`timescale 1ns/1ps
module dmm_core #(
    parameter NMAX = 64,
    parameter MMAX = 512,
    parameter XF = 22,              // fraction bits of x_l
    parameter XL_INT = 10           // integer bits of x_l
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
    localparam signed [63:0] ONE    = 64'sd16384;          // 1.0 in Q2.14
    localparam signed [63:0] ONE_S  = 64'sd32768;          // 1.0 in Q1.15
    localparam signed [63:0] BIG    = 64'sd1048576;        // "no second literal"
    localparam signed [63:0] ONE_XL = 64'sd1 <<< XF;
    localparam signed [63:0] XL_MAX = (64'sd1 <<< (XL_INT + XF)) - 64'sd1;

    // ---------------------------------------------------------------- storage
    reg [15:0] cl_va [0:MMAX-1];
    reg [15:0] cl_vb [0:MMAX-1];
    reg [1:0]  cl_qa [0:MMAX-1];
    reg [1:0]  cl_qb [0:MMAX-1];
    reg [15:0] cl_w  [0:MMAX-1];
    reg signed [15:0] v  [0:NMAX-1];
    reg        [15:0] xs [0:MMAX-1];
    reg        [31:0] xl [0:MMAX-1];
    reg signed [15:0] cbuf [0:MMAX-1];
    reg signed [63:0] dv [0:NMAX-1];
    reg               bestx [0:NMAX-1];

    reg [15:0] N, M;
    reg [31:0] STEPS, CHECK;
    reg signed [63:0] ALPHA, BETA, ZETA, GAMMA, DELTA, DVMAX, EPS;
    reg [3:0]  KMAX;

    // ---------------------------------------------------------------- helpers
    function signed [63:0] qval(input [1:0] code);
        qval = (code == 2'b01) ? 64'sd1 : (code == 2'b11) ? -64'sd1 : 64'sd0;
    endfunction
    function signed [63:0] clip(input signed [63:0] x, input signed [63:0] lo, input signed [63:0] hi);
        clip = (x < lo) ? lo : (x > hi) ? hi : x;
    endfunction
    function signed [63:0] to_xf(input signed [63:0] x14);
        to_xf = (XF >= 14) ? (x14 <<< (XF - 14)) : (x14 >>> (14 - XF));
    endfunction

    // ---------------------------------------------------------------- FSM
    localparam S_IDLE = 4'd0, S_CLEAR = 4'd1, S_CLAUSE = 4'd2, S_MAX = 4'd3, S_K = 4'd4,
               S_V = 4'd5, S_MEM = 4'd6, S_CHK = 4'd7, S_CMP = 4'd8, S_COPY = 4'd9, S_NEXT = 4'd10;
    reg [3:0]  state;
    reg [15:0] idx;
    reg [31:0] step_cnt, chk_cnt;
    reg signed [63:0] mx;
    reg [3:0]  k;
    reg [63:0] viol, best;
    reg        best_valid;

    // ---------------------------------------------------------------- clause datapath (combinational)
    wire [15:0] m_va = cl_va[idx], m_vb = cl_vb[idx];
    wire signed [63:0] qa = qval(cl_qa[idx]);
    wire signed [63:0] qb = qval(cl_qb[idx]);
    wire unit = (cl_qb[idx] == 2'b00);
    wire signed [63:0] wh  = {48'd0, cl_w[idx]};
    wire signed [63:0] vA  = v[m_va];
    wire signed [63:0] vB  = v[m_vb];
    wire signed [63:0] xsm = {48'd0, xs[idx]};
    wire signed [63:0] xlm = {32'd0, xl[idx]};
    wire signed [63:0] Ta  = ONE - qa * vA;
    wire signed [63:0] Tb  = unit ? BIG : (ONE - qb * vB);
    wire signed [63:0] Cm  = ((Ta < Tb) ? Ta : Tb) >>> 1;
    wire signed [63:0] Ga  = unit ? qa * (ONE >>> 1) : qa * (Tb >>> 1);
    wire signed [63:0] Gb  = qb * (Ta >>> 1);
    wire signed [63:0] Ra  = (Ta <= Tb) ? ((qa * ONE - vA) >>> 1) : 64'sd0;
    wire signed [63:0] Rb  = (!unit && (Tb <= Ta)) ? ((qb * ONE - vB) >>> 1) : 64'sd0;
    wire signed [63:0] xlxs = (xlm * xsm) >>> 15;
    wire signed [63:0] opz  = ((ONE_XL + ((ZETA * xlm) >>> 12)) * (ONE_S - xsm)) >>> 15;
    wire signed [63:0] ca   = (wh * (((xlxs * Ga) >>> XF) + ((opz * Ra) >>> XF))) >>> 15;
    wire signed [63:0] cb   = (wh * (((xlxs * Gb) >>> XF) + ((opz * Rb) >>> XF))) >>> 15;
    // memory update (uses the buffered C of this clause)
    wire signed [63:0] cbm  = cbuf[idx];
    wire signed [63:0] dxs  = ((((xsm + EPS) * (cbm - GAMMA)) >>> 14) * BETA) >>> 8;
    wire signed [63:0] dxl  = to_xf((((wh * (cbm - DELTA)) >>> 15) * ALPHA) >>> 8);
    // check: clause violated if no literal is true (literal true iff q*v > 0)
    wire lit_a = (qa * vA) > 0;
    wire lit_b = !unit && ((qb * vB) > 0);
    // per-variable
    wire signed [63:0] dvi = dv[idx];
    wire signed [63:0] adv = (dvi < 0) ? -dvi : dvi;
    wire signed [63:0] vi  = v[idx];

    // ---------------------------------------------------------------- host access
    always @(*) begin
        case (rd_sel)
            4'd2: rd_data = {{48{v[rd_addr][15]}}, v[rd_addr]};
            4'd3: rd_data = {48'd0, xs[rd_addr]};
            4'd4: rd_data = {32'd0, xl[rd_addr]};
            4'd5: rd_data = {63'd0, bestx[rd_addr]};
            4'd6: rd_data = (rd_addr == 0) ? best : (rd_addr == 1) ? {63'd0, best_valid} :
                            (rd_addr == 2) ? {60'd0, k} : {32'd0, step_cnt};
            default: rd_data = 64'd0;
        endcase
    end

    integer i;
    always @(posedge clk) begin
        if (rst) begin
            state <= S_IDLE; busy <= 1'b0; done <= 1'b0; idx <= 0; step_cnt <= 0; chk_cnt <= 0;
            best_valid <= 1'b0; best <= 64'd0; k <= 0; mx <= 0; viol <= 0;
        end else begin
            if (cfg_we && state == S_IDLE) begin
                case (cfg_sel)
                    4'd0: case (cfg_addr)
                              16'd0: N <= cfg_wdata[15:0];
                              16'd1: M <= cfg_wdata[15:0];
                              16'd2: STEPS <= cfg_wdata[31:0];
                              16'd3: CHECK <= cfg_wdata[31:0];
                              16'd4: ALPHA <= cfg_wdata;
                              16'd5: BETA  <= cfg_wdata;
                              16'd6: ZETA  <= cfg_wdata;
                              16'd7: GAMMA <= cfg_wdata;
                              16'd8: DELTA <= cfg_wdata;
                              16'd9: DVMAX <= cfg_wdata;
                              16'd10: EPS  <= cfg_wdata;
                              16'd11: KMAX <= cfg_wdata[3:0];
                              default: ;
                          endcase
                    4'd1: begin
                              cl_va[cfg_addr] <= cfg_wdata[15:0];  cl_vb[cfg_addr] <= cfg_wdata[31:16];
                              cl_qa[cfg_addr] <= cfg_wdata[33:32]; cl_qb[cfg_addr] <= cfg_wdata[35:34];
                              cl_w[cfg_addr]  <= cfg_wdata[51:36];
                          end
                    4'd2: v[cfg_addr]  <= cfg_wdata[15:0];
                    4'd3: xs[cfg_addr] <= cfg_wdata[15:0];
                    4'd4: xl[cfg_addr] <= cfg_wdata[31:0];
                    default: ;
                endcase
            end
            case (state)
                S_IDLE: if (start) begin
                    busy <= 1'b1; done <= 1'b0; step_cnt <= 0; chk_cnt <= 0; best_valid <= 1'b0;
                    idx <= 0; state <= S_CLEAR;
                end
                S_CLEAR: begin
                    dv[idx] <= 64'sd0;
                    if (idx == N - 1) begin idx <= 0; state <= S_CLAUSE; end else idx <= idx + 1;
                end
                S_CLAUSE: begin
                    if (unit) dv[m_va] <= dv[m_va] + ca;
                    else begin
                        dv[m_va] <= dv[m_va] + ca;
                        dv[m_vb] <= dv[m_vb] + cb;
                    end
                    cbuf[idx] <= Cm[15:0];
                    if (idx == M - 1) begin idx <= 0; mx <= 0; state <= S_MAX; end else idx <= idx + 1;
                end
                S_MAX: begin
                    if (adv > mx) mx <= adv;
                    if (idx == N - 1) begin idx <= 0; k <= 0; state <= S_K; end else idx <= idx + 1;
                end
                S_K: begin
                    if (k < KMAX && mx > (DVMAX <<< k)) k <= k + 1;
                    else begin idx <= 0; state <= S_V; end
                end
                S_V: begin
                    v[idx] <= clip(vi + (dvi >>> k), -ONE, ONE);
                    if (idx == N - 1) begin idx <= 0; state <= S_MEM; end else idx <= idx + 1;
                end
                S_MEM: begin
                    xs[idx] <= clip(xsm + (dxs >>> k), 64'sd0, ONE_S);
                    xl[idx] <= clip(xlm + (dxl >>> k), ONE_XL, XL_MAX);
                    if (idx == M - 1) begin
                        idx <= 0; step_cnt <= step_cnt + 1;
                        if (chk_cnt + 1 == CHECK) begin chk_cnt <= 0; viol <= 0; state <= S_CHK; end
                        else begin chk_cnt <= chk_cnt + 1; state <= S_NEXT; end
                    end else idx <= idx + 1;
                end
                S_CHK: begin
                    if (!(lit_a || lit_b)) viol <= viol + cl_w[idx];
                    if (idx == M - 1) begin idx <= 0; state <= S_CMP; end else idx <= idx + 1;
                end
                S_CMP: begin
                    if (!best_valid || viol < best) begin
                        best <= viol; best_valid <= 1'b1; idx <= 0; state <= S_COPY;
                    end else state <= S_NEXT;
                end
                S_COPY: begin
                    bestx[idx] <= (vi > 0);
                    if (idx == N - 1) begin idx <= 0; state <= S_NEXT; end else idx <= idx + 1;
                end
                S_NEXT: begin
                    idx <= 0;
                    if (step_cnt == STEPS) begin busy <= 1'b0; done <= 1'b1; state <= S_IDLE; end
                    else state <= S_CLEAR;
                end
                default: state <= S_IDLE;
            endcase
        end
    end
endmodule
