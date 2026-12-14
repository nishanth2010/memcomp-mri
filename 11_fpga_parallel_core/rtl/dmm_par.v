// dmm_par: P-way parallel digital memcomputing core (weighted MAX-2-SAT), bit-exact to dmm_int.py.
//
// Same equations and formats as rtl/dmm_core.v (weeks 13-15), but P clauses per clock and banked
// storage, with datapath widths cut to what the formats need (DSP-friendly):
//   * variables are split over P banks: variable i lives in bank i mod P at row i / P;
//   * clauses are stored per lane in groups; in group g, lane l holds a clause whose first literal is
//     in bank l and whose second literal is in bank (l + D[g]) mod P. The host scheduler
//     (dmm_par_host.py) builds such groups; literal order inside a clause may be swapped (the equations
//     are symmetric), empty slots are marked invalid;
//   * because integer addition is associative, the order in which the clause terms reach dv does not
//     change the result: the core is bit-exact to dmm_int.step for any valid schedule.
// Timing: block-RAM reads are registered, the clause datapath has two more pipeline stages (operand
// fetch | T/G/R and x_l x_s products | weight product, rotation and dv add), the max and violation
// reductions over lanes are balanced trees with a registered output.
// Cycles per step: NB (clear) + G+3 (clauses) + NB+1 (max) + k+1 + NB (v) + G+1 (memories) + 1
// [+ G+3 (check) + 1 + NB (copy, only on a new best)], NB = ceil(N / P), G = groups (about M / P).
//
// Host interface (synchronous to clk; all addresses 32 bit):
//   cfg_we/cfg_sel/cfg_addr/cfg_wdata  write: sel 0 params, 1 clause slot, 2 v (by variable),
//                                             3 x_s slot, 4 x_l slot, 7 group shift D[g]
//   rd_sel/rd_addr -> rd_data          read : 2 v, 3 x_s, 4 x_l, 5 best x bit, 6 status
//   slot address = g * P + l.  start (1-cycle pulse) runs STEPS steps; done goes high when finished.
// Params (sel 0, addr): 0 N, 1 G (groups), 2 STEPS, 3 CHECK, 4 ALPHA (Q8.8), 5 BETA (Q8.8), 6 ZETA (Q4.12),
//   7 GAMMA (Q2.14), 8 DELTA (Q2.14), 9 DVMAX (Q2.14), 10 EPS (Q1.15), 11 KMAX
//   Ranges assumed by the datapath widths: ALPHA, BETA, ZETA < 2^16; GAMMA, DELTA, DVMAX, EPS <= 2^15; KMAX <= 15.
// Clause slot word: [15:0] var a, [31:16] var b, [33:32] q_a, [35:34] q_b (01 = +1, 11 = -1, 00 = unused),
//   [51:36] weight (Q1.15), [52] valid
// Status (sel 6, addr): 0 best violated weight, 1 best valid, 2 last k, 3 steps done, 4 cycles of last run
`timescale 1ns/1ps
module dmm_par #(
    parameter P      = 8,           // lanes (power of two)
    parameter NMAX   = 512,         // variables
    parameter GMAX   = 1024,        // clause groups (clauses <= P * GMAX)
    parameter XF     = 22,
    parameter XL_INT = 10,
    // per-lane memory implementation (lane_ram.v): "block", "ultra" (URAM), "distributed" or "auto"
    parameter RAM_CW = "block",     // clause words
    parameter RAM_XS = "block",     // x_s
    parameter RAM_XL = "block",     // x_l
    parameter RAM_CB = "block"      // C buffer
) (
    input  wire        clk,
    input  wire        rst,
    input  wire        cfg_we,
    input  wire [3:0]  cfg_sel,
    input  wire [31:0] cfg_addr,
    input  wire [63:0] cfg_wdata,
    input  wire [3:0]  rd_sel,
    input  wire [31:0] rd_addr,
    output reg  [63:0] rd_data,
    input  wire        start,
    output reg         busy,
    output reg         done
);
    localparam LP  = $clog2(P);
    localparam NB  = (NMAX + P - 1) / P;                    // rows per variable bank
    localparam LNB = (NB > 1) ? $clog2(NB) : 1;
    localparam LG  = (GMAX > 1) ? $clog2(GMAX) : 1;
    localparam XLW = XL_INT + XF;                           // x_l width (unsigned)
    localparam signed [23:0] ONE   = 24'sd16384;
    localparam signed [23:0] BIG   = 24'sd1048576;
    localparam signed [17:0] ONE_S = 18'sd32768;
    localparam signed [XLW+1:0] ONE_XL = {{(XLW+1){1'b0}}, 1'b1} <<< XF;
    localparam signed [XLW+1:0] XL_MAX = ({{(XLW+1){1'b0}}, 1'b1} <<< XLW) - 1;

    // ---------------------------------------------------------------- parameters / control
    reg [15:0] N;
    reg [LG:0] G;
    reg [31:0] STEPS, CHECK;
    reg signed [17:0] ALPHA, BETA, ZETA, GAMMA, DELTA, DVMAX, EPS;
    reg [3:0]  KMAX;
    wire [LNB:0] nbr = (N + P - 1) >> LP;                    // bank rows in use = ceil(N / P)
    (* ram_style = "distributed" *) reg [LP-1:0] D [0:GMAX-1];  // group shift
    reg [LP-1:0] d_q;                                        // shift of the group in the *_q registers
    reg [LG-1:0] gq;                                         // that group's index
    reg          pv;                                         // the *_q registers hold a group to process

    localparam S_IDLE = 4'd0, S_CLEAR = 4'd1, S_CLAUSE = 4'd2, S_MAX = 4'd3, S_K = 4'd4, S_V = 4'd5,
               S_MEM = 4'd6, S_CHK = 4'd7, S_CMP = 4'd8, S_COPY = 4'd9, S_NEXT = 4'd10;
    reg [3:0]  state;
    reg [LG:0] gi;                                           // group index
    reg [LNB:0] ri;                                          // bank row index
    reg [31:0] step_cnt, chk_cnt, cyc;
    reg [47:0] mx;
    reg [3:0]  k;
    reg [47:0] viol, best;
    reg        best_valid;

    wire [LP-1:0] d = d_q;
    reg  [LP-1:0] d1, d2;                                    // shift of the group in pipeline stage 1 / 2
    reg  [LG-1:0] g1, g2;
    reg           pv1, pv2;
    reg           pvs;                                       // vio_sum holds a valid group

    // ---------------------------------------------------------------- cross-lane buses (packed)
    wire [P*LNB-1:0]   vbhi_lane;     // lane l: row of its literal-b variable (in bank l+d)
    wire [P*LNB-1:0]   vbhi_bank;     // bank b: row requested by lane b-d
    wire [P*LNB-1:0]   vbhi2_lane;    // same, two stages later (dv write)
    wire [P*LNB-1:0]   vbhi2_bank;
    wire [P*16-1:0]    vb_bank;       // bank b: v at that row
    wire [P*16-1:0]    vb_lane;       // lane l: v of its literal-b variable
    wire [P*40-1:0]    cb_lane;       // lane l: contribution to its literal-b variable
    wire [P*40-1:0]    cb_bank;       // bank b: contribution arriving from lane b-d
    wire [P-1:0]       cbv_lane, cbv_bank;
    wire [P*48-1:0]    absdv;         // bank b: |dv| at row ri
    wire [P*17-1:0]    vio_w;         // lane l: weight if its clause is violated (check)
    wire [P*64-1:0]    rd_lane, rd_bank;

    // rotate a packed vector of P fields of width W by s fields: out[b] = in[(b - s) mod P]
    function [P*48-1:0] rot48(input [P*48-1:0] x, input [LP-1:0] s);
        rot48 = ({x, x} << (s * 48)) >> (P * 48);
    endfunction

    // lanes -> banks (by +d) and back (by -d), for the second literal
    assign vbhi_bank = ({vbhi_lane, vbhi_lane} << (d * LNB)) >> (P * LNB);
    assign vbhi2_bank = ({vbhi2_lane, vbhi2_lane} << (d2 * LNB)) >> (P * LNB);
    assign cb_bank   = ({cb_lane, cb_lane} << (d2 * 40)) >> (P * 40);
    assign cbv_bank  = ({cbv_lane, cbv_lane} << d2) >> P;
    assign vb_lane   = ({vb_bank, vb_bank} >> (d * 16));                 // lower P*16 bits: out[l] = in[l + d]

    // ---------------------------------------------------------------- lanes / banks
    genvar l;
    generate
        for (l = 0; l < P; l = l + 1) begin : lane
            // clause slot storage of this lane: one word per slot, synchronous read (block RAM / URAM)
            localparam CW = 2 * LNB + 21;                           // {ok, w[15:0], qb, qa, vb_hi, va_hi}
            wire [CW-1:0]  cw_q;
            wire [15:0]    xs_q, cbuf_q;
            wire [XLW-1:0] xl_q;
            // variable bank l (small: registers)
            reg signed [15:0] v    [0:NB-1];
            reg signed [47:0] dv   [0:NB-1];
            reg               bx   [0:NB-1];

            wire [LG-1:0] g = gq;                                   // slot whose data is in the *_q registers
            wire [LNB-1:0] va_h = cw_q[LNB-1:0];
            wire [LNB-1:0] vb_h = cw_q[2*LNB-1:LNB];
            wire [1:0]     qa_c = cw_q[2*LNB+1:2*LNB];
            wire [1:0]     qb_c = cw_q[2*LNB+3:2*LNB+2];
            wire [15:0]    w_c  = cw_q[2*LNB+19:2*LNB+4];
            wire           ok   = cw_q[2*LNB+20];
            wire          unit = (qb_c == 2'b00);
            wire signed [1:0] qa = (qa_c == 2'b11) ? -2'sd1 : 2'sd1;
            wire signed [1:0] qb = (qb_c == 2'b11) ? -2'sd1 : 2'sd1;
            wire signed [16:0] wh  = {1'b0, w_c};
            wire signed [23:0] vA0 = v[va_h];
            wire signed [23:0] vB0 = $signed(vb_lane[l*16 +: 16]);
            wire signed [18:0] xsm = {3'b0, xs_q};
            wire signed [XLW+1:0] xlm = {2'b0, xl_q};

            assign vbhi_lane[l*LNB +: LNB] = vb_h;
            assign vb_bank[l*16 +: 16] = v[vbhi_bank[l*LNB +: LNB]];

            // ---- stage 0 -> 1: operands and the x_l x_s / (1 + zeta x_l)(1 - x_s) products
            wire signed [XLW+18:0] xlxs_p = xlm * xsm;                        // <= 2^(XLW+15)
            wire signed [XLW+1:0]  xlxs0  = xlxs_p >>> 15;                   // <= 2^XLW
            wire signed [XLW+19:0] zxl    = ZETA * xlm;                       // ZETA < 2^16
            wire signed [XLW+8:0]  opz1   = ONE_XL + (zxl >>> 12);
            wire signed [18:0]     oms    = ONE_S - xsm;
            wire signed [XLW+27:0] opz_p  = opz1 * oms;
            wire signed [XLW+5:0]  opz0   = opz_p >>> 15;                    // <= 2^XF + 2^(XLW+4)
            reg  signed [15:0]     vA, vB;
            reg  signed [XLW+1:0]  xlxs;
            reg  signed [XLW+5:0]  opz;
            reg  [1:0]             qa_c1, qb_c1;
            reg  [15:0]            w1;
            reg                    ok1;
            reg  [LNB-1:0]         va1, vb1;
            always @(posedge clk) begin
                vA <= vA0[15:0]; vB <= vB0[15:0]; xlxs <= xlxs0; opz <= opz0;
                qa_c1 <= qa_c; qb_c1 <= qb_c; w1 <= w_c; ok1 <= ok; va1 <= va_h; vb1 <= vb_h;
            end
            wire          unit1 = (qb_c1 == 2'b00);
            wire signed [1:0] qa1 = (qa_c1 == 2'b11) ? -2'sd1 : 2'sd1;
            wire signed [1:0] qb1 = (qb_c1 == 2'b11) ? -2'sd1 : 2'sd1;
            wire signed [23:0] vAx = vA, vBx = vB;

            // ---- stage 1 -> 2: T, C, G, R (Q2.14) and the two x_l products
            wire signed [23:0] Ta = ONE - (qa1 == 1 ? vAx : -vAx);
            wire signed [23:0] Tb = unit1 ? BIG : (ONE - (qb1 == 1 ? vBx : -vBx));
            wire signed [23:0] Cm = ((Ta < Tb) ? Ta : Tb) >>> 1;
            wire signed [23:0] Tb2 = Tb >>> 1, Ta2 = Ta >>> 1;
            wire signed [17:0] Ga = unit1 ? (qa1 == 1 ? 18'sd8192 : -18'sd8192) : (qa1 == 1 ? Tb2[17:0] : -Tb2[17:0]);
            wire signed [17:0] Gb = (qb1 == 1) ? Ta2[17:0] : -Ta2[17:0];
            wire signed [23:0] ra_full = ((qa1 == 1) ? ONE : -ONE) - vAx;
            wire signed [23:0] rb_full = ((qb1 == 1) ? ONE : -ONE) - vBx;
            wire signed [23:0] ra_sh = ra_full >>> 1, rb_sh = rb_full >>> 1;
            wire signed [17:0] Ra = (Ta <= Tb) ? ra_sh[17:0] : 18'sd0;
            wire signed [17:0] Rb = (!unit1 && (Tb <= Ta)) ? rb_sh[17:0] : 18'sd0;
            wire signed [XLW+20:0] t1a = xlxs * Ga, t1b = xlxs * Gb;
            wire signed [XLW+23:0] t2a = opz * Ra,  t2b = opz * Rb;
            wire signed [XL_INT+21:0] sa0 = (t1a >>> XF) + (t2a >>> XF);      // <= 2^(XL_INT+20)
            wire signed [XL_INT+21:0] sb0 = (t1b >>> XF) + (t2b >>> XF);
            reg  signed [XL_INT+21:0] sa, sb;
            reg  [15:0]            w2;
            reg                    ok2, unit2;
            reg  [LNB-1:0]         va2, vb2;
            always @(posedge clk) begin
                sa <= sa0; sb <= sb0; w2 <= w1; ok2 <= ok1; unit2 <= unit1; va2 <= va1; vb2 <= vb1;
            end

            // ---- stage 2: weight product, rotation to the banks, dv add
            wire signed [16:0] wh2 = {1'b0, w2};
            wire signed [XL_INT+38:0] pa = wh2 * sa, pb = wh2 * sb;
            wire signed [39:0]     ca  = pa >>> 15, cb = pb >>> 15;
            assign cb_lane[l*40 +: 40] = cb;
            assign cbv_lane[l] = pv2 && ok2 && !unit2;
            assign vbhi2_lane[l*LNB +: LNB] = vb2;
            // memory update from the buffered C
            wire signed [17:0] cbm  = $signed(cbuf_q);
            wire signed [18:0] cg   = cbm - GAMMA;
            wire signed [37:0] xe   = (xsm + EPS) * cg;
            wire signed [23:0] xe14 = xe >>> 14;
            wire signed [41:0] xeb  = xe14 * BETA;
            wire signed [33:0] dxs  = xeb >>> 8;
            wire signed [18:0] cd   = cbm - DELTA;
            wire signed [36:0] wcd  = wh * cd;
            wire signed [21:0] wcd15 = wcd >>> 15;
            wire signed [39:0] wca  = wcd15 * ALPHA;
            wire signed [31:0] wca8 = wca >>> 8;
            wire signed [XLW+18:0] dxl = (XF >= 14) ? (wca8 <<< (XF - 14)) : (wca8 >>> (14 - XF));
            wire signed [35:0] xs_n = xsm + (dxs >>> k);
            wire signed [XLW+19:0] xl_n = xlm + (dxl >>> k);
            // check (stage 1 operands)
            wire lit_a = (qa1 == 1) ? (vA > 0) : (vA < 0);
            wire lit_b = !unit1 && ((qb1 == 1) ? (vB > 0) : (vB < 0));
            assign vio_w[l*17 +: 17] = (pv1 && ok1 && !(lit_a || lit_b)) ? {1'b0, w1} : 17'd0;
            // bank side: |dv| of row ri, v update
            wire signed [47:0] dvr = dv[ri[LNB-1:0]];
            assign absdv[l*48 +: 48] = (dvr < 0) ? -dvr : dvr;
            wire signed [47:0] vnew = $signed(v[ri[LNB-1:0]]) + (dvr >>> k);
            // incoming second-literal contribution
            wire               in_ok = cbv_bank[l];
            wire [LNB-1:0]     in_row = vbhi2_bank[l*LNB +: LNB];
            wire signed [47:0] in_cb  = $signed(cb_bank[l*40 +: 40]);
            wire [LNB-1:0]     own_row = va2;
            // host read-back
            wire [31:0] rslot = rd_addr >> LP;
            assign rd_lane[l*64 +: 64] =                                // registered: valid 1 clock after rd_addr
                (rd_sel == 4'd3) ? {48'd0, xs_q} :
                (rd_sel == 4'd4) ? {{(64-XLW){1'b0}}, xl_q} : 64'd0;
            assign rd_bank[l*64 +: 64] =
                (rd_sel == 4'd2) ? {{48{v[rslot[LNB-1:0]][15]}}, v[rslot[LNB-1:0]]} :
                (rd_sel == 4'd5) ? {63'd0, bx[rslot[LNB-1:0]]} : 64'd0;

            wire host_lane = (cfg_addr[LP-1:0] == l);
            wire [31:0] cslot = cfg_addr >> LP;
            wire [LG-1:0] raddr = (state == S_IDLE) ? rslot[LG-1:0] : gi[LG-1:0];
            wire host_w = cfg_we && state == S_IDLE && host_lane;
            // clause words: host write; x_s, x_l: host write or pipeline update of slot gq;
            // C buffer: written in the clause phase (stage 1), read in the memory phase. All reads registered.
            wire mem_w = pv && state == S_MEM && ok;
            lane_ram #(.W(CW), .D(GMAX), .STYLE(RAM_CW)) cw (
                .clk(clk), .we(host_w && cfg_sel == 4'd1), .waddr(cslot[LG-1:0]),
                .wdata({cfg_wdata[52], cfg_wdata[51:36], cfg_wdata[35:34], cfg_wdata[33:32],
                        cfg_wdata[16 + LP +: LNB], cfg_wdata[LP +: LNB]}),
                .raddr(raddr), .rdata(cw_q));
            wire [15:0] xs_w = (state == S_IDLE) ? cfg_wdata[15:0] :
                               (xs_n < 0) ? 16'd0 : (xs_n > 32768) ? 16'd32768 : xs_n[15:0];
            lane_ram #(.W(16), .D(GMAX), .STYLE(RAM_XS)) xs (
                .clk(clk), .we((host_w && cfg_sel == 4'd3) || mem_w), .waddr((state == S_IDLE) ? cslot[LG-1:0] : g),
                .wdata(xs_w), .raddr(raddr), .rdata(xs_q));
            wire [XLW-1:0] xl_w = (state == S_IDLE) ? cfg_wdata[XLW-1:0] :
                                  (xl_n < ONE_XL) ? ONE_XL[XLW-1:0] : (xl_n > XL_MAX) ? XL_MAX[XLW-1:0] : xl_n[XLW-1:0];
            lane_ram #(.W(XLW), .D(GMAX), .STYLE(RAM_XL)) xl (
                .clk(clk), .we((host_w && cfg_sel == 4'd4) || mem_w), .waddr((state == S_IDLE) ? cslot[LG-1:0] : g),
                .wdata(xl_w), .raddr(raddr), .rdata(xl_q));
            lane_ram #(.W(16), .D(GMAX), .STYLE(RAM_CB)) cbuf (
                .clk(clk), .we(pv1 && state == S_CLAUSE), .waddr(g1), .wdata(Cm[15:0]), .raddr(raddr), .rdata(cbuf_q));
            // variable bank
            always @(posedge clk) begin
                if (host_w && cfg_sel == 4'd2) v[cslot[LNB-1:0]] <= cfg_wdata[15:0];
                case (state)
                    S_CLEAR: dv[ri[LNB-1:0]] <= 48'sd0;
                    S_CLAUSE: if (pv2) begin
                        // own first literal (bank l) and the second literal arriving from lane l-d
                        if (ok2 && in_ok && own_row == in_row)
                            dv[own_row] <= dv[own_row] + ca + in_cb;
                        else begin
                            if (ok2)   dv[own_row] <= dv[own_row] + ca;
                            if (in_ok) dv[in_row]  <= dv[in_row] + in_cb;
                        end
                    end
                    S_V: begin
                        if ((ri << LP) + l < N)
                            v[ri[LNB-1:0]] <= (vnew > 16384) ? 16'sd16384 : (vnew < -16384) ? -16'sd16384 : vnew[15:0];
                    end
                    S_COPY: bx[ri[LNB-1:0]] <= (v[ri[LNB-1:0]] > 0);
                    default: ;
                endcase
            end
        end
    endgenerate

    // ---------------------------------------------------------------- reductions over lanes
    // balanced trees in heap layout: node i has children 2i+1 and 2i+2, leaves at P-1 .. 2P-2
    localparam VW = 17 + LP;
    wire [48*(2*P-1)-1:0] mxt;
    wire [VW*(2*P-1)-1:0] vst;
    genvar t;
    generate
        for (t = 0; t < P; t = t + 1) begin : leaf
            assign mxt[(P-1+t)*48 +: 48] = (((ri << LP) + t) < N) ? absdv[t*48 +: 48] : 48'd0;
            assign vst[(P-1+t)*VW +: VW] = {{LP{1'b0}}, vio_w[t*17 +: 17]};
        end
        for (t = 0; t < P - 1; t = t + 1) begin : node
            wire [47:0] a = mxt[(2*t+1)*48 +: 48], c = mxt[(2*t+2)*48 +: 48];
            assign mxt[t*48 +: 48] = (a > c) ? a : c;
            assign vst[t*VW +: VW] = vst[(2*t+1)*VW +: VW] + vst[(2*t+2)*VW +: VW];
        end
    endgenerate
    reg [47:0]   mx_row;                                   // registered tree outputs
    reg [VW-1:0] vio_sum;
    always @(posedge clk) begin
        mx_row  <= (state == S_MAX && ri < nbr) ? mxt[47:0] : 48'd0;
        vio_sum <= vst[VW-1:0];
    end

    // ---------------------------------------------------------------- host read mux
    wire [LP-1:0] rlane = rd_addr[LP-1:0];
    always @(*) begin
        case (rd_sel)
            4'd2, 4'd5: rd_data = rd_bank[rlane*64 +: 64];
            4'd3, 4'd4: rd_data = rd_lane[rlane*64 +: 64];
            4'd6: rd_data = (rd_addr == 0) ? {16'd0, best} : (rd_addr == 1) ? {63'd0, best_valid} :
                            (rd_addr == 2) ? {60'd0, k} : (rd_addr == 3) ? {32'd0, step_cnt} : {32'd0, cyc};
            default: rd_data = 64'd0;
        endcase
    end

    // ---------------------------------------------------------------- control
    always @(posedge clk) begin
        if (rst) begin
            state <= S_IDLE; busy <= 1'b0; done <= 1'b0; gi <= 0; ri <= 0; step_cnt <= 0; chk_cnt <= 0;
            best_valid <= 1'b0; best <= 48'd0; k <= 0; mx <= 0; viol <= 0; cyc <= 0;
        end else begin
            if (cfg_we && state == S_IDLE) begin
                if (cfg_sel == 4'd0)
                    case (cfg_addr[3:0])
                        4'd0:  N <= cfg_wdata[15:0];
                        4'd1:  G <= cfg_wdata[LG:0];
                        4'd2:  STEPS <= cfg_wdata[31:0];
                        4'd3:  CHECK <= cfg_wdata[31:0];
                        4'd4:  ALPHA <= cfg_wdata[17:0];
                        4'd5:  BETA  <= cfg_wdata[17:0];
                        4'd6:  ZETA  <= cfg_wdata[17:0];
                        4'd7:  GAMMA <= cfg_wdata[17:0];
                        4'd8:  DELTA <= cfg_wdata[17:0];
                        4'd9:  DVMAX <= cfg_wdata[17:0];
                        4'd10: EPS   <= cfg_wdata[17:0];
                        4'd11: KMAX  <= cfg_wdata[3:0];
                        default: ;
                    endcase
            end
            if (cfg_we && state == S_IDLE && cfg_sel == 4'd7) D[cfg_addr[LG-1:0]] <= cfg_wdata[LP-1:0];
            d_q <= D[gi[LG-1:0]];
            gq  <= gi[LG-1:0];
            pv  <= (state == S_CLAUSE || state == S_MEM || state == S_CHK) && gi < G;
            pv1 <= pv && state != S_MEM;  d1 <= d_q; g1 <= gq;
            pv2 <= pv1 && state == S_CLAUSE; d2 <= d1; g2 <= g1;
            pvs <= pv1 && state == S_CHK;
            if (busy) cyc <= cyc + 1;
            case (state)
                S_IDLE: if (start) begin
                    busy <= 1'b1; done <= 1'b0; step_cnt <= 0; chk_cnt <= 0; best_valid <= 1'b0; cyc <= 0;
                    ri <= 0; state <= S_CLEAR;
                end
                S_CLEAR: if (ri == nbr - 1) begin ri <= 0; gi <= 0; state <= S_CLAUSE; end else ri <= ri + 1;
                S_CLAUSE: if (gi == G + 2) begin gi <= 0; ri <= 0; mx <= 0; state <= S_MAX; end else gi <= gi + 1;
                S_MAX: begin                                     // tree output arrives one clock later
                    if (mx_row > mx) mx <= mx_row;
                    if (ri == nbr) begin ri <= 0; k <= 0; state <= S_K; end else ri <= ri + 1;
                end
                S_K: if (k < KMAX && mx > ({30'd0, DVMAX} << k)) k <= k + 1; else begin ri <= 0; state <= S_V; end
                S_V: if (ri == nbr - 1) begin ri <= 0; gi <= 0; state <= S_MEM; end else ri <= ri + 1;
                S_MEM: if (gi == G) begin
                    gi <= 0; step_cnt <= step_cnt + 1;
                    if (chk_cnt + 1 == CHECK) begin chk_cnt <= 0; viol <= 0; state <= S_CHK; end
                    else begin chk_cnt <= chk_cnt + 1; state <= S_NEXT; end
                end else gi <= gi + 1;
                S_CHK: begin                                     // pv1 operands -> tree -> vio_sum: 2 clocks
                    if (pvs) viol <= viol + vio_sum;
                    if (gi == G + 2) begin gi <= 0; state <= S_CMP; end else gi <= gi + 1;
                end
                S_CMP: if (!best_valid || viol < best) begin
                    best <= viol; best_valid <= 1'b1; ri <= 0; state <= S_COPY;
                end else state <= S_NEXT;
                S_COPY: if (ri == nbr - 1) begin ri <= 0; state <= S_NEXT; end else ri <= ri + 1;
                S_NEXT: begin
                    gi <= 0; ri <= 0;
                    if (step_cnt == STEPS) begin busy <= 1'b0; done <= 1'b1; state <= S_IDLE; end
                    else state <= S_CLEAR;
                end
                default: state <= S_IDLE;
            endcase
        end
    end
endmodule
