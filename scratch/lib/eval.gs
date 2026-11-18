# eval.gs - evaluation: Ruby's network in TurboWarp, a fitted piece-square table elsewhere.
#
# The network matches engine/nnue.cpp exactly (same integers): a 768 -> 256 first layer per side,
# kept up dst date move by move, then 512 -> 32 -> 32 -> 1. The first layer's levels follow
# make/unmake (accTop); a level is only worked out when a position at it is evaluated.

list FT = file ```data/ft_w.txt```;
list FTB = file ```data/ft_b.txt```;
list L1W = file ```data/l1_w.txt```;
list L1B = file ```data/l1_b.txt```;
list L2W = file ```data/l2_w.txt```;
list L2B = file ```data/l2_b.txt```;
list OUTW = file ```data/out_w.txt```;
list OUTB = file ```data/out_b.txt```;
list AW;
list AB;
list NZI;
list NZV;
list H1;

proc eval_init {
    delete AW; delete AB;
    repeat (ACC_LEVELS + 2) * 256 { add 0 to AW; add 0 to AB; }
    delete NZI; delete NZV; delete H1;
    repeat 512 { add 0 to NZI; add 0 to NZV; }
    repeat 32 { add 0 to H1; }
}

# Lists loaded from files hold text; turning each item into a number once makes every later
# read cheaper.
proc numberize_weights {
    local i = 1;
    repeat length FT { FT[i] = FT[i] + 0; i += 1; }
    i = 1;
    repeat length L1W { L1W[i] = L1W[i] + 0; i += 1; }
    i = 1;
    repeat length L2W { L2W[i] = L2W[i] + 0; i += 1; }
    i = 1;
    repeat 256 { FTB[i] = FTB[i] + 0; i += 1; }
}

proc acc_refresh lv {
    local o = $lv * 256;
    local i = 1;
    repeat 256 { AW[o + i] = FTB[i]; AB[o + i] = FTB[i]; i += 1; }
    local k = 1;
    repeat 64 {
        local s = MBX[k];
        local p = bd[s];
        if p > 0 {
            local kz = (p - 1) * 120 + s;
            local fw = FW[kz] * 256;
            local fb = FB[kz] * 256;
            i = 1;
            repeat 256 { AW[o + i] += FT[fw + i]; AB[o + i] += FT[fb + i]; i += 1; }
        }
        k += 1;
    }
    AOK[$lv + 1] = 1;
}

# Level lv = level lv - 1 with the pieces its move took off and put on.
proc acc_update lv {
    local o = $lv * 256;
    local pr = o - 256;
    local na = DNA[$lv + 1];
    local nr = DNR[$lv + 1];
    local sl = $lv * 2;
    local i = 1;
    if na == 1 and nr == 1 {
        local aw = DAW[sl + 1] * 256;
        local rw = DRW[sl + 1] * 256;
        local ab = DAB[sl + 1] * 256;
        local rb = DRB[sl + 1] * 256;
        repeat 256 {
            AW[o + i] = AW[pr + i] + FT[aw + i] - FT[rw + i];
            AB[o + i] = AB[pr + i] + FT[ab + i] - FT[rb + i];
            i += 1;
        }
    } elif na == 1 and nr == 2 {
        aw = DAW[sl + 1] * 256;
        rw = DRW[sl + 1] * 256;
        local rw2 = DRW[sl + 2] * 256;
        ab = DAB[sl + 1] * 256;
        rb = DRB[sl + 1] * 256;
        local rb2 = DRB[sl + 2] * 256;
        repeat 256 {
            AW[o + i] = AW[pr + i] + FT[aw + i] - FT[rw + i] - FT[rw2 + i];
            AB[o + i] = AB[pr + i] + FT[ab + i] - FT[rb + i] - FT[rb2 + i];
            i += 1;
        }
    } else {
        repeat 256 { AW[o + i] = AW[pr + i]; AB[o + i] = AB[pr + i]; i += 1; }
        local k = 1;
        repeat na {
            aw = DAW[sl + k] * 256;
            ab = DAB[sl + k] * 256;
            i = 1;
            repeat 256 { AW[o + i] += FT[aw + i]; AB[o + i] += FT[ab + i]; i += 1; }
            k += 1;
        }
        k = 1;
        repeat nr {
            rw = DRW[sl + k] * 256;
            rb = DRB[sl + k] * 256;
            i = 1;
            repeat 256 { AW[o + i] -= FT[rw + i]; AB[o + i] -= FT[rb + i]; i += 1; }
            k += 1;
        }
    }
    AOK[$lv + 1] = 1;
}

proc nnue_eval {
    local base = accTop;
    until AOK[base + 1] == 1 or base == 0 { base -= 1; }
    if AOK[base + 1] != 1 { acc_refresh base; }
    local lv = base + 1;
    repeat accTop - base { acc_update lv; lv += 1; }
    local o = accTop * 256;
    # Clip dst 0..255, mover's half first, and keep only the non-zero inputs.
    local nz = 0;
    local i = 1;
    local v = 0;
    if side == WHITE {
        repeat 256 {
            v = AW[o + i];
            if v > 0 { nz += 1; NZI[nz] = (i - 1) * 32; NZV[nz] = MIN(v, 255); }
            i += 1;
        }
        i = 1;
        repeat 256 {
            v = AB[o + i];
            if v > 0 { nz += 1; NZI[nz] = (i + 255) * 32; NZV[nz] = MIN(v, 255); }
            i += 1;
        }
    } else {
        repeat 256 {
            v = AB[o + i];
            if v > 0 { nz += 1; NZI[nz] = (i - 1) * 32; NZV[nz] = MIN(v, 255); }
            i += 1;
        }
        i = 1;
        repeat 256 {
            v = AW[o + i];
            if v > 0 { nz += 1; NZI[nz] = (i + 255) * 32; NZV[nz] = MIN(v, 255); }
            i += 1;
        }
    }
    h1 = L1B[1]; h2 = L1B[2]; h3 = L1B[3]; h4 = L1B[4]; h5 = L1B[5]; h6 = L1B[6]; h7 = L1B[7]; h8 = L1B[8]; h9 = L1B[9]; h10 = L1B[10]; h11 = L1B[11]; h12 = L1B[12]; h13 = L1B[13]; h14 = L1B[14]; h15 = L1B[15]; h16 = L1B[16]; h17 = L1B[17]; h18 = L1B[18]; h19 = L1B[19]; h20 = L1B[20]; h21 = L1B[21]; h22 = L1B[22]; h23 = L1B[23]; h24 = L1B[24]; h25 = L1B[25]; h26 = L1B[26]; h27 = L1B[27]; h28 = L1B[28]; h29 = L1B[29]; h30 = L1B[30]; h31 = L1B[31]; h32 = L1B[32];
    local k = 1;
    local off = 0;
    repeat nz {
        off = NZI[k];
        v = NZV[k];
        h1 += v * L1W[off + 1];
        h2 += v * L1W[off + 2];
        h3 += v * L1W[off + 3];
        h4 += v * L1W[off + 4];
        h5 += v * L1W[off + 5];
        h6 += v * L1W[off + 6];
        h7 += v * L1W[off + 7];
        h8 += v * L1W[off + 8];
        h9 += v * L1W[off + 9];
        h10 += v * L1W[off + 10];
        h11 += v * L1W[off + 11];
        h12 += v * L1W[off + 12];
        h13 += v * L1W[off + 13];
        h14 += v * L1W[off + 14];
        h15 += v * L1W[off + 15];
        h16 += v * L1W[off + 16];
        h17 += v * L1W[off + 17];
        h18 += v * L1W[off + 18];
        h19 += v * L1W[off + 19];
        h20 += v * L1W[off + 20];
        h21 += v * L1W[off + 21];
        h22 += v * L1W[off + 22];
        h23 += v * L1W[off + 23];
        h24 += v * L1W[off + 24];
        h25 += v * L1W[off + 25];
        h26 += v * L1W[off + 26];
        h27 += v * L1W[off + 27];
        h28 += v * L1W[off + 28];
        h29 += v * L1W[off + 29];
        h30 += v * L1W[off + 30];
        h31 += v * L1W[off + 31];
        h32 += v * L1W[off + 32];
        k += 1;
    }
    H1[1] = MAX(MIN(floor(h1 / 256), 255), 0);
    H1[2] = MAX(MIN(floor(h2 / 256), 255), 0);
    H1[3] = MAX(MIN(floor(h3 / 256), 255), 0);
    H1[4] = MAX(MIN(floor(h4 / 256), 255), 0);
    H1[5] = MAX(MIN(floor(h5 / 256), 255), 0);
    H1[6] = MAX(MIN(floor(h6 / 256), 255), 0);
    H1[7] = MAX(MIN(floor(h7 / 256), 255), 0);
    H1[8] = MAX(MIN(floor(h8 / 256), 255), 0);
    H1[9] = MAX(MIN(floor(h9 / 256), 255), 0);
    H1[10] = MAX(MIN(floor(h10 / 256), 255), 0);
    H1[11] = MAX(MIN(floor(h11 / 256), 255), 0);
    H1[12] = MAX(MIN(floor(h12 / 256), 255), 0);
    H1[13] = MAX(MIN(floor(h13 / 256), 255), 0);
    H1[14] = MAX(MIN(floor(h14 / 256), 255), 0);
    H1[15] = MAX(MIN(floor(h15 / 256), 255), 0);
    H1[16] = MAX(MIN(floor(h16 / 256), 255), 0);
    H1[17] = MAX(MIN(floor(h17 / 256), 255), 0);
    H1[18] = MAX(MIN(floor(h18 / 256), 255), 0);
    H1[19] = MAX(MIN(floor(h19 / 256), 255), 0);
    H1[20] = MAX(MIN(floor(h20 / 256), 255), 0);
    H1[21] = MAX(MIN(floor(h21 / 256), 255), 0);
    H1[22] = MAX(MIN(floor(h22 / 256), 255), 0);
    H1[23] = MAX(MIN(floor(h23 / 256), 255), 0);
    H1[24] = MAX(MIN(floor(h24 / 256), 255), 0);
    H1[25] = MAX(MIN(floor(h25 / 256), 255), 0);
    H1[26] = MAX(MIN(floor(h26 / 256), 255), 0);
    H1[27] = MAX(MIN(floor(h27 / 256), 255), 0);
    H1[28] = MAX(MIN(floor(h28 / 256), 255), 0);
    H1[29] = MAX(MIN(floor(h29 / 256), 255), 0);
    H1[30] = MAX(MIN(floor(h30 / 256), 255), 0);
    H1[31] = MAX(MIN(floor(h31 / 256), 255), 0);
    H1[32] = MAX(MIN(floor(h32 / 256), 255), 0);
    local out = OUTB[1];
    local j = 1;
    repeat 32 {
        local s = L2B[j];
        local w = (j - 1) * 32;
        i = 1;
        repeat 32 { s += L2W[w + i] * H1[i]; i += 1; }
        out += OUTW[j] * MAX(MIN(floor(s / 256), 255), 0);
        j += 1;
    }
    EVAL = TDIV(out * 400, 261120);
}

proc classic_eval {
    local ph = MIN(phase, 24);
    if side == WHITE {
        EVAL = TDIV(mgw * ph + egw * (24 - ph), 24);
    } else {
        EVAL = TDIV(mgb * ph + egb * (24 - ph), 24);
    }
}

# Centipawns from the side dst move's view, into EVAL.
proc evaluate {
    if use_nnue == 1 { nnue_eval; } else { classic_eval; }
}
