# nnue256.gs - the one-bucket 256 network (ruby_small_v2.bin), for the Scratch-uploadable build.
#
# Matches engine/nnue.cpp exactly (same integers): a 768 -> 256 first layer per side, kept up to
# date move by move, then 512 -> 32 -> 32 -> 1. The first layer's levels follow make/unmake
# (accTop); a level is only worked out when a position at it is evaluated.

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
list test_evals = file ```data/test_evals.txt```;

proc eval_init {
    net_name = "NNUE 256";
    delete AW; delete AB;
    repeat (ACC_LEVELS + 2) * 256 { add 0 to AW; add 0 to AB; }
    delete NZI; delete NZV; delete H1;
    repeat 512 { add 0 to NZI; add 0 to NZV; }
    repeat 32 { add 0 to H1; }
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
    # Clip to 0..255, mover's half first, and keep only the non-zero inputs.
    local nz = 0;
    local i = 1;
    local v = 0;
    if side == WHITE {
        repeat 256 {
            v = AW[o + i];
            if v > 0 { if v > 255 { v = 255; } nz += 1; NZI[nz] = (i - 1) * 32; NZV[nz] = v; }
            i += 1;
        }
        i = 1;
        repeat 256 {
            v = AB[o + i];
            if v > 0 { if v > 255 { v = 255; } nz += 1; NZI[nz] = (i + 255) * 32; NZV[nz] = v; }
            i += 1;
        }
    } else {
        repeat 256 {
            v = AB[o + i];
            if v > 0 { if v > 255 { v = 255; } nz += 1; NZI[nz] = (i - 1) * 32; NZV[nz] = v; }
            i += 1;
        }
        i = 1;
        repeat 256 {
            v = AW[o + i];
            if v > 0 { if v > 255 { v = 255; } nz += 1; NZI[nz] = (i + 255) * 32; NZV[nz] = v; }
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
    H1[1] = h1;
    H1[2] = h2;
    H1[3] = h3;
    H1[4] = h4;
    H1[5] = h5;
    H1[6] = h6;
    H1[7] = h7;
    H1[8] = h8;
    H1[9] = h9;
    H1[10] = h10;
    H1[11] = h11;
    H1[12] = h12;
    H1[13] = h13;
    H1[14] = h14;
    H1[15] = h15;
    H1[16] = h16;
    H1[17] = h17;
    H1[18] = h18;
    H1[19] = h19;
    H1[20] = h20;
    H1[21] = h21;
    H1[22] = h22;
    H1[23] = h23;
    H1[24] = h24;
    H1[25] = h25;
    H1[26] = h26;
    H1[27] = h27;
    H1[28] = h28;
    H1[29] = h29;
    H1[30] = h30;
    H1[31] = h31;
    H1[32] = h32;
    local j = 1;
    repeat 32 {
        local x = floor(H1[j] / 256);
        if x < 0 { x = 0; } elif x > 255 { x = 255; }
        H1[j] = x;
        j += 1;
    }
    local out = OUTB[1];
    j = 1;
    repeat 32 {
        local s = L2B[j];
        local w = (j - 1) * 32;
        i = 1;
        repeat 32 { s += L2W[w + i] * H1[i]; i += 1; }
        x = floor(s / 256);
        if x < 0 { x = 0; } elif x > 255 { x = 255; }
        out += OUTW[j] * x;
        j += 1;
    }
    EVAL = out * 400 / 261120;
    TRUNC(EVAL)
}

