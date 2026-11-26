# board.gs - position, move generation, make/unmake (a port of engine/board.cpp to a mailbox board).
#
# The hash is a sum of 46-bit keys rather than an XOR (Scratch has no bitwise operators): adding a
# key when a piece arrives and subtracting it when the piece leaves gives the same order-free sum,
# and at most ~36 keys keep it exact in Scratch's 53-bit numbers.
#
# Every put/remove also updates the classic evaluation's running sums, and during make() it
# records which pieces changed so the network's first layer can be updated lazily (see nnue256.gs
# and nnue512.gs). pkey sums the pawns' keys, for the pawn correction history.

list bd;
list SQ64;
list MBX;
list PT = [0, 1, 2, 3, 4, 5, 6, 1, 2, 3, 4, 5, 6, 0];
list PC = [2, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 3];
list cnt;
list SV = [0, 100, 300, 300, 500, 900, 0];
list PHW = [0, 1, 1, 2, 4, 0, 0, 1, 1, 2, 4, 0];
list KNO = [8, 12, 19, 21, "-8", "-12", "-19", "-21"];
list KGO = [1, "-1", 10, "-10", 9, 11, "-9", "-11"];
list DIRS = [9, 11, "-9", "-11", 1, "-1", 10, "-10"];
list ksq;
list Z = file ```data/zobrist.txt```;
list CL = file ```data/classic.txt```;
list ZM;
list FW;
list FB;
list U_hash;
list U_move;
list U_cap;
list U_cr;
list U_ep;
list U_half;
list U_mgw;
list U_egw;
list U_mgb;
list U_egb;
list U_ph;
list DNA;
list DNR;
list DAW;
list DAB;
list DRW;
list DRB;
list DAK;
list DRK;
list U_pk;
list AOK;
list AOKB;
list GONE;
list GONE_LIST;
list RAYSQ;
list mv;
list MS;
list FENF;

%define HIST_MAX 4000
%define ACC_LEVELS 160

# ---------------------------------------------------------------- setup
proc board_init {
    delete bd; delete SQ64; delete MBX; delete cnt; delete ksq;
    repeat 120 { add OFFB to bd; add -1 to SQ64; }
    local r = 0;
    repeat 8 {
        local f = 0;
        repeat 8 {
            local s = 22 + f + 10 * r;
            SQ64[s] = r * 8 + f;
            add s to MBX;
            f += 1;
        }
        r += 1;
    }
    repeat 12 { add 0 to cnt; }
    add 0 to ksq; add 0 to ksq;
    # Zobrist keys and evaluation features by (piece, mailbox square).
    delete ZM; delete FW; delete FB;
    local p = 1;
    repeat 12 {
        local m = 1;
        repeat 120 {
            local sq = SQ64[m];
            if sq < 0 {
                add 0 to ZM; add 0 to FW; add 0 to FB;
            } else {
                add Z[(p - 1) * 64 + sq + 1] to ZM;
                local t = PT[p + 1];
                local white_code = t + 6 * (p > 6);
                local black_code = t + 6 * (p <= 6);
                # feature = (view's square index, a8 = 0) * 12 + code - 1
                add ((7 - sq // 8) * 8 + sq % 8) * 12 + white_code - 1 to FW;
                add sq * 12 + black_code - 1 to FB;
            }
            m += 1;
        }
        p += 1;
    }
    zside = Z[793];
    delete U_hash; delete U_move; delete U_cap; delete U_cr; delete U_ep; delete U_half;
    delete U_mgw; delete U_egw; delete U_mgb; delete U_egb; delete U_ph; delete U_pk;
    repeat HIST_MAX {
        add 0 to U_hash; add 0 to U_move; add 0 to U_cap; add 0 to U_cr; add 0 to U_ep; add 0 to U_half;
        add 0 to U_mgw; add 0 to U_egw; add 0 to U_mgb; add 0 to U_egb; add 0 to U_ph; add 0 to U_pk;
    }
    delete DNA; delete DNR; delete AOK; delete AOKB; delete DAW; delete DAB; delete DRW; delete DRB; delete DAK; delete DRK;
    repeat ACC_LEVELS + 2 {
        add 0 to DNA; add 0 to DNR; add 0 to AOK; add 0 to AOKB;
        add 0 to DAW; add 0 to DAW; add 0 to DAB; add 0 to DAB;
        add 0 to DRW; add 0 to DRW; add 0 to DRB; add 0 to DRB;
        add 0 to DAK; add 0 to DAK; add 0 to DRK; add 0 to DRK;
    }
    delete GONE; delete RAYSQ;
    repeat 120 { add 0 to GONE; }
    repeat 8 { add 0 to RAYSQ; }
    delete mv; delete MS;
    repeat 30000 { add 0 to mv; add 0 to MS; }
    mtop = 1;
    tracking = 0;
    accTop = 0;
}

proc clear_board {
    local i = 1;
    repeat 64 { bd[MBX[i]] = 0; i += 1; }
    i = 1;
    repeat 12 { cnt[i] = 0; i += 1; }
    hash = 0; pkey = 0; mgw = 0; egw = 0; mgb = 0; egb = 0; phase = 0;
    tracking = 0; hp = 0; acc_reset;
    cWK = 0; cWQ = 0; cBK = 0; cBQ = 0; cr = 0; ep = 0; half = 0; fullmove = 1; side = WHITE;
}

# Piece code for a FEN letter, telling upper and lower case apart (Scratch's = ignores case,
# but costume names don't). Sets LETTER_PIECE, 0 if it is not a piece letter.
proc letter_piece c {
    switch_costume "blank";
    switch_costume $c;
    LETTER_PIECE = costume_number() - LETTER0;
    if LETTER_PIECE < 1 or LETTER_PIECE > 12 { LETTER_PIECE = 0; }
}

proc set_fen fen {
    clear_board;
    delete FENF;
    local field = "";
    local k = 1;
    repeat length $fen {
        local c = $fen[k];
        if c == " " {
            if field != "" { add field to FENF; }
            field = "";
        } else {
            field &= c;
        }
        k += 1;
    }
    if field != "" { add field to FENF; }
    local place = FENF[1];
    local rank = 7;
    local file = 0;
    k = 1;
    repeat length place {
        c = place[k];
        if c == "/" {
            rank -= 1; file = 0;
        } elif c in "12345678" {
            file += c;
        } else {
            letter_piece c;
            if LETTER_PIECE > 0 {
                local s = 22 + file + 10 * rank;
                put s, LETTER_PIECE;
                if PT[LETTER_PIECE + 1] == KING { ksq[1 + (LETTER_PIECE > 6)] = s; }
            }
            file += 1;
        }
        k += 1;
    }
    side = WHITE;
    if FENF[2] == "b" { side = BLACK; hash += zside; }
    local rights = FENF[3];
    k = 1;
    repeat length rights {
        letter_piece rights[k];
        if LETTER_PIECE == 6 { cWK = 1; }
        if LETTER_PIECE == 5 { cWQ = 1; }
        if LETTER_PIECE == 12 { cBK = 1; }
        if LETTER_PIECE == 11 { cBQ = 1; }
        k += 1;
    }
    cr = cWK + 2 * cWQ + 4 * cBK + 8 * cBQ;
    hash += Z[769 + cr];
    ep = 0;
    if length FENF[4] == 2 {
        local ef = 0;
        k = 1;
        repeat 8 {
            if FENF[4][1] == "abcdefgh"[k] { ef = k - 1; }
            k += 1;
        }
        ep = 22 + ef + 10 * (FENF[4][2] - 1);
        hash += Z[785 + ef];
    }
    half = 0; fullmove = 1;
    if length FENF >= 5 { half = FENF[5] + 0; }
    if length FENF >= 6 { fullmove = FENF[6] + 0; }
    switch_costume "blank";
}

proc set_startpos {
    set_fen "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
}

# ---------------------------------------------------------------- piece changes
proc put s, p {
    bd[$s] = $p;
    cnt[$p] += 1;
    local k = ($p - 1) * 120 + $s;
    hash += ZM[k];
    if $p == 1 or $p == 7 { pkey += ZM[k]; }
    local fw = FW[k];
    local fb = FB[k];
    mgw += CL[fw + 1]; egw += CL[fw + 769];
    mgb += CL[fb + 1]; egb += CL[fb + 769];
    phase += PHW[$p];
    if tracking == 1 {
        local slot = accTop * 2 + DNA[accTop + 1] + 1;
        DAW[slot] = fw; DAB[slot] = fb; DAK[slot] = k;
        DNA[accTop + 1] += 1;
    }
}

proc remove s {
    local p = bd[$s];
    cnt[p] -= 1;
    local k = (p - 1) * 120 + $s;
    hash -= ZM[k];
    if p == 1 or p == 7 { pkey -= ZM[k]; }
    local fw = FW[k];
    local fb = FB[k];
    mgw -= CL[fw + 1]; egw -= CL[fw + 769];
    mgb -= CL[fb + 1]; egb -= CL[fb + 769];
    phase -= PHW[p];
    bd[$s] = 0;
    if tracking == 1 {
        local slot = accTop * 2 + DNR[accTop + 1] + 1;
        DRW[slot] = fw; DRB[slot] = fb; DRK[slot] = k;
        DNR[accTop + 1] += 1;
    }
}

# Forget every accumulator level: the next evaluation works the current position out from scratch.
# AOK / AOKB: level n - 1 is up to date for white's / black's view (the 256 net uses AOK only).
proc acc_reset {
    accTop = 0;
    AOK[1] = 0;
    AOKB[1] = 0;
}

# A new, not yet calculated accumulator level for the position after a move (or a null move).
proc push_acc {
    accTop += 1;
    AOK[accTop + 1] = 0;
    AOKB[accTop + 1] = 0;
    DNA[accTop + 1] = 0;
    DNR[accTop + 1] = 0;
}

# ---------------------------------------------------------------- make / unmake
proc make m {
    local from = FROM($m);
    local dst = TO($m);
    local promo = PROMO($m);
    local piece = bd[from];
    local t = PT[piece + 1];
    hp += 1;
    U_hash[hp] = hash; U_move[hp] = $m; U_cap[hp] = bd[dst]; U_cr[hp] = cr; U_ep[hp] = ep; U_half[hp] = half;
    U_mgw[hp] = mgw; U_egw[hp] = egw; U_mgb[hp] = mgb; U_egb[hp] = egb; U_ph[hp] = phase; U_pk[hp] = pkey;
    local old_ep = ep;
    if ep > 0 { hash -= Z[785 + (ep - 22) % 10]; ep = 0; }
    half += 1;
    if t == PAWN { half = 0; }
    local cap_sq = dst;
    if t == PAWN and dst == old_ep {
        cap_sq = dst - 10 + 20 * side;
        U_cap[hp] = bd[cap_sq];
    }
    push_acc;
    tracking = 1;
    if U_cap[hp] > 0 {
        remove cap_sq;
        half = 0;
    }
    remove from;
    if promo > 0 { put dst, promo + 6 * side; } else { put dst, piece; }
    if t == KING {
        ksq[side + 1] = dst;
        if dst - from == 2 { local rook = bd[dst + 1]; remove dst + 1; put dst - 1, rook; }
        if from - dst == 2 { rook = bd[dst - 2]; remove dst - 2; put dst + 1, rook; }
    }
    tracking = 0;
    if t == PAWN and abs(dst - from) == 20 {
        ep = (from + dst) / 2;
        hash += Z[785 + (ep - 22) % 10];
    }
    if cr > 0 {
        if from == 26 or dst == 26 { cWK = 0; cWQ = 0; }
        if from == 22 or dst == 22 { cWQ = 0; }
        if from == 29 or dst == 29 { cWK = 0; }
        if from == 96 or dst == 96 { cBK = 0; cBQ = 0; }
        if from == 92 or dst == 92 { cBQ = 0; }
        if from == 99 or dst == 99 { cBK = 0; }
        local ncr = cWK + 2 * cWQ + 4 * cBK + 8 * cBQ;
        if ncr != cr { hash += Z[769 + ncr] - Z[769 + cr]; cr = ncr; }
    }
    if side == BLACK { fullmove += 1; }
    side = 1 - side;
    if side == BLACK { hash += zside; } else { hash -= zside; }
}

proc unmake {
    local m = U_move[hp];
    local from = FROM(m);
    local dst = TO(m);
    accTop -= 1;
    side = 1 - side;
    if side == BLACK { fullmove -= 1; }
    local piece = bd[dst];
    cnt[piece] -= 1;
    bd[dst] = 0;
    if PROMO(m) > 0 { piece = PAWN + 6 * side; }
    bd[from] = piece;
    cnt[piece] += 1;
    local cap = U_cap[hp];
    if cap > 0 {
        if PT[piece + 1] == PAWN and dst == U_ep[hp] {
            bd[dst - 10 + 20 * side] = cap;
        } else {
            bd[dst] = cap;
        }
        cnt[cap] += 1;
    }
    if PT[piece + 1] == KING {
        ksq[side + 1] = from;
        if dst - from == 2 { bd[dst + 1] = bd[dst - 1]; bd[dst - 1] = 0; }
        if from - dst == 2 { bd[dst - 2] = bd[dst + 1]; bd[dst + 1] = 0; }
    }
    cr = U_cr[hp];
    cWK = cr % 2; cWQ = cr // 2 % 2; cBK = cr // 4 % 2; cBQ = cr // 8;
    ep = U_ep[hp]; half = U_half[hp]; hash = U_hash[hp];
    mgw = U_mgw[hp]; egw = U_egw[hp]; mgb = U_mgb[hp]; egb = U_egb[hp]; phase = U_ph[hp]; pkey = U_pk[hp];
    hp -= 1;
}

proc make_null {
    hp += 1;
    U_hash[hp] = hash; U_move[hp] = 0; U_cap[hp] = 0; U_cr[hp] = cr; U_ep[hp] = ep; U_half[hp] = half;
    push_acc;
    if ep > 0 { hash -= Z[785 + (ep - 22) % 10]; ep = 0; }
    half = 0;                           # repetition checks stop at a null move
    side = 1 - side;
    if side == BLACK { hash += zside; } else { hash -= zside; }
}

proc unmake_null {
    accTop -= 1;
    side = 1 - side;
    ep = U_ep[hp]; half = U_half[hp]; hash = U_hash[hp];
    hp -= 1;
}

# ---------------------------------------------------------------- attacks
# Is square s attacked by side `by`? Sets ATK.
proc attacked s, by {
    ATK = 1;
    local b = 0;
    if $by == WHITE {
        if bd[$s - 9] == 1 or bd[$s - 11] == 1 { stop_this_script; }
    } else {
        if bd[$s + 9] == 7 or bd[$s + 11] == 7 { stop_this_script; }
        b = 6;
    }
    local i = 1;
    repeat 8 {
        if bd[$s + KNO[i]] == 2 + b { stop_this_script; }
        if bd[$s + KGO[i]] == 6 + b { stop_this_script; }
        i += 1;
    }
    i = 1;
    repeat 8 {
        local d = DIRS[i];
        local t = $s + d;
        until bd[t] != 0 { t += d; }
        local p = bd[t] - b;
        if p == 5 { stop_this_script; }
        if i <= 4 {
            if p == 3 { stop_this_script; }
        } elif p == 4 { stop_this_script; }
        i += 1;
    }
    ATK = 0;
}

proc in_check {
    attacked ksq[side + 1], 1 - side;
    INCHECK = ATK;
}

# After make(): did the side that just moved leave its king attacked?
proc moved_into_check {
    attacked ksq[2 - side], side;
    ILLEGAL = ATK;
}

# ---------------------------------------------------------------- move generation
%define ADDMV(f, t, p) mv[mtop] = MKMOVE(f, t, p); mtop += 1;

proc add_promos f, t {
    ADDMV($f, $t, 5)
    ADDMV($f, $t, 4)
    ADDMV($f, $t, 3)
    ADDMV($f, $t, 2)
}

# Pseudo-legal moves appended to mv from mtop. caps = 1: captures and all promotions only.
proc gen caps {
    local us = side;
    local them = 1 - side;
    local up = 10 - 20 * us;
    local own = 6 * us;
    local i = 1;
    repeat 64 {
        local s = MBX[i];
        local p = bd[s];
        if p > 0 and PC[p + 1] == us {
            local t = p - own;
            if t == PAWN {
                local r = (s - 22) // 10;
                if r == 6 - 5 * us {
                    if bd[s + up] == 0 { add_promos s, s + up; }
                    if PC[bd[s + up - 1] + 1] == them { add_promos s, s + up - 1; }
                    if PC[bd[s + up + 1] + 1] == them { add_promos s, s + up + 1; }
                } else {
                    if $caps == 0 and bd[s + up] == 0 {
                        ADDMV(s, s + up, 0)
                        if r == 1 + 5 * us and bd[s + 2 * up] == 0 { ADDMV(s, s + 2 * up, 0) }
                    }
                    if PC[bd[s + up - 1] + 1] == them or s + up - 1 == ep { ADDMV(s, s + up - 1, 0) }
                    if PC[bd[s + up + 1] + 1] == them or s + up + 1 == ep { ADDMV(s, s + up + 1, 0) }
                }
            } elif t == KNIGHT or t == KING {
                local k = 1;
                repeat 8 {
                    local dst = s + KNO[k];
                    if t == KING { dst = s + KGO[k]; }
                    local q = PC[bd[dst] + 1];
                    if q == them or (q == 2 and $caps == 0) { ADDMV(s, dst, 0) }
                    k += 1;
                }
            } else {
                k = 1;
                if t == ROOK { k = 5; }
                local n = 4;
                if t == QUEEN { n = 8; }
                repeat n {
                    local d = DIRS[k];
                    dst = s + d;
                    until bd[dst] != 0 {
                        if $caps == 0 { ADDMV(s, dst, 0) }
                        dst += d;
                    }
                    if PC[bd[dst] + 1] == them { ADDMV(s, dst, 0) }
                    k += 1;
                }
            }
        }
        i += 1;
    }
    if $caps == 1 { stop_this_script; }
    local home = 26 + 70 * us;
    if ksq[us + 1] != home { stop_this_script; }
    local ks = cWK;
    local qs = cWQ;
    if us == BLACK { ks = cBK; qs = cBQ; }
    if ks + qs == 0 { stop_this_script; }
    attacked home, them;
    if ATK == 1 { stop_this_script; }
    if ks == 1 and bd[home + 3] == ROOK + own and bd[home + 1] == 0 and bd[home + 2] == 0 {
        attacked home + 1, them;
        if ATK == 0 {
            attacked home + 2, them;
            if ATK == 0 { ADDMV(home, home + 2, 0) }
        }
    }
    if qs == 1 and bd[home - 4] == ROOK + own and bd[home - 1] == 0 and bd[home - 2] == 0 and bd[home - 3] == 0 {
        attacked home - 1, them;
        if ATK == 0 {
            attacked home - 2, them;
            if ATK == 0 { ADDMV(home, home - 2, 0) }
        }
    }
}

# Legal moves of the current position into LEGAL (used by the GUI and at the root).
list LEGAL;
proc gen_legal {
    delete LEGAL;
    local start = mtop;
    gen 0;
    local stop = mtop;
    local i = start;
    repeat stop - start {
        make mv[i];
        moved_into_check;
        if ILLEGAL == 0 { add mv[i] to LEGAL; }
        unmake;
        i += 1;
    }
    mtop = start;
}

# ---------------------------------------------------------------- move properties
proc is_capture m {
    local dst = TO($m);
    ISCAP = bd[dst] > 0 or (dst == ep and PT[bd[FROM($m)] + 1] == PAWN);
}

proc captured_type m {
    local dst = TO($m);
    if dst == ep and PT[bd[FROM($m)] + 1] == PAWN { CAPT = PAWN; } else { CAPT = PT[bd[dst] + 1]; }
}

# ---------------------------------------------------------------- static exchange evaluation
# The cheapest piece of side `stm` attacking square s, ignoring squares marked in GONE.
# Sets LVA_SQ (0 if none) and LVA_T.
proc lva s, stm {
    LVA_SQ = 0;
    local b = 6 * $stm;
    local p1 = $s + 9;
    local p2 = $s + 11;
    if $stm == WHITE { p1 = $s - 9; p2 = $s - 11; }
    if bd[p1] == 1 + b and GONE[p1] == 0 { LVA_SQ = p1; LVA_T = PAWN; stop_this_script; }
    if bd[p2] == 1 + b and GONE[p2] == 0 { LVA_SQ = p2; LVA_T = PAWN; stop_this_script; }
    local i = 1;
    repeat 8 {
        local t = $s + KNO[i];
        if bd[t] == 2 + b and GONE[t] == 0 { LVA_SQ = t; LVA_T = KNIGHT; stop_this_script; }
        i += 1;
    }
    # The first piece along each ray, looking through captured pieces.
    i = 1;
    repeat 8 {
        local d = DIRS[i];
        t = $s + d;
        until bd[t] != 0 and GONE[t] == 0 { t += d; }
        RAYSQ[i] = t;
        i += 1;
    }
    local best = 0;
    local best_t = 9;
    i = 1;
    repeat 8 {
        t = RAYSQ[i];
        local p = bd[t] - b;
        if p >= 3 and p <= 5 {
            if (p == 3 and i <= 4) or (p == 4 and i > 4) or p == 5 {
                if p < best_t { best_t = p; best = t; }
            }
        }
        i += 1;
    }
    if best > 0 { LVA_SQ = best; LVA_T = best_t; stop_this_script; }
    i = 1;
    repeat 8 {
        t = $s + KGO[i];
        if bd[t] == 6 + b and GONE[t] == 0 { LVA_SQ = t; LVA_T = KING; stop_this_script; }
        i += 1;
    }
}

# Does move m win at least thr centipawns once the exchange on its square is played out? SEEOK.
proc see m, thr {
    local from = FROM($m);
    local dst = TO($m);
    if PROMO($m) > 0 or (dst == ep and PT[bd[from] + 1] == PAWN) {
        SEEOK = $thr <= 0;
        stop_this_script;
    }
    local swap = SV[PT[bd[dst] + 1] + 1] - $thr;
    if swap < 0 { SEEOK = 0; stop_this_script; }
    swap = SV[PT[bd[from] + 1] + 1] - swap;
    if swap <= 0 { SEEOK = 1; stop_this_script; }
    delete GONE_LIST;
    GONE[from] = 1;
    add from to GONE_LIST;
    local stm = side;
    local result = 1;
    local going = 1;
    until going == 0 {
        stm = 1 - stm;
        lva dst, stm;
        if LVA_SQ == 0 {
            going = 0;
        } else {
            result = 1 - result;
            if LVA_T == KING {
                lva dst, 1 - stm;
                if LVA_SQ > 0 { result = 1 - result; }
                going = 0;
            } else {
                swap = SV[LVA_T + 1] - swap;
                if swap < result {
                    going = 0;
                } else {
                    GONE[LVA_SQ] = 1;
                    add LVA_SQ to GONE_LIST;
                }
            }
        }
    }
    local i = 1;
    repeat length GONE_LIST { GONE[GONE_LIST[i]] = 0; i += 1; }
    SEEOK = result;
}

# ---------------------------------------------------------------- draws
proc is_draw {
    DRAW = 1;
    if half >= 100 { stop_this_script; }
    if cnt[1] + cnt[7] + cnt[4] + cnt[10] + cnt[5] + cnt[11] == 0 and cnt[2] + cnt[3] + cnt[8] + cnt[9] <= 1 {
        stop_this_script;
    }
    local reach = hp;
    if half < reach { reach = half; }
    local back = 4;
    until back > reach {
        if U_hash[hp - back + 1] == hash { stop_this_script; }
        back += 2;
    }
    DRAW = 0;
}

%define HAS_NPM(c) (cnt[2 + 6 * (c)] + cnt[3 + 6 * (c)] + cnt[4 + 6 * (c)] + cnt[5 + 6 * (c)] > 0)

# ---------------------------------------------------------------- notation
proc move_text m {
    local from = SQ64[FROM($m)];
    local dst = SQ64[TO($m)];
    MOVE_TEXT = "abcdefgh"[from % 8 + 1] & (from // 8 + 1) & "abcdefgh"[dst % 8 + 1] & (dst // 8 + 1);
    if PROMO($m) > 0 { MOVE_TEXT &= " nbrq"[PROMO($m)]; }
}
