# search.gs - iterative deepening alpha-beta search (a port of engine/search.cpp, one thread).
#
# Scratch has no local variables in recursive custom blocks, so each call of nm (negamax) or qs
# (quiescence) takes the next "frame" fp, and everything that must survive a recursive call lives
# in lists indexed by fp (the macros below). Arguments ($ply, $cut, ...) are already per call.
# Results come back in RV. A *_body block can "return" with stop_this_script; the loop over moves
# calls a block per move, where stop_this_script means "next move" and DONE ends the loop
# (1 = beta cutoff, 2 = return RV from the node).
#
# Move lists live on one stack (mv/MS) from Fls[fp] to Fle[fp]; quiet and noisy moves tried at a
# node are kept on their own stacks (QT/NT) for the history updates.

%define MAXF 700

var stop_req = 0;
var node_limit = 0;
var hard_ms = "-1";
var soft_ms = "-1";
var max_depth = 64;
var t_start = 0;

list Fd; list Fa; list Fb; list Fpv; list Fic; list Fex; list Fhit; list Fts; list Ftm; list Ftd;
list Ftb; list Fttpv; list Ftc; list Fev; list Fimp; list Fbest; list Fbm; list Fmc; list Fsa;
list Fskip; list Fcnt; list Fls; list Fle; list Fi; list Fqb; list Fqc; list Fnb; list Fnc; list Fm;
list Fpc; list Fq; list Fext; list Fsc; list Fnd; list Fd2; list Fnodes; list Fdone; list Fhist;
list Fgn; list Fstand; list Fraw; list Flegal; list Fpb; list Fsb; list Frw;

%define DEPTH Fd[fp]
%define ALPHA Fa[fp]
%define BETA Fb[fp]
%define PVN Fpv[fp]
%define INCK Fic[fp]
%define EXCL Fex[fp]
%define HIT Fhit[fp]
%define TTS Fts[fp]
%define TTM Ftm[fp]
%define TTD Ftd[fp]
%define TTB Ftb[fp]
%define TTPV Fttpv[fp]
%define TTC Ftc[fp]
%define EV Fev[fp]
%define IMP Fimp[fp]
%define BEST Fbest[fp]
%define BM Fbm[fp]
%define MC Fmc[fp]
%define SA Fsa[fp]
%define SKIPQ Fskip[fp]
%define CNTR Fcnt[fp]
%define LS Fls[fp]
%define LE Fle[fp]
%define IDX Fi[fp]
%define QB Fqb[fp]
%define QC Fqc[fp]
%define NB Fnb[fp]
%define NC Fnc[fp]
%define CMOVE Fm[fp]
%define CPIECE Fpc[fp]
%define CQUIET Fq[fp]
%define CEXT Fext[fp]
%define CSC Fsc[fp]
%define CND Fnd[fp]
%define CD Fd2[fp]
%define CNB Fnodes[fp]
%define DONE Fdone[fp]
%define CHIST Fhist[fp]
%define CGN Fgn[fp]
%define STAND Fstand[fp]
%define RAW Fraw[fp]
%define LEGALN Flegal[fp]
%define PB Fpb[fp]
%define SB Fsb[fp]
%define RAWE Frw[fp]

list SS_eval; list SS_move; list SS_excl; list SS_piece; list SS_to; list SS_k1; list SS_k2;
list SS_dext; list SS_ttpv;
list PVT;
list PVL;
list HI;
list CPH;
list CMV;
list CH0; list CH1; list CH2; list CH3;
list CHSTART = [0, 4, 7, 10];
list RN;
list LMR;
list STAB = [2, 1.4, 1.1, 0.9, 0.8, 0.75];
list TK; list TM; list TS; list TE; list TD; list TB; list TG; list TP;
list QT; list NT;

%define SCORE_TT 1073741824
%define GOOD_NOISY 268435456
%define SCORE_KILLER 134217728
%define TO_TABLE(s, ply) ((s) + (ply) * (((s) >= TB_BOUND) - ((s) <= -TB_BOUND)))
%define FROM_TABLE(s, ply) ((s) - (ply) * (((s) >= TB_BOUND) - ((s) <= -TB_BOUND)))
%define CH_ID(pp) (((pp) >= 4) + ((pp) >= 7) + ((pp) >= 10))

# ---------------------------------------------------------------- setup
# The engine's defaults, from its SPSA run of 6,000 game pairs at 8+0.08 (November 2026).
proc set_tunables {
    QsFutility = 157; RazorBase = 197; RazorMul = 255; RfpDepth = 8; RfpMargin = 77;
    NmpBase = 4; NmpDepthDiv = 4; NmpEvalDiv = 195; ProbcutMargin = 200; LmpBase = 4;
    FutBase = 101; FutMul = 122; HistPrune = 3063; SeeQuiet = 26; SeeNoisy = 89;
    SingularMul = 20; DoubleExt = 25; LmrBase = 81; LmrDiv = 225; LmrHistDiv = 7968;
    BonusMul = 176; BonusSub = 108; BonusMax = 1613; BonusMargin = 82; AspWindow = 18;
}

proc search_init buckets {
    set_tunables;
    delete Fd; delete Fa; delete Fb; delete Fpv; delete Fic; delete Fex; delete Fhit; delete Fts;
    delete Ftm; delete Ftd; delete Ftb; delete Fttpv; delete Ftc; delete Fev; delete Fimp; delete Fbest;
    delete Fbm; delete Fmc; delete Fsa; delete Fskip; delete Fcnt; delete Fls; delete Fle; delete Fi;
    delete Fqb; delete Fqc; delete Fnb; delete Fnc; delete Fm; delete Fpc; delete Fq; delete Fext;
    delete Fsc; delete Fnd; delete Fd2; delete Fnodes; delete Fdone; delete Fhist; delete Fgn;
    delete Fstand; delete Fraw; delete Flegal; delete Fpb; delete Fsb; delete Frw;
    repeat MAXF {
        add 0 to Fd; add 0 to Fa; add 0 to Fb; add 0 to Fpv; add 0 to Fic; add 0 to Fex; add 0 to Fhit;
        add 0 to Fts; add 0 to Ftm; add 0 to Ftd; add 0 to Ftb; add 0 to Fttpv; add 0 to Ftc; add 0 to Fev;
        add 0 to Fimp; add 0 to Fbest; add 0 to Fbm; add 0 to Fmc; add 0 to Fsa; add 0 to Fskip;
        add 0 to Fcnt; add 0 to Fls; add 0 to Fle; add 0 to Fi; add 0 to Fqb; add 0 to Fqc; add 0 to Fnb;
        add 0 to Fnc; add 0 to Fm; add 0 to Fpc; add 0 to Fq; add 0 to Fext; add 0 to Fsc; add 0 to Fnd;
        add 0 to Fd2; add 0 to Fnodes; add 0 to Fdone; add 0 to Fhist; add 0 to Fgn; add 0 to Fstand;
        add 0 to Fraw; add 0 to Flegal; add 0 to Fpb; add 0 to Fsb; add 0 to Frw;
    }
    delete SS_eval; delete SS_move; delete SS_excl; delete SS_piece; delete SS_to; delete SS_k1;
    delete SS_k2; delete SS_dext; delete SS_ttpv;
    repeat MAXPLY + 12 {
        add EVAL_NONE to SS_eval; add 0 to SS_move; add 0 to SS_excl; add 0 to SS_piece; add 0 to SS_to;
        add 0 to SS_k1; add 0 to SS_k2; add 0 to SS_dext; add 0 to SS_ttpv;
    }
    delete PVT; delete PVL;
    repeat 130 * 131 { add 0 to PVT; }
    repeat 132 { add 0 to PVL; }
    delete RN;
    repeat 4096 { add 0 to RN; }
    delete QT; delete NT;
    repeat 20000 { add 0 to QT; add 0 to NT; }
    # LMR table: base / 100 + ln(depth) ln(moves) / (div / 100), as initLmr().
    delete LMR;
    local d = 0;
    repeat 64 {
        local m = 0;
        repeat 64 {
            if d == 0 or m == 0 { add 0 to LMR; } else {
                add floor(LmrBase / 100 + ln(d) * ln(m) / (LmrDiv / 100)) to LMR;
            }
            m += 1;
        }
        d += 1;
    }
    NBK = $buckets;
    delete TK; delete TM; delete TS; delete TE; delete TD; delete TB; delete TG; delete TP;
    repeat NBK * 2 {
        add 0 to TK; add 0 to TM; add 0 to TS; add 0 to TE; add 0 to TD; add 0 to TB; add 0 to TG; add 0 to TP;
    }
    clear_history;
    tt_gen = 0;
}

proc clear_history {
    delete HI; delete CPH; delete CMV; delete CH0; delete CH1; delete CH2; delete CH3;
    repeat 8192 { add 0 to HI; }
    repeat 5824 { add 0 to CPH; }
    repeat 832 { add 0 to CMV; }
    delete PCORR;
    repeat 32768 { add 0 to PCORR; }
    repeat 196608 { add 0 to CH0; add 0 to CH1; add 0 to CH2; add 0 to CH3; }
}

proc clear_hash {
    local i = 1;
    repeat NBK * 2 { TK[i] = 0; i += 1; }
    clear_history;
}

# ---------------------------------------------------------------- transposition table
proc tt_probe key {
    local b = ($key % NBK) * 2 + 1;
    local s = 0;
    if TK[b] == $key { s = b; } elif TK[b + 1] == $key { s = b + 1; } else { T_HIT = 0; stop_this_script; }
    T_HIT = 1; T_MOVE = TM[s]; T_SCORE = TS[s]; T_EVAL = TE[s]; T_DEPTH = TD[s]; T_BOUND = TB[s]; T_PV = TP[s];
}

proc tt_store key, m, score, ev, depth, bound, pv {
    local d = $depth;
    if d > 255 { d = 255; } elif d < 0 { d = 0; }
    local mm = $m;
    local e = $ev;
    local g = tt_gen % 32;
    local b = ($key % NBK) * 2 + 1;
    local target = 0;
    if TK[b] == $key { target = b; } elif TK[b + 1] == $key { target = b + 1; }
    if target > 0 {
        # Keep a much deeper result for this position unless the new one is exact.
        if $bound != BOUND_EXACT and d + 3 < TD[target] and TG[target] == g { stop_this_script; }
        if mm == 0 { mm = TM[target]; }
        if e == EVAL_NONE { e = TE[target]; }
    } else {
        local v1 = -1000000000;
        if TK[b] != 0 { v1 = TD[b] - 8 * ((tt_gen - TG[b]) % 32); }
        local v2 = -1000000000;
        if TK[b + 1] != 0 { v2 = TD[b + 1] - 8 * ((tt_gen - TG[b + 1]) % 32); }
        target = b;
        if v2 < v1 { target = b + 1; }
    }
    TK[target] = $key; TM[target] = mm; TS[target] = $score; TE[target] = e; TD[target] = d;
    TB[target] = $bound; TG[target] = g; TP[target] = $pv;
}

# ---------------------------------------------------------------- statistics
proc count_node {
    nodes += 1;
    if nodes % check_every == 0 {
        if stop_req == 1 { stopflag = 1; }
        if hard_ms >= 0 and NOW_MS >= hard_ms { stopflag = 1; }
    }
    if node_limit > 0 and nodes >= node_limit { stopflag = 1; }
}

proc ch_get id, i {
    if $id == 0 { CHV = CH0[$i]; } elif $id == 1 { CHV = CH1[$i]; } elif $id == 2 { CHV = CH2[$i]; } else { CHV = CH3[$i]; }
}

# Statistics drift towards the bonus and saturate around +-16384.
# v moved towards the bonus, saturating around +-16384. Sets GV.
proc gravity v, bonus {
    local t = $v * abs($bonus) / 16384;
    TRUNC(t)
    GV = $v + $bonus - t;
    if GV > 16000 { GV = 16000; } elif GV < -16000 { GV = -16000; }
}

# min(mul * depth - sub, max): how much a cutoff at this depth teaches. Sets STATV.
proc stat_bonus depth {
    STATV = BonusMul * $depth - BonusSub;
    if STATV > BonusMax { STATV = BonusMax; }
}

proc ch_grav id, i, bonus {
    ch_get $id, $i;
    gravity CHV, $bonus;
    if $id == 0 { CH0[$i] = GV; } elif $id == 1 { CH1[$i] = GV; } elif $id == 2 { CH2[$i] = GV; } else { CH3[$i] = GV; }
}

# The continuation-history rows of the moves one and two plies back.
proc set_cont ply {
    local pp = SS_piece[$ply + 4];
    C1ID = CH_ID(pp);
    C1OFF = ((pp - CHSTART[C1ID + 1]) * 64 + SS_to[$ply + 4]) * 768;
    pp = SS_piece[$ply + 3];
    C2ID = CH_ID(pp);
    C2OFF = ((pp - CHSTART[C2ID + 1]) * 64 + SS_to[$ply + 3]) * 768;
}

# Needs set_cont for this ply first. Sets QSV.
proc quiet_score m, piece {
    local t = SQ64[TO($m)];
    local idx = ($piece - 1) * 64 + t + 1;
    QSV = HI[side * 4096 + SQ64[FROM($m)] * 64 + t + 1];
    ch_get C1ID, C1OFF + idx;
    QSV += CHV;
    ch_get C2ID, C2OFF + idx;
    QSV += CHV;
}

proc update_quiet m, piece, ply, bonus {
    set_cont $ply;
    local t = SQ64[TO($m)];
    local idx = ($piece - 1) * 64 + t + 1;
    local k = side * 4096 + SQ64[FROM($m)] * 64 + t + 1;
    gravity HI[k], $bonus;
    HI[k] = GV;
    ch_grav C1ID, C1OFF + idx, $bonus;
    ch_grav C2ID, C2OFF + idx, $bonus;
}

proc grav_cph m, bonus {
    captured_type $m;
    local k = (bd[FROM($m)] * 64 + SQ64[TO($m)]) * 7 + CAPT + 1;
    gravity CPH[k], $bonus;
    CPH[k] = GV;
}

# ---------------------------------------------------------------- move ordering
proc score_moves ls, le, ttm, ply {
    set_cont $ply;
    local counter = CMV[SS_piece[$ply + 4] * 64 + SS_to[$ply + 4] + 1];
    local k1 = SS_k1[$ply + 5];
    local k2 = SS_k2[$ply + 5];
    local i = $ls;
    repeat $le - $ls {
        local m = mv[i];
        local piece = bd[FROM(m)];
        if m == $ttm {
            MS[i] = SCORE_TT;
        } else {
            is_capture m;
            local pr = PROMO(m);
            if ISCAP == 1 or pr > 0 {
                if pr > 0 and pr != QUEEN {
                    MS[i] = -GOOD_NOISY - 100000;
                } else {
                    captured_type m;
                    local value = CPH[(piece * 64 + SQ64[TO(m)]) * 7 + CAPT + 1] / 32;
                    TRUNC(value)
                    value += 10 * SV[CAPT + 1];
                    if pr > 0 { value += 8000; }
                    see m, 0;
                    if SEEOK == 1 { MS[i] = GOOD_NOISY + value; } else { MS[i] = value - GOOD_NOISY; }
                }
            } elif m == k1 {
                MS[i] = SCORE_KILLER;
            } elif m == k2 {
                MS[i] = SCORE_KILLER - 1;
            } elif m == counter {
                MS[i] = SCORE_KILLER - 2;
            } else {
                quiet_score m, piece;
                MS[i] = QSV;
            }
        }
        i += 1;
    }
}

# Moves the best scored move of mv[i .. le - 1] to i. Sets PM.
proc pick_next i, le {
    local best = $i;
    local bs = MS[$i];
    local j = $i + 1;
    repeat $le - $i - 1 {
        if MS[j] > bs { best = j; bs = MS[j]; }
        j += 1;
    }
    PM = mv[best];
    if best != $i {
        mv[best] = mv[$i]; mv[$i] = PM;
        MS[best] = MS[$i]; MS[$i] = bs;
    }
}

proc set_move ply, m, piece {
    SS_move[$ply + 5] = $m;
    SS_piece[$ply + 5] = $piece;
    if $m == 0 { SS_to[$ply + 5] = 0; } else { SS_to[$ply + 5] = SQ64[TO($m)]; }
}

proc update_pv ply, m {
    local o = $ply * 130 + 1;
    local c = o + 130;
    local n = PVL[$ply + 2];
    PVT[o] = $m;
    local k = 0;
    repeat n { PVT[o + 1 + k] = PVT[c + k]; k += 1; }
    PVL[$ply + 1] = n + 1;
}

# ---------------------------------------------------------------- correction history
# How far searches have found the static eval to be off, for positions with the same pawns and
# side to move, in 1/256ths of a centipawn (at most 32cp either way). The engine indexes it with a
# hash of the pawn bitboards; here pkey, the sum of the pawns' Zobrist keys, plays that part.
list PCORR;

%define CORR_INDEX ((pkey % 16384) + side * 16384 + 1)

# raw + the correction, kept inside the tablebase bounds. Sets CORRV.
proc correct raw {
    local c = PCORR[CORR_INDEX] / 256;
    TRUNC(c)
    CORRV = $raw + c;
    if CORRV > TB_BOUND - 1 { CORRV = TB_BOUND - 1; } elif CORRV < 1 - TB_BOUND { CORRV = 1 - TB_BOUND; }
}

proc update_correction depth, diff {
    local k = CORR_INDEX;
    local weight = $depth + 1;
    if weight > 16 { weight = 16; }
    weight = weight // 2 + 1;                                       # learn slowly: one search says little
    local v = (PCORR[k] * (256 - weight) + $diff * 256 * weight) / 256;
    TRUNC(v)
    if v > 8192 { v = 8192; } elif v < -8192 { v = -8192; }
    PCORR[k] = v;
}

# ---------------------------------------------------------------- quiescence search
proc qs alpha, beta, ply {
    fp += 1;
    Fls[fp] = mtop;
    qs_body $alpha, $beta, $ply;
    mtop = Fls[fp];
    fp -= 1;
}

proc qs_body alpha, beta, ply {
    PVL[$ply + 1] = 0;
    count_node;
    if stopflag == 1 { RV = 0; stop_this_script; }
    is_draw;
    if DRAW == 1 { RV = 0; stop_this_script; }
    in_check;
    INCK = INCHECK;
    if $ply >= MAXPLY - 1 {
        if INCK == 1 { RV = 0; } else { evaluate; RV = EVAL; }
        stop_this_script;
    }
    PVN = 0;
    if $beta - $alpha > 1 { PVN = 1; }
    tt_probe hash;
    HIT = T_HIT; TTS = 0; TTM = 0; TTB = 0; TTPV = 0;
    if T_HIT == 1 {
        TTS = FROM_TABLE(T_SCORE, $ply); TTM = T_MOVE; TTB = T_BOUND; TTPV = T_PV;
        if PVN == 0 and ((TTS >= $beta and HAS_LOWER(TTB)) or (TTS < $beta and HAS_UPPER(TTB))) {
            RV = TTS; stop_this_script;
        }
    }
    ALPHA = $alpha;
    BEST = -MATE; STAND = -MATE; RAW = EVAL_NONE;
    if INCK == 0 {
        if T_HIT == 1 and T_EVAL != EVAL_NONE { RAW = T_EVAL; } else { evaluate; RAW = EVAL; }
        correct RAW;
        STAND = CORRV;
        if HIT == 1 and ((TTS > STAND and HAS_LOWER(TTB)) or (TTS <= STAND and HAS_UPPER(TTB))) { STAND = TTS; }
        if STAND >= $beta {
            if HIT == 0 { tt_store hash, 0, TO_TABLE(STAND, $ply), RAW, 0, BOUND_LOWER, PVN; }
            RV = STAND; stop_this_script;
        }
        if STAND > ALPHA { ALPHA = STAND; }
        BEST = STAND;
    }
    gen 1 - INCK;                       # in check, every escape must be tried
    LE = mtop;
    score_moves LS, LE, TTM, $ply;
    LEGALN = 0; BM = 0;
    IDX = LS; DONE = 0;
    until IDX >= LE or DONE > 0 { qs_move $beta, $ply; IDX += 1; }
    if DONE == 2 { stop_this_script; }
    if INCK == 1 and LEGALN == 0 { RV = -MATE + $ply; stop_this_script; }
    q_bound = BOUND_UPPER;
    if BEST >= $beta { q_bound = BOUND_LOWER; }
    q_pv = 0;
    if PVN == 1 or TTPV == 1 { q_pv = 1; }
    tt_store hash, BM, TO_TABLE(BEST, $ply), RAW, 0, q_bound, q_pv;
    RV = BEST;
}

proc qs_move beta, ply {
    pick_next IDX, LE;
    CMOVE = PM;
    if INCK == 0 {
        q_pr = PROMO(CMOVE);
        if q_pr > 0 and q_pr != QUEEN { stop_this_script; }
        if q_pr == 0 {
            captured_type CMOVE;
            q_fut = STAND + SV[CAPT + 1] + QsFutility;
            if q_fut <= ALPHA {                                       # can't get back to alpha
                if q_fut > BEST { BEST = q_fut; }
                stop_this_script;
            }
        }
        see CMOVE, 0;
        if SEEOK == 0 { stop_this_script; }                                   # loses material
    }
    CPIECE = bd[FROM(CMOVE)];
    make CMOVE;
    moved_into_check;
    if ILLEGAL == 1 { unmake; stop_this_script; }
    LEGALN += 1;
    set_move $ply, CMOVE, CPIECE;
    qs -$beta, -ALPHA, $ply + 1;
    CSC = -RV;
    unmake;
    if stopflag == 1 { RV = 0; DONE = 2; stop_this_script; }
    if CSC > BEST {
        BEST = CSC;
        if CSC > ALPHA {
            BM = CMOVE;
            if PVN == 1 { update_pv $ply, CMOVE; }
            if CSC >= $beta { DONE = 1; stop_this_script; }
            ALPHA = CSC;
        }
    }
}

# ---------------------------------------------------------------- main search
proc nm depth, alpha, beta, ply, cut {
    fp += 1;
    Fls[fp] = mtop; Fqb[fp] = qtop; Fnb[fp] = ntop;
    nm_body $depth, $alpha, $beta, $ply, $cut;
    mtop = Fls[fp]; qtop = Fqb[fp]; ntop = Fnb[fp];
    fp -= 1;
}

proc nm_body depth, alpha, beta, ply, cut {
    PVL[$ply + 1] = 0;
    DEPTH = $depth; ALPHA = $alpha; BETA = $beta;
    PVN = 0;
    if $beta - $alpha > 1 { PVN = 1; }
    in_check;
    INCK = INCHECK;
    if INCHECK == 1 and $ply < 2 * rootDepth { DEPTH += 1; }      # the network never saw these positions
    if DEPTH <= 0 { qs ALPHA, BETA, $ply; stop_this_script; }
    count_node;
    if stopflag == 1 { RV = 0; stop_this_script; }
    if PVN == 1 and $ply + 1 > selDepth { selDepth = $ply + 1; }
    if $ply > 0 {
        is_draw;
        if DRAW == 1 { RV = 0; stop_this_script; }
        if $ply >= MAXPLY - 1 {
            if INCK == 1 { RV = 0; } else { evaluate; RV = EVAL; }
            stop_this_script;
        }
        if -MATE + $ply > ALPHA { ALPHA = -MATE + $ply; }          # a shorter mate is already known
        if MATE - $ply - 1 < BETA { BETA = MATE - $ply - 1; }
        if ALPHA >= BETA { RV = ALPHA; stop_this_script; }
    }

    EXCL = SS_excl[$ply + 5];
    HIT = 0; TTS = 0; TTM = 0; TTD = 0; TTB = 0; n_ttpv = 0; n_tteval = EVAL_NONE;
    if EXCL == 0 {
        tt_probe hash;
        if T_HIT == 1 {
            HIT = 1; TTS = FROM_TABLE(T_SCORE, $ply); TTM = T_MOVE; TTD = T_DEPTH; TTB = T_BOUND;
            n_ttpv = T_PV; n_tteval = T_EVAL;
        }
    }
    if $ply == 0 and res_best != 0 and TTM == 0 { TTM = res_best; }
    TTC = 0;
    if TTM != 0 { is_capture TTM; if ISCAP == 1 { TTC = 1; } }
    # Positions that have been on a principal variation are likely to matter again.
    if EXCL != 0 {
        TTPV = SS_ttpv[$ply + 5];
    } else {
        TTPV = 0;
        if PVN == 1 or n_ttpv == 1 { TTPV = 1; }
    }
    SS_ttpv[$ply + 5] = TTPV;

    if PVN == 0 and HIT == 1 and TTD >= DEPTH and ((TTS >= BETA and HAS_LOWER(TTB)) or (TTS < BETA and HAS_UPPER(TTB))) {
        if TTM != 0 and TTS >= BETA and TTC == 0 and PROMO(TTM) == 0 {
            stat_bonus DEPTH;
            update_quiet TTM, bd[FROM(TTM)], $ply, STATV;
        }
        if half < 90 { RV = TTS; stop_this_script; }
    }

    # The position's own evaluation, before searching any moves, nudged by the correction history.
    RAWE = EVAL_NONE;
    if INCK == 1 {
        SS_eval[$ply + 5] = EVAL_NONE;
        EV = EVAL_NONE;
    } elif EXCL != 0 {
        EV = SS_eval[$ply + 5];                                     # same position, worked out already
    } else {
        if HIT == 1 and n_tteval != EVAL_NONE { RAWE = n_tteval; } else { evaluate; RAWE = EVAL; }
        correct RAWE;
        SS_eval[$ply + 5] = CORRV;
        EV = CORRV;
        if HIT == 1 and ((TTS > EV and HAS_LOWER(TTB)) or (TTS <= EV and HAS_UPPER(TTB))) { EV = TTS; }
        if HIT == 0 { tt_store hash, 0, 0, RAWE, 0, BOUND_NONE, TTPV; }
    }
    # Is our position better than two plies ago? If so, pruning can be bolder.
    IMP = 0;
    if INCK == 0 {
        if SS_eval[$ply + 3] != EVAL_NONE {
            if SS_eval[$ply + 5] > SS_eval[$ply + 3] { IMP = 1; }
        } elif SS_eval[$ply + 1] != EVAL_NONE {
            if SS_eval[$ply + 5] > SS_eval[$ply + 1] { IMP = 1; }
        } else {
            IMP = 1;
        }
    }

    if PVN == 0 and INCK == 0 and EXCL == 0 {
        # Razoring: hopelessly below alpha, so only captures could help.
        if DEPTH <= 3 and EV + RazorBase + RazorMul * DEPTH <= ALPHA {
            qs ALPHA, ALPHA + 1, $ply;
            if RV <= ALPHA { stop_this_script; }
        }
        # Reverse futility: so far above beta at low depth that the opponent can't catch up.
        if DEPTH <= RfpDepth and EV < TB_BOUND and EV - RfpMargin * (DEPTH - IMP) >= BETA { RV = EV; stop_this_script; }
        # Null move: if passing still beats beta, a real move almost certainly would too.
        if DEPTH >= 3 and EV >= BETA and SS_eval[$ply + 5] >= BETA and SS_move[$ply + 4] != 0 and BETA > -TB_BOUND and HAS_NPM(side) {
            n_r = (EV - BETA) // NmpEvalDiv;
            if n_r > 3 { n_r = 3; }
            n_r += NmpBase + DEPTH // NmpDepthDiv;
            set_move $ply, 0, 0;
            make_null;
            nm DEPTH - n_r, -BETA, -BETA + 1, $ply + 1, 1 - $cut;
            unmake_null;
            if stopflag == 1 { RV = 0; stop_this_script; }
            if -RV >= BETA {
                if -RV >= TB_BOUND { RV = BETA; } else { RV = -RV; }
                stop_this_script;
            }
        }
        # ProbCut: a capture that beats beta by a wide margin in a shallow search is very likely
        # to beat beta in a full one.
        PB = BETA + ProbcutMargin;
        if DEPTH >= 5 and abs(BETA) < TB_BOUND and not (HIT == 1 and TTD >= DEPTH - 3 and TTS < PB) {
            mtop = LS;
            gen 1;
            LE = mtop;
            n_pt = 0;
            if TTC == 1 { n_pt = TTM; }
            score_moves LS, LE, n_pt, $ply;
            IDX = LS; DONE = 0;
            until IDX >= LE or DONE > 0 { nm_probcut $ply, $cut; IDX += 1; }
            if DONE == 2 { stop_this_script; }
            mtop = LS;
        }
    }

    # No stored best move to try first: this node is probably less important than it looks.
    if EXCL == 0 and DEPTH >= 4 and TTM == 0 and (PVN == 1 or $cut == 1) { DEPTH -= 1; }

    mtop = LS;
    gen 0;
    LE = mtop;
    score_moves LS, LE, TTM, $ply;
    QC = 0; NC = 0; BEST = -MATE; MC = 0; SA = ALPHA; BM = 0; SKIPQ = 0;
    CNTR = CMV[SS_piece[$ply + 4] * 64 + SS_to[$ply + 4] + 1];
    IDX = LS; DONE = 0;
    until IDX >= LE or DONE > 0 { nm_move $ply, $cut; IDX += 1; }
    if DONE == 2 { stop_this_script; }

    if MC == 0 {                                                    # checkmate or stalemate
        if EXCL != 0 { RV = ALPHA; } elif INCK == 1 { RV = -MATE + $ply; } else { RV = 0; }
        stop_this_script;
    }
    if BEST >= BETA { nm_learn $ply; }
    n_bound = BOUND_UPPER;
    if BEST >= BETA { n_bound = BOUND_LOWER; } elif BEST > SA { n_bound = BOUND_EXACT; }
    # Teach the correction history how far off the static eval was, when the result says so: a
    # fail high only shows the eval was too low, a fail low only that it was too high.
    if INCK == 0 and EXCL == 0 and RAWE != EVAL_NONE and abs(BEST) < TB_BOUND {
        n_quiet_best = 1;
        if BM != 0 {
            is_capture BM;
            if ISCAP == 1 or PROMO(BM) > 0 { n_quiet_best = 0; }
        }
        if n_quiet_best == 1 and not (n_bound == BOUND_LOWER and BEST <= SS_eval[$ply + 5]) and not (n_bound == BOUND_UPPER and BEST >= SS_eval[$ply + 5]) {
            update_correction DEPTH, BEST - RAWE;
        }
    }
    if EXCL == 0 {
        tt_store hash, BM, TO_TABLE(BEST, $ply), RAWE, DEPTH, n_bound, TTPV;
    }
    RV = BEST;
}

proc nm_probcut ply, cut {
    pick_next IDX, LE;
    CMOVE = PM;
    if PROMO(CMOVE) > 0 and PROMO(CMOVE) != QUEEN { stop_this_script; }
    see CMOVE, PB - SS_eval[$ply + 5];
    if SEEOK == 0 { stop_this_script; }
    CPIECE = bd[FROM(CMOVE)];
    make CMOVE;
    moved_into_check;
    if ILLEGAL == 1 { unmake; stop_this_script; }
    set_move $ply, CMOVE, CPIECE;
    qs -PB, -PB + 1, $ply + 1;
    CSC = -RV;
    if CSC >= PB { nm DEPTH - 4, -PB, -PB + 1, $ply + 1, 1 - $cut; CSC = -RV; }
    unmake;
    if stopflag == 1 { RV = 0; DONE = 2; stop_this_script; }
    if CSC >= PB {
        tt_store hash, CMOVE, TO_TABLE(CSC, $ply), RAWE, DEPTH - 3, BOUND_LOWER, TTPV;
        RV = CSC; DONE = 2;
    }
}

proc nm_move ply, cut {
    pick_next IDX, LE;
    CMOVE = PM;
    if CMOVE == EXCL { stop_this_script; }
    is_capture CMOVE;
    CQUIET = 0;
    if ISCAP == 0 and PROMO(CMOVE) == 0 { CQUIET = 1; }
    if SKIPQ == 1 and CQUIET == 1 { stop_this_script; }
    CPIECE = bd[FROM(CMOVE)];
    if CQUIET == 1 {
        set_cont $ply;
        quiet_score CMOVE, CPIECE;
        CHIST = QSV;
    } else {
        captured_type CMOVE;
        CHIST = CPH[(CPIECE * 64 + SQ64[TO(CMOVE)]) * 7 + CAPT + 1];
    }
    CGN = 0;
    if CQUIET == 0 and (CMOVE == TTM or MS[IDX] >= GOOD_NOISY) { CGN = 1; }

    # Pruning: skip moves that are very unlikely to matter (never before one move is searched).
    if $ply > 0 and BEST > -TB_BOUND and HAS_NPM(side) {
        n_d = DEPTH;
        if n_d > 63 { n_d = 63; }
        n_m = MC + 1;
        if n_m > 63 { n_m = 63; }
        n_lmrd = DEPTH - 1 - LMR[n_d * 64 + n_m + 1];
        if n_lmrd < 0 { n_lmrd = 0; }
        if CQUIET == 1 {
            if DEPTH <= 8 and MC >= (LmpBase + DEPTH * DEPTH) // (2 - IMP) { SKIPQ = 1; stop_this_script; }
            if INCK == 0 and n_lmrd <= 8 and SS_eval[$ply + 5] + FutBase + FutMul * n_lmrd <= ALPHA { stop_this_script; }
            if n_lmrd <= 4 and CHIST < -HistPrune * DEPTH { stop_this_script; }
            see CMOVE, -SeeQuiet * n_lmrd * n_lmrd;
            if SEEOK == 0 { stop_this_script; }
        } elif DEPTH <= 8 {
            see CMOVE, -SeeNoisy * DEPTH;
            if SEEOK == 0 { stop_this_script; }
        }
    }

    # Singular extension: if every other move is clearly worse than the stored best move, that
    # move deserves a deeper look.
    CEXT = 0;
    if $ply > 0 and CMOVE == TTM and EXCL == 0 and DEPTH >= 8 and HAS_LOWER(TTB) and TTD >= DEPTH - 3 and abs(TTS) < TB_BOUND and $ply < 2 * rootDepth {
        SB = TTS - SingularMul * DEPTH // 10;
        SS_excl[$ply + 5] = CMOVE;
        nm (DEPTH - 1) // 2, SB - 1, SB, $ply, $cut;
        SS_excl[$ply + 5] = 0;
        if stopflag == 1 { RV = 0; DONE = 2; stop_this_script; }
        if RV < SB {
            CEXT = 1;
            if PVN == 0 and RV < SB - DoubleExt and SS_dext[$ply + 4] < 8 { CEXT = 2; }
        } elif SB >= BETA {
            RV = SB; DONE = 2; stop_this_script;                    # several moves beat beta: cut now
        } elif TTS >= BETA {
            CEXT = -2;                                              # another move beats beta too: look less
        } elif $cut == 1 {
            CEXT = -1;
        }
    }
    SS_dext[$ply + 5] = SS_dext[$ply + 4];
    if CEXT == 2 { SS_dext[$ply + 5] += 1; }

    make CMOVE;
    moved_into_check;
    if ILLEGAL == 1 { unmake; stop_this_script; }
    MC += 1;
    set_move $ply, CMOVE, CPIECE;
    CNB = nodes;
    in_check;
    n_gc = INCHECK;
    CND = DEPTH - 1 + CEXT;
    CSC = -MATE;
    if DEPTH >= 2 and MC > 1 + PVN and (CQUIET == 1 or CGN == 0) {
        # Late moves are probably bad: try them shallower, and re-search if they surprise us.
        n_d = DEPTH;
        if n_d > 63 { n_d = 63; }
        n_m = MC;
        if n_m > 63 { n_m = 63; }
        n_red = LMR[n_d * 64 + n_m + 1] + 1 - IMP - PVN + $cut;
        if TTPV == 1 and PVN == 0 { n_red -= 1; }                  # was on a principal variation: look closer
        if CMOVE == SS_k1[$ply + 5] or CMOVE == SS_k2[$ply + 5] or CMOVE == CNTR { n_red -= 1; }
        if n_gc == 1 { n_red -= 1; }
        if TTC == 1 and CQUIET == 1 { n_red += 1; }
        if CQUIET == 1 { n_h = CHIST / LmrHistDiv; } else { n_h = CHIST / 5000; }
        TRUNC(n_h)
        n_red -= n_h;
        n_cap = CND;
        if n_cap < 1 { n_cap = 1; }
        CD = CND - n_red;
        if CD > n_cap { CD = n_cap; }
        if CD < 1 { CD = 1; }
        nm CD, -ALPHA - 1, -ALPHA, $ply + 1, 1;
        CSC = -RV;
        if CSC > ALPHA and CD < CND {
            # The reduced search beat alpha. Far above the best so far: look one ply deeper;
            # barely above it: one ply shallower is enough.
            n_adj = 0;
            if CSC > BEST + 40 + 2 * CND { n_adj = 1; }
            if CSC < BEST + 8 { n_adj -= 1; }
            CND += n_adj;
            if CD < CND {
                nm CND, -ALPHA - 1, -ALPHA, $ply + 1, 1 - $cut;
                CSC = -RV;
            }
        }
    } elif PVN == 0 or MC > 1 {
        nm CND, -ALPHA - 1, -ALPHA, $ply + 1, 1 - $cut;
        CSC = -RV;
    }
    if PVN == 1 and (MC == 1 or (CSC > ALPHA and ($ply == 0 or CSC < BETA))) {
        nm CND, -BETA, -ALPHA, $ply + 1, 0;
        CSC = -RV;
    }
    unmake;
    if stopflag == 1 { RV = 0; DONE = 2; stop_this_script; }
    if $ply == 0 {
        n_k = SQ64[FROM(CMOVE)] * 64 + SQ64[TO(CMOVE)] + 1;
        RN[n_k] += nodes - CNB;
    }
    if CSC > BEST {
        BEST = CSC;
        if CSC > ALPHA {
            BM = CMOVE;
            if PVN == 1 { update_pv $ply, CMOVE; }
            if CSC >= BETA { DONE = 1; stop_this_script; }
            ALPHA = CSC;
        }
    }
    if CQUIET == 1 {
        if QC < 64 { QT[qtop] = CMOVE; qtop += 1; QC += 1; }
    } elif NC < 32 {
        NT[ntop] = CMOVE; ntop += 1; NC += 1;
    }
}

# Learn from the cutoff: reward the move that caused it, penalise the ones tried before it.
proc nm_learn ply {
    if BEST > BETA + BonusMargin { stat_bonus DEPTH + 1; } else { stat_bonus DEPTH; }   # a convincing cutoff teaches more
    local bonus = STATV;
    is_capture BM;
    local k = 0;
    if ISCAP == 0 and PROMO(BM) == 0 {
        if SS_k1[$ply + 5] != BM {
            SS_k2[$ply + 5] = SS_k1[$ply + 5];
            SS_k1[$ply + 5] = BM;
        }
        CMV[SS_piece[$ply + 4] * 64 + SS_to[$ply + 4] + 1] = BM;
        update_quiet BM, bd[FROM(BM)], $ply, bonus;
        repeat QC {
            local q = QT[QB + k];
            update_quiet q, bd[FROM(q)], $ply, -bonus;
            k += 1;
        }
    } else {
        grav_cph BM, bonus;
    }
    k = 0;
    repeat NC {
        grav_cph NT[NB + k], -bonus;
        k += 1;
    }
}

# ---------------------------------------------------------------- iterative deepening
proc prepare_search {
    nodes = 0; stopflag = 0; tt_gen += 1; fp = 0; qtop = 1; ntop = 1; mtop = 1;
    t_start = days_since_2000();
    acc_reset;
    local i = 1;
    repeat MAXPLY + 12 {
        SS_eval[i] = EVAL_NONE; SS_move[i] = 0; SS_excl[i] = 0; SS_piece[i] = 0; SS_to[i] = 0;
        SS_k1[i] = 0; SS_k2[i] = 0; SS_dext[i] = 0; SS_ttpv[i] = 0;
        i += 1;
    }
    i = 1;
    repeat 4096 { RN[i] = 0; i += 1; }
    i = 1;
    repeat 132 { PVL[i] = 0; i += 1; }
    res_best = 0; res_score = 0; res_depth = 0; res_book = 0; selDepth = 0;
}

proc search_root depth {
    rootDepth = $depth;
    selDepth = 0;
    local window = AspWindow;
    local a = -MATE;
    local b = MATE;
    if $depth >= 4 {                                                # expect a score near the last one
        a = last_score - window;
        if a < -MATE { a = -MATE; }
        b = last_score + window;
        if b > MATE { b = MATE; }
    }
    local going = 1;
    until going == 0 {
        nm $depth, a, b, 0, 0;
        it_score = RV;
        if stopflag == 1 {
            going = 0;
        } elif it_score <= a {
            b = (a + b) / 2;
            TRUNC(b)
            a = it_score - window;
            if a < -MATE { a = -MATE; }
        } elif it_score >= b {
            b = it_score + window;
            if b > MATE { b = MATE; }
        } else {
            going = 0;
        }
        if going == 1 {
            window += window // 2;
            if window > 1000 { a = -MATE; b = MATE; }
        }
    }
}

# Stop sooner when the best move has been stable and took most of the effort, and think longer
# when it keeps changing or the score is falling.
proc time_check {
    local best_now = res_best;
    if best_now == last_best {
        stability += 1;
        if stability > 10 { stability = 10; }
    } else {
        stability = 0;
    }
    if soft_ms >= 0 {
        local share = 0;
        if nodes > 0 { share = RN[SQ64[FROM(best_now)] * 64 + SQ64[TO(best_now)] + 1] / nodes; }
        local effort = 2 - 1.5 * share;
        if effort > 1.6 { effort = 1.6; } elif effort < 0.5 { effort = 0.5; }
        local falling = 1;
        if idepth > 1 {
            falling = 1 + (last_score - it_score) / 120;
            if falling > 1.6 { falling = 1.6; } elif falling < 0.85 { falling = 0.85; }
        }
        local st = stability;
        if st > 5 { st = 5; }
        local scale = STAB[st + 1] * effort * falling;
        if NOW_MS >= soft_ms * scale { id_done = 1; }
        if abs(it_score) >= MATE_BOUND and idepth >= (MATE - abs(it_score)) + 4 { id_done = 1; }
    }
    last_score = it_score;
    last_best = best_now;
}

# The opening book: a weighted random pick among the most played moves. Sets BOOK_MOVE.
proc book_probe {
    BOOK_MOVE = 0;
    local key = hash;
    if ep > 0 { key -= Z[785 + (ep - 22) % 10]; }
    local idx = key in book_key;
    if idx == 0 { stop_this_script; }
    local text = book_moves[idx] & " ";
    delete BOOK_UCI; delete BOOK_W;
    local tok = "";
    local k = 1;
    repeat length text {
        local c = text[k];
        if c == ":" {
            add tok to BOOK_UCI; tok = "";
        } elif c == " " {
            if tok != "" { add tok + 0 to BOOK_W; }
            tok = "";
        } else {
            tok &= c;
        }
        k += 1;
    }
    local total = 0;
    k = 1;
    repeat length BOOK_W { total += BOOK_W[k]; k += 1; }
    local r = random(1, total);
    k = 1;
    local pick = "";
    repeat length BOOK_W {
        if pick == "" {
            r -= BOOK_W[k];
            if r <= 0 { pick = BOOK_UCI[k]; }
        }
        k += 1;
    }
    k = 1;
    repeat length LEGAL {
        move_text LEGAL[k];
        if MOVE_TEXT == pick { BOOK_MOVE = LEGAL[k]; }
        k += 1;
    }
}
list BOOK_UCI;
list BOOK_W;
list book_key = file ```data/book_key.txt```;
list book_moves = file ```data/book_moves.txt```;

# Search the current position within the limits soft_ms / hard_ms (-1 = none), max_depth and
# node_limit (0 = none). Leaves the move in res_best. Runs one depth per frame so the screen can
# show progress (and other scripts can ask it to stop).
nowarp proc engine_think use_book {
    prepare_search;
    mtop = 1;
    gen_legal;
    if length LEGAL == 0 { stop_this_script; }
    if $use_book == 1 {
        book_probe;
        if BOOK_MOVE != 0 { res_best = BOOK_MOVE; res_book = 1; stop_this_script; }
    }
    last_score = 0; stability = 0; last_best = 0;
    idepth = 1; id_done = 0;
    until id_done == 1 or idepth > max_depth {
        search_root idepth;
        # A partly finished depth is only trusted if it found a best move at the root.
        if PVL[1] > 0 {
            res_best = PVT[1];
            if stopflag == 0 { res_score = it_score; res_depth = idepth; }
        }
        if stopflag == 1 {
            id_done = 1;
        } else {
            report_iteration;
            time_check;
            idepth += 1;
        }
    }
    if res_best == 0 { res_best = LEGAL[1]; }
}
