# tests.gs - self-checks run from the browser console through broadcasts (see tools/README).
#   test_perft  : TEST_IN holds "fen|depth" lines; TEST_OUT gets "nodes ms" per line.
#   test_eval   : evaluates data/test_fens with the network and the classic eval.
#   test_search : TEST_IN holds "fen|depth"; TEST_OUT gets "move score nodes ms".

list TEST_IN;
list TEST_OUT;
list test_fens = file ```data/test_fens.txt```;

proc perft depth {
    fp += 1;
    Fls[fp] = mtop;
    gen 0;
    Fle[fp] = mtop;
    Fi[fp] = Fls[fp];
    Fsc[fp] = 0;
    repeat Fle[fp] - Fls[fp] {
        make mv[Fi[fp]];
        moved_into_check;
        if ILLEGAL == 0 {
            if $depth <= 1 { Fsc[fp] += 1; } else { perft $depth - 1; Fsc[fp] += PR; }
        }
        unmake;
        Fi[fp] += 1;
    }
    PR = Fsc[fp];
    mtop = Fls[fp];
    fp -= 1;
}

proc split_test_line line {
    local k = 1;
    T_FEN = "";
    T_ARG = "";
    local part = 1;
    repeat length $line {
        if $line[k] == "|" { part = 2; } elif part == 1 { T_FEN &= $line[k]; } else { T_ARG &= $line[k]; }
        k += 1;
    }
}

on "test_perft" {
    testing = 1;
    delete TEST_OUT;
    i = 1;
    repeat length TEST_IN {
        split_test_line TEST_IN[i];
        set_fen T_FEN;
        mtop = 1; fp = 0;
        t0 = days_since_2000();
        perft T_ARG + 0;
        add PR & " " & round((days_since_2000() - t0) * 86400000) to TEST_OUT;
        i += 1;
    }
    add "done" to TEST_OUT;
    test_count = length TEST_OUT;
    testing = 0;
}

on "test_eval" {
    testing = 1;
    delete TEST_OUT;
    i = 1;
    repeat length test_fens {
        set_fen test_fens[i];
        acc_reset;
        nnue_eval;
        net = EVAL;
        classic_eval;
        add net & " " & test_evals[i] & " " & EVAL to TEST_OUT;
        i += 1;
    }
    # Evaluate after a few moves made incrementally, against a fresh refresh.
    set_startpos;
    acc_reset;
    nnue_eval;
    mtop = 1;
    gen_legal;
    make LEGAL[5];
    gen_legal;
    make LEGAL[9];
    gen_legal;
    make LEGAL[3];
    nnue_eval;
    inc = EVAL;
    acc_reset;
    nnue_eval;
    add "incremental " & inc & " fresh " & EVAL to TEST_OUT;
    t0 = days_since_2000();
    repeat 2000 { acc_reset; nnue_eval; }
    add "2000 refresh+evals ms " & round((days_since_2000() - t0) * 86400000) to TEST_OUT;
    add "done" to TEST_OUT;
    test_count = length TEST_OUT;
    testing = 0;
}

on "test_search" {
    testing = 1;
    delete TEST_OUT;
    i = 1;
    repeat length TEST_IN {
        split_test_line TEST_IN[i];
        set_fen T_FEN;
        soft_ms = -1; hard_ms = -1; max_depth = T_ARG + 0; node_limit = 0;
        engine_think 0;
        move_text res_best;
        add MOVE_TEXT & " " & res_score & " " & nodes & " " & round(NOW_MS) & " d" & res_depth to TEST_OUT;
        i += 1;
    }
    add "done" to TEST_OUT;
    test_count = length TEST_OUT;
    testing = 0;
}

on "test_bench" {
    testing = 1;
    delete TEST_OUT;
    set_fen "r1bq1rk1/1p1nbppp/p1p1pn2/3p4/2PP4/2N2NP1/PPQ1PPBP/R1B2RK1 w - - 0 9";
    acc_reset;
    nnue_eval;
    t0 = days_since_2000();
    repeat 2000 { nnue_eval; }
    add "nnue_eval (no update) us " & round((days_since_2000() - t0) * 86400000000 / 2000) to TEST_OUT;
    mtop = 1;
    gen_legal;
    t0 = days_since_2000();
    repeat 2000 { make LEGAL[3]; nnue_eval; unmake; }
    add "make+update+eval+unmake us " & round((days_since_2000() - t0) * 86400000000 / 2000) to TEST_OUT;
    t0 = days_since_2000();
    repeat 2000 { make LEGAL[3]; unmake; }
    add "make+unmake us " & round((days_since_2000() - t0) * 86400000000 / 2000) to TEST_OUT;
    t0 = days_since_2000();
    repeat 2000 { mtop = 1; gen 0; }
    add "gen us " & round((days_since_2000() - t0) * 86400000000 / 2000) to TEST_OUT;
    t0 = days_since_2000();
    repeat 2000 { mtop = 1; gen 0; score_moves 1, mtop, 0, 0; }
    add "gen+score us " & round((days_since_2000() - t0) * 86400000000 / 2000) to TEST_OUT;
    t0 = days_since_2000();
    repeat 2000 { in_check; }
    add "in_check us " & round((days_since_2000() - t0) * 86400000000 / 2000) to TEST_OUT;
    t0 = days_since_2000();
    repeat 2000 { tt_probe hash; }
    add "tt_probe us " & round((days_since_2000() - t0) * 86400000000 / 2000) to TEST_OUT;
    add "done" to TEST_OUT;
    test_count = length TEST_OUT;
    testing = 0;
}

# Load the position in dbg_fen into the GUI (for testing the board).
on "dbg_fen" {
    set_fen dbg_fen;
    delete GAME_UCI;
    sel = 0; dragging = 0; promo_from = 0;
    delete TARGETS;
    info_depth = 0;
    set_status;
    redraw;
}
var dbg_fen = 0;

# TEST_IN holds "fen|uci uci ...". Plays the moves, evaluating after each one with the first layer
# updated move by move, then replays them evaluating each position from scratch; TEST_OUT gets
# "ok n" or the two eval lists when they differ (king moves across buckets, castling, captures,
# en passant and promotions all go through different update paths).
list INC_MOVES;
list INC_A;
list INC_B;

proc play_uci text {
    mtop = 1;
    gen_legal;
    PLAYED = 0;
    local k = 1;
    repeat length LEGAL {
        move_text LEGAL[k];
        if MOVE_TEXT == $text and PLAYED == 0 { PLAYED = LEGAL[k]; }
        k += 1;
    }
    if PLAYED != 0 { make PLAYED; }
}

on "test_incr" {
    testing = 1;
    run_incr_tests;
    testing = 0;
}

proc run_incr_tests {
    delete TEST_OUT;
    i = 1;
    repeat length TEST_IN {
        split_test_line TEST_IN[i];
        delete INC_MOVES;
        tok = "";
        k = 1;
        repeat length T_ARG {
            if T_ARG[k] == " " { if tok != "" { add tok to INC_MOVES; } tok = ""; } else { tok &= T_ARG[k]; }
            k += 1;
        }
        if tok != "" { add tok to INC_MOVES; }
        delete INC_A; delete INC_B;
        bad = "";
        set_fen T_FEN;
        acc_reset;
        nnue_eval;
        if length INC_MOVES == 1 and INC_MOVES[1] + 0 > 0 {
            # A number: that many random legal moves (or until the game ends).
            plies = INC_MOVES[1] + 0;
            delete INC_MOVES;
            repeat plies {
                mtop = 1;
                gen_legal;
                if length LEGAL > 0 {
                    pick = LEGAL[random(1, length LEGAL)];
                    move_text pick;
                    add MOVE_TEXT to INC_MOVES;
                    make pick;
                    nnue_eval;
                    add EVAL to INC_A;
                }
            }
        } else {
            k = 1;
            repeat length INC_MOVES {
                play_uci INC_MOVES[k];
                if PLAYED == 0 and bad == "" { bad = INC_MOVES[k]; }
                nnue_eval;
                add EVAL to INC_A;
                k += 1;
            }
        }
        set_fen T_FEN;
        k = 1;
        repeat length INC_MOVES {
            play_uci INC_MOVES[k];
            acc_reset;
            nnue_eval;
            add EVAL to INC_B;
            k += 1;
        }
        same = 1;
        k = 1;
        repeat length INC_A { if INC_A[k] != INC_B[k] { same = 0; } k += 1; }
        if bad != "" { add "illegal " & bad to TEST_OUT; }
        elif same == 1 { add "ok " & length INC_A to TEST_OUT; }
        else {
            line_a = ""; line_b = "";
            k = 1;
            repeat length INC_A { line_a &= INC_A[k] & " "; line_b &= INC_B[k] & " "; k += 1; }
            moves = "";
            k = 1;
            repeat length INC_MOVES { moves &= INC_MOVES[k] & " "; k += 1; }
            add "DIFF inc " & line_a & "| fresh " & line_b & "| moves " & moves to TEST_OUT;
        }
        i += 1;
    }
    add "done" to TEST_OUT;
    test_count = length TEST_OUT;
    testing = 0;
}
