# tests.gs - self-checks run from the browser console through broadcasts (see tools/README).
#   test_perft  : TEST_IN holds "fen|depth" lines; TEST_OUT gets "nodes ms" per line.
#   test_eval   : evaluates data/test_fens with the network and the classic eval.
#   test_search : TEST_IN holds "fen|depth"; TEST_OUT gets "move score nodes ms".

list TEST_IN;
list TEST_OUT;
list test_fens = file ```data/test_fens.txt```;
list test_evals = file ```data/test_evals.txt```;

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
}

on "test_eval" {
    delete TEST_OUT;
    i = 1;
    repeat length test_fens {
        set_fen test_fens[i];
        accTop = 0; AOK[1] = 0;
        nnue_eval;
        net = EVAL;
        classic_eval;
        add net & " " & test_evals[i] & " " & EVAL to TEST_OUT;
        i += 1;
    }
    # Evaluate after a few moves made incrementally, against a fresh refresh.
    set_startpos;
    accTop = 0; AOK[1] = 0;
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
    accTop = 0; AOK[1] = 0;
    nnue_eval;
    add "incremental " & inc & " fresh " & EVAL to TEST_OUT;
    t0 = days_since_2000();
    repeat 2000 { AOK[1] = 0; nnue_eval; }
    add "2000 refresh+evals ms " & round((days_since_2000() - t0) * 86400000) to TEST_OUT;
    add "done" to TEST_OUT;
    test_count = length TEST_OUT;
}

on "test_search" {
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
}

on "test_bench" {
    delete TEST_OUT;
    set_fen "r1bq1rk1/1p1nbppp/p1p1pn2/3p4/2PP4/2N2NP1/PPQ1PPBP/R1B2RK1 w - - 0 9";
    accTop = 0; AOK[1] = 0;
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
