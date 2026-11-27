# gui.gs - the board on the stage: drawing with pen and stamps, mouse input, buttons, game flow.
#
# Everything is redrawn from scratch (erase_all, then stamps and pen strokes) whenever something
# changes. The sprite itself stays hidden except while a piece is being dragged.

list font_chars = file ```data/font_chars.txt```;
list font_start = file ```data/font_start.txt```;
list font_len = file ```data/font_len.txt```;
list font_seg = file ```data/font_seg.txt```;
list TARGETS;
list GAME_UCI;
list PV_LINES;
list TIMES = ["1", "3", "10", "30"];
# The positions engine/main.cpp's bench searches.
list BENCH_FENS = [
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1"
];
list BENCH_SAVE;

%define SQ 40
%define BX0 -230
%define BY0 -160
%define PANEL_X 98
%define COL_TEXT "#ece6da"
%define COL_DIM "#a59d90"
%define COL_ACCENT "#e0455f"
%define COL_BTN "#4b4641"
%define COL_BTN_ON "#7a3442"

# ---------------------------------------------------------------- text
# Draws str with its bottom-left corner at (x, y); each grid unit is s pixels.
proc draw_text str, x, y, s, color {
    set_pen_color $color;
    local ps = $s * 1.05;
    if ps < 1 { ps = 1; }
    set_pen_size ps;
    local cx = $x;
    local k = 1;
    repeat length $str {
        local c = $str[k];
        if c != " " {
            local idx = c in font_chars;
            if idx > 0 {
                local seg = (font_start[idx] - 1) * 4;
                repeat font_len[idx] {
                    pen_up;
                    goto cx + font_seg[seg + 1] * $s, $y + font_seg[seg + 2] * $s;
                    pen_down;
                    goto cx + font_seg[seg + 3] * $s, $y + font_seg[seg + 4] * $s;
                    seg += 4;
                }
                pen_up;
            }
        }
        cx += 6 * $s;
        k += 1;
    }
}

proc draw_text_centered str, x, y, s, color {
    draw_text $str, $x - (length $str * 6 - 2) * $s / 2, $y, $s, $color;
}

# A pill-shaped button centred at (x, y).
proc draw_button label, x, y, w, active {
    if $active == 1 { set_pen_color COL_BTN_ON; } else { set_pen_color COL_BTN; }
    set_pen_size 19;
    pen_up;
    goto $x - $w / 2 + 9, $y;
    pen_down;
    goto $x + $w / 2 - 9, $y;
    pen_up;
    draw_text_centered $label, $x, $y - 3.5, 1.1, COL_TEXT;
}

# ---------------------------------------------------------------- board geometry
proc square_xy s {
    local sq = SQ64[$s];
    local f = sq % 8;
    local r = sq // 8;
    if flip == 1 { f = 7 - f; r = 7 - r; }
    SX = BX0 + SQ / 2 + SQ * f;
    SY = BY0 + SQ / 2 + SQ * r;
}

# The mailbox square under the mouse, or 0.
proc square_at x, y {
    local f = floor(($x - BX0) / SQ);
    local r = floor(($y - BY0) / SQ);
    SQ_AT = 0;
    if f >= 0 and f <= 7 and r >= 0 and r <= 7 {
        if flip == 1 { f = 7 - f; r = 7 - r; }
        SQ_AT = 22 + f + 10 * r;
    }
}

proc stamp_at s, costume {
    square_xy $s;
    switch_costume $costume;
    goto SX, SY;
    stamp;
}

# ---------------------------------------------------------------- drawing
proc draw_board {
    local i = 1;
    repeat 64 {
        local s = MBX[i];
        local sq = SQ64[s];
        if (sq % 8 + sq // 8) % 2 == 0 { stamp_at s, "sq_dark"; } else { stamp_at s, "sq_light"; }
        i += 1;
    }
    # Coordinates along the bottom and left edges, in the other square colour.
    i = 0;
    repeat 8 {
        local col = "#ead9b9";
        if i % 2 == 1 { col = "#a87d5c"; }
        if flip == 1 {
            draw_text "hgfedcba"[i + 1], BX0 + SQ * i + 31, BY0 + 3, 0.85, col;
            draw_text 8 - i, BX0 + 3, BY0 + SQ * i + 31, 0.85, col;
        } else {
            draw_text "abcdefgh"[i + 1], BX0 + SQ * i + 31, BY0 + 3, 0.85, col;
            draw_text i + 1, BX0 + 3, BY0 + SQ * i + 31, 0.85, col;
        }
        i += 1;
    }
    if hp > 0 and U_move[hp] != 0 {
        stamp_at FROM(U_move[hp]), "sq_last";
        stamp_at TO(U_move[hp]), "sq_last";
    }
    if sel > 0 { stamp_at sel, "sq_sel"; }
    in_check;
    if INCHECK == 1 { stamp_at ksq[side + 1], "sq_check"; }
    i = 1;
    repeat 64 {
        s = MBX[i];
        if bd[s] > 0 and not (dragging == 1 and s == sel) { stamp_at s, bd[s]; }
        i += 1;
    }
    i = 1;
    repeat length TARGETS {
        if bd[TARGETS[i]] > 0 { stamp_at TARGETS[i], "ring"; } else { stamp_at TARGETS[i], "dot"; }
        i += 1;
    }
    if promo_from > 0 { draw_promo_picker; }
}

proc draw_promo_picker {
    # Four choices in a column from the promotion square towards the middle of the board.
    square_xy promo_to;
    local x = SX;
    local y = SY;
    local dir = -1;
    if y < 0 { dir = 1; }
    set_pen_color "#f4efe6";
    set_pen_size 44;
    pen_up;
    goto x, y;
    pen_down;
    goto x, y + dir * SQ * 3;
    pen_up;
    local k = 0;
    repeat 4 {
        switch_costume 5 - k + 6 * side;
        goto x, y + dir * SQ * k;
        stamp;
        k += 1;
    }
}

proc format_score sc {
    if abs($sc) >= MATE_BOUND {
        local n = (MATE - abs($sc) + 1) // 2;
        if $sc > 0 { SCORE_TEXT = "#" & n; } else { SCORE_TEXT = "-#" & n; }
    } else {
        local a = abs($sc);
        local frac = a % 100;
        if frac < 10 { frac = "0" & frac; }
        if $sc < 0 { SCORE_TEXT = "-"; } else { SCORE_TEXT = "+"; }
        SCORE_TEXT &= (a // 100) & "." & frac;
    }
}

proc format_count n {
    if $n >= 1000000 { COUNT_TEXT = round($n / 100000) / 10 & "M"; }
    elif $n >= 1000 { COUNT_TEXT = round($n / 100) / 10 & "K"; }
    else { COUNT_TEXT = round($n); }
}

proc draw_panel {
    local cx = PANEL_X + 68;
    draw_text_centered "RUBY", cx, 150, 2.6, COL_ACCENT;
    if use_nnue == 1 { draw_text_centered net_name & " - TURBOWARP", cx, 136, 1, COL_DIM; }
    else { draw_text_centered "CLASSIC EVAL - SCRATCH", cx, 136, 1, COL_DIM; }
    draw_text_centered status1, cx, 112, 1.2, COL_TEXT;
    draw_text_centered status2, cx, 98, 1.2, COL_TEXT;
    if info_depth > 0 {
        draw_text "DEPTH " & info_depth, PANEL_X, 76, 1.1, COL_DIM;
        draw_text info_score, PANEL_X + 136 - length info_score * 6.6, 76, 1.1, COL_TEXT;
        draw_text "NODES " & info_nodes, PANEL_X, 63, 1.1, COL_DIM;
        draw_text info_nps & "/S", PANEL_X + 136 - (length info_nps + 2) * 6.6, 63, 1.1, COL_DIM;
        local i = 1;
        local lines = length PV_LINES;
        if lines > 3 { lines = 3; }
        repeat lines {
            draw_text PV_LINES[i], PANEL_X, 63 - 13 * i, 1.1, COL_TEXT;
            i += 1;
        }
    } elif info_book == 1 {
        draw_text "OPENING BOOK", PANEL_X, 76, 1.1, COL_DIM;
    }
    if length GAME_UCI > 0 {
        draw_text "LAST " & GAME_UCI[length GAME_UCI], PANEL_X, -2, 1.1, COL_DIM;
        draw_text "MOVE " & (length GAME_UCI + 1) // 2, PANEL_X + 80, -2, 1.1, COL_DIM;
    }
    draw_button "NEW GAME", PANEL_X + 33, -40, 66, 0;
    draw_button "FLIP", PANEL_X + 103, -40, 66, 0;
    draw_button "UNDO", PANEL_X + 33, -64, 66, 0;
    draw_button "MOVE NOW", PANEL_X + 103, -64, 66, thinking;
    local who = "WHITE";
    if you_play == 1 { who = "BLACK"; } elif you_play == 2 { who = "BOTH"; }
    draw_button "YOU " & who, PANEL_X + 33, -88, 66, 0;
    draw_button "TIME " & TIMES[time_idx] & "S", PANEL_X + 103, -88, 66, 0;
    if benching == 1 { draw_button "STOP", PANEL_X + 33, -112, 66, 1; }
    else { draw_button "BENCH", PANEL_X + 33, -112, 66, 0; }
    draw_text_centered bench_text, PANEL_X + 103, -115.5, 1.1, COL_DIM;
    draw_text_centered "DRAG OR CLICK A PIECE", cx, -138, 0.95, COL_DIM;
    draw_text_centered "TO MOVE IT", cx, -150, 0.95, COL_DIM;
    if use_nnue == 0 {
        draw_text_centered "FASTER AND STRONGER", cx, -164, 0.95, COL_DIM;
        draw_text_centered "IN TURBOWARP", cx, -176, 0.95, COL_DIM;
    }
}

proc redraw {
    erase_all;
    draw_board;
    draw_panel;
}

# ---------------------------------------------------------------- game state
proc set_status {
    status1 = ""; status2 = "";
    mtop = 1;
    gen_legal;
    in_check;
    game_over = 1;
    local mover = "WHITE";
    if side == BLACK { mover = "BLACK"; }
    if length LEGAL == 0 {
        if INCHECK == 1 {
            status1 = "CHECKMATE";
            if side == WHITE { status2 = "BLACK WINS"; } else { status2 = "WHITE WINS"; }
        } else {
            status1 = "STALEMATE"; status2 = "DRAW";
        }
    } elif half >= 100 {
        status1 = "DRAW"; status2 = "50-MOVE RULE";
    } elif cnt[1] + cnt[7] + cnt[4] + cnt[10] + cnt[5] + cnt[11] == 0 and cnt[2] + cnt[3] + cnt[8] + cnt[9] <= 1 {
        status1 = "DRAW"; status2 = "NO MATING MATERIAL";
    } else {
        repetitions;
        if REPS >= 2 {
            status1 = "DRAW"; status2 = "REPETITION";
        } else {
            game_over = 0;
            if thinking == 1 {
                status1 = "RUBY IS THINKING";
            } elif you_play == 2 or side == you_play {
                status1 = "YOUR MOVE";
            } else {
                status1 = "RUBY TO MOVE";
            }
            status2 = mover & " TO PLAY";
            if INCHECK == 1 { status2 = mover & " IN CHECK"; }
        }
    }
}

# How many times the current position occurred before (same side to move).
proc repetitions {
    REPS = 0;
    local back = 2;
    local reach = hp;
    if half < reach { reach = half; }
    until back > reach {
        if U_hash[hp - back + 1] == hash { REPS += 1; }
        back += 2;
    }
}

proc gui_play m {
    move_text $m;
    add MOVE_TEXT to GAME_UCI;
    make $m;
    acc_reset;
    sel = 0; dragging = 0; promo_from = 0;
    delete TARGETS;
    set_status;
}

proc gui_undo {
    if hp == 0 { stop_this_script; }
    unmake;
    delete GAME_UCI[length GAME_UCI];
    acc_reset;
}

proc new_game {
    set_startpos;
    delete GAME_UCI;
    sel = 0; dragging = 0; promo_from = 0;
    delete TARGETS;
    info_depth = 0; info_book = 0;
    delete PV_LINES;
    clear_hash;
    flip = 0;
    if you_play == 1 { flip = 1; }
    set_status;
}

# Legal destinations of the piece on square s into TARGETS.
proc select_square s {
    sel = $s;
    delete TARGETS;
    mtop = 1;
    gen_legal;
    local i = 1;
    repeat length LEGAL {
        if FROM(LEGAL[i]) == $s and (TO(LEGAL[i]) in TARGETS) == 0 { add TO(LEGAL[i]) to TARGETS; }
        i += 1;
    }
}

# Try to move the selected piece to square t (asks for the piece when a pawn promotes).
proc try_move t {
    if ($t in TARGETS) == 0 { stop_this_script; }
    local i = 1;
    local found = 0;
    repeat length LEGAL {
        if FROM(LEGAL[i]) == sel and TO(LEGAL[i]) == $t and found == 0 { found = LEGAL[i]; }
        i += 1;
    }
    if found == 0 { stop_this_script; }
    if PROMO(found) > 0 {
        promo_from = sel; promo_to = $t; dragging = 0;
        delete TARGETS;
        stop_this_script;
    }
    gui_play found;
}

# ---------------------------------------------------------------- engine
proc report_iteration {
    info_depth = idepth;
    local sc = it_score;
    if side == BLACK { sc = -sc; }
    format_score sc;
    info_score = SCORE_TEXT;
    format_count nodes;
    info_nodes = COUNT_TEXT;
    local ms = NOW_MS;
    if ms < 1 { ms = 1; }
    format_count nodes * 1000 / ms;
    info_nps = COUNT_TEXT;
    delete PV_LINES;
    local line = "";
    local i = 1;
    repeat PVL[1] {
        move_text PVT[i];
        if length line + length MOVE_TEXT + 1 > 21 { add line to PV_LINES; line = ""; }
        if line != "" { line &= " "; }
        line &= MOVE_TEXT;
        i += 1;
    }
    if line != "" { add line to PV_LINES; }
    redraw;
}

on "engine_go" {
    stop_req = 0;
    abort_think = 0;
    hard_ms = TIMES[time_idx] * 1000;
    soft_ms = hard_ms * 0.45;
    max_depth = MAXPLY - 1;
    node_limit = 0;
    info_book = 0;
    engine_think 1;
    if res_book == 1 { info_book = 1; info_depth = 0; delete PV_LINES; }
    thinking = 0;
    if abort_think == 0 and res_best != 0 { gui_play res_best; } else { set_status; }
    redraw;
}

# The engine's bench: each position searched to a fixed depth from empty tables, so the total node
# count is the same on every run of the same build (a check that nothing changed), and the speed is
# nodes over search time. The game is put back afterwards by replaying its moves.
on "bench_go" {
    stop_req = 0;
    abort_think = 0;
    delete BENCH_SAVE;
    bi = 1;
    repeat hp { add U_move[bi] to BENCH_SAVE; bi += 1; }
    bench_depth = 9;
    if use_nnue == 0 { bench_depth = 6; }
    soft_ms = -1; hard_ms = -1; max_depth = bench_depth; node_limit = 0;
    bench_nodes = 0;
    bench_ms = 0;
    info_book = 0;
    bi = 1;
    repeat length BENCH_FENS {
        if abort_think == 0 {
            bench_text = "POS " & bi & "/" & length BENCH_FENS;
            status1 = "BENCHMARK";
            status2 = "DEPTH " & bench_depth & " POSITION " & bi;
            set_fen BENCH_FENS[bi];
            clear_hash;
            info_depth = 0;
            delete PV_LINES;
            redraw;
            engine_think 0;
            bench_nodes += nodes;
            bench_ms += NOW_MS;
        }
        bi += 1;
    }
    set_startpos;
    bi = 1;
    repeat length BENCH_SAVE { make BENCH_SAVE[bi]; acc_reset; bi += 1; }
    acc_reset;
    clear_hash;
    info_depth = 0;
    delete PV_LINES;
    benching = 0;
    thinking = 0;
    set_status;
    if abort_think == 0 {
        if bench_ms < 1 { bench_ms = 1; }
        format_count bench_nodes * 1000 / bench_ms;
        bench_text = COUNT_TEXT & " N/S";
        if game_over == 0 {
            status1 = COUNT_TEXT & " NODES/S";
            status2 = bench_nodes & " NODES " & round(bench_ms / 100) / 10 & "S";
        }
    } else {
        bench_text = "STOPPED";
    }
    abort_think = 0;
    redraw;
}

# ---------------------------------------------------------------- input
proc click_panel x, y {
    local col = 0;
    if $x >= PANEL_X and $x <= PANEL_X + 66 { col = 1; }
    if $x >= PANEL_X + 70 and $x <= PANEL_X + 136 { col = 2; }
    local row = 0;
    if abs($y + 40) <= 10 { row = 1; }
    if abs($y + 64) <= 10 { row = 2; }
    if abs($y + 88) <= 10 { row = 3; }
    if abs($y + 112) <= 10 { row = 4; }
    if col == 0 or row == 0 { stop_this_script; }
    # Any button stops a running bench (and does nothing else).
    if benching == 1 { stop_req = 1; abort_think = 1; stop_this_script; }
    if row == 1 and col == 1 {
        pending = "new";
    } elif row == 1 and col == 2 {
        flip = 1 - flip;
    } elif row == 2 and col == 1 {
        pending = "undo";
    } elif row == 2 and col == 2 {
        if thinking == 1 { stop_req = 1; } else { pending = "go"; }
    } elif row == 3 and col == 1 {
        you_play = (you_play + 1) % 3;
        flip = 0;
        if you_play == 1 { flip = 1; }
    } elif row == 3 and col == 2 {
        time_idx = time_idx % length TIMES + 1;
    } elif row == 4 and col == 1 {
        pending = "bench";
    }
    if thinking == 1 and pending != "" { stop_req = 1; abort_think = 1; }
}

proc mouse_pressed x, y {
    if $x >= PANEL_X - 4 { click_panel $x, $y; stop_this_script; }
    if thinking == 1 or game_over == 1 { stop_this_script; }
    if you_play != 2 and side != you_play { stop_this_script; }
    square_at $x, $y;
    local s = SQ_AT;
    if promo_from > 0 {
        # A click on one of the four offered pieces, or anywhere else to cancel.
        square_xy promo_to;
        local k = floor(abs($y - SY) / SQ + 0.5);
        local dir = -1;
        if SY < 0 { dir = 1; }
        if abs($x - SX) <= SQ / 2 and k <= 3 and ($y - SY) * dir >= -SQ / 2 {
            local i = 1;
            repeat length LEGAL {
                if FROM(LEGAL[i]) == promo_from and TO(LEGAL[i]) == promo_to and PROMO(LEGAL[i]) == 5 - k {
                    gui_play LEGAL[i];
                    stop_this_script;
                }
                i += 1;
            }
        }
        promo_from = 0;
        sel = 0;
        delete TARGETS;
        stop_this_script;
    }
    if s == 0 { sel = 0; delete TARGETS; stop_this_script; }
    if sel > 0 and (s in TARGETS) > 0 {
        try_move s;
        stop_this_script;
    }
    if bd[s] > 0 and PC[bd[s] + 1] == side {
        select_square s;
        dragging = 1;
        drag_piece = bd[s];
        stop_this_script;
    }
    sel = 0;
    delete TARGETS;
}

proc mouse_released x, y {
    if dragging == 0 { stop_this_script; }
    dragging = 0;
    square_at $x, $y;
    if SQ_AT != sel and SQ_AT > 0 and (SQ_AT in TARGETS) > 0 { try_move SQ_AT; }
}

# ---------------------------------------------------------------- main loop
nowarp proc gui_loop {
    forever {
        g_down = mouse_down();
        if g_down == 1 and was_down == 0 {
            mouse_pressed mouse_x(), mouse_y();
            # While Ruby thinks the board holds whatever position the search is in (vanilla
            # Scratch pauses long searches to draw), so wait for the next search report.
            if thinking == 0 { redraw; }
        }
        if dragging == 1 {
            if g_down == 0 {
                hide;
                mouse_released mouse_x(), mouse_y();
                redraw;
            } else {
                switch_costume drag_piece;
                goto mouse_x(), mouse_y();
                goto_front;
                show;
            }
        }
        was_down = g_down;
        # testing: a self-test (tests.gs) owns the board, so leave it alone.
        if thinking == 0 and testing == 0 {
            if pending == "new" { pending = ""; new_game; redraw; }
            if pending == "undo" {
                pending = "";
                if you_play != 2 and side == you_play { gui_undo; }
                gui_undo;
                info_depth = 0;
                delete PV_LINES;
                set_status;
                redraw;
            }
            if pending == "bench" {
                pending = "";
                thinking = 1;
                benching = 1;
                sel = 0; promo_from = 0;
                delete TARGETS;
                broadcast "bench_go";
            }
            engine_turn = 0;
            if game_over == 0 and you_play != 2 and side != you_play { engine_turn = 1; }
            if pending == "go" { pending = ""; if game_over == 0 { engine_turn = 1; } }
            if engine_turn == 1 and thinking == 0 and promo_from == 0 and dragging == 0 {
                thinking = 1;
                sel = 0;
                delete TARGETS;
                set_status;
                redraw;
                broadcast "engine_go";
            }
        }
    }
}

proc gui_start {
    testing = 0;
    you_play = 0;
    time_idx = 2;
    flip = 0;
    thinking = 0;
    pending = "";
    was_down = 0;
    dragging = 0;
    sel = 0;
    promo_from = 0;
    promo_to = 0;
    info_depth = 0;
    info_book = 0;
    stop_req = 0;
    abort_think = 0;
    benching = 0;
    bench_text = "";
    new_game;
    redraw;
}
