# eval.gs - evaluation: Ruby's network in TurboWarp, a fitted piece-square table elsewhere.
# lib/config.gs (written by tools/build.py) picks the network: NET512 for the TurboWarp build.

%if NET512
%include lib/nnue512
%endif
%if not NET512
%include lib/nnue256
%endif

proc classic_eval {
    local ph = phase;
    if ph > 24 { ph = 24; }
    if side == WHITE {
        EVAL = (mgw * ph + egw * (24 - ph)) / 24;
    } else {
        EVAL = (mgb * ph + egb * (24 - ph)) / 24;
    }
    TRUNC(EVAL)
}

# Centipawns from the side to move's view, into EVAL.
proc evaluate {
    if use_nnue == 1 { nnue_eval; } else { classic_eval; }
}
