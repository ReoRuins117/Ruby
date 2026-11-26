# ruby.gs - Ruby, the chess engine, playable in Scratch. Engine and board in one sprite (tools/build.py
# puts an empty "Start" sprite before it, so the editor doesn't open on several thousand blocks).
#
# In TurboWarp (compiled) it evaluates with Ruby's own network; in vanilla Scratch, which runs
# about fifty times slower, it uses a piece-square table fitted to the same training data.

costumes "costumes/wP.svg", "costumes/wN.svg", "costumes/wB.svg", "costumes/wR.svg", "costumes/wQ.svg", "costumes/wK.svg",
         "costumes/bP.svg", "costumes/bN.svg", "costumes/bB.svg", "costumes/bR.svg", "costumes/bQ.svg", "costumes/bK.svg",
         "costumes/sq_light.svg", "costumes/sq_dark.svg", "costumes/sq_last.svg", "costumes/sq_sel.svg",
         "costumes/sq_check.svg", "costumes/dot.svg", "costumes/ring.svg", "costumes/blank.svg",
         "costumes/blank.svg" as "P", "costumes/blank.svg" as "N", "costumes/blank.svg" as "B",
         "costumes/blank.svg" as "R", "costumes/blank.svg" as "Q", "costumes/blank.svg" as "K",
         "costumes/blank.svg" as "p", "costumes/blank.svg" as "n", "costumes/blank.svg" as "b",
         "costumes/blank.svg" as "r", "costumes/blank.svg" as "q", "costumes/blank.svg" as "k";
hide;

%include lib/config
%include lib/defs
%include lib/board
%include lib/eval
%include lib/search
%if TESTS
%include lib/tests
%endif
%include lib/gui

onflag {
    ready = 0;
    switch_costume "P";
    LETTER0 = costume_number() - 1;
    switch_costume "blank";
    use_nnue = 0;
    check_every = 16;
    buckets = 16384;
    if $tw_is_compiled {
        use_nnue = 1;
        check_every = 256;
        buckets = 98304;
    }
    board_init;
    eval_init;
    search_init buckets;
    ready = 1;
    gui_start;
    gui_loop;
}
