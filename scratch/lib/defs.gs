# defs.gs - constants and small helpers shared by the engine and the GUI.
#
# Squares: the board is a 10 x 12 "mailbox" list (bd), so moving off the edge lands on a border
# square (OFFB) instead of wrapping. Square mb = 22 + file + 10 * rank, so a1 = 22, h1 = 29,
# a8 = 92, h8 = 99. SQ64[mb] gives the usual 0-63 number (a1 = 0) and MBX[sq + 1] the reverse.
#
# Moves pack from + 128 * to + 16384 * promotion type, all in mailbox squares (0 = no move).

%define WHITE 0
%define BLACK 1
%define OFFB 13
%define PAWN 1
%define KNIGHT 2
%define BISHOP 3
%define ROOK 4
%define QUEEN 5
%define KING 6

%define MATE 30000
%define MATE_BOUND 29000
%define TB_BOUND 27000
%define MAXPLY 128
%define EVAL_NONE 32001
%define BOUND_NONE 0
%define BOUND_UPPER 1
%define BOUND_LOWER 2
%define BOUND_EXACT 3

%define FROM(m) ((m) % 128)
%define TO(m) ((m) // 128 % 128)
%define PROMO(m) ((m) // 16384)
%define MKMOVE(f, t, p) ((f) + 128 * (t) + 16384 * (p))

%define TYPE(p) PT[(p) + 1]
%define COLOR(p) PC[(p) + 1]
# Rounds the variable or list item v towards zero in place, as C++ integer division does (Scratch's
# // rounds down). Clamps are written out as if-statements: an expression for min/max would need
# its arguments several times over, and every copy is more blocks.
%define TRUNC(v) if v < 0 { v = ceil(v); } else { v = floor(v); }
%define HAS_LOWER(b) ((b) > 1)
%define HAS_UPPER(b) ((b) % 2 == 1)
%define NOW_MS ((days_since_2000() - t_start) * 86400000)
