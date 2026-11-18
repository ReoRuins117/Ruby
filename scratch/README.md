# Ruby in Scratch

Ruby's search and network, rewritten in [goboscript](https://github.com/aspizu/goboscript) and
compiled to a Scratch project (`ruby.sb3`) with a playable board.

## Playing

- **TurboWarp** (recommended): open <https://turbowarp.org>, choose *File → Load from your
  computer* and pick `ruby.sb3`. Ruby evaluates with its own network (exactly the integers
  `engine/nnue.cpp` produces for the same net) and searches several thousand positions a second.
- **Scratch**: open <https://scratch.mit.edu>, *Create → File → Load from your computer*, then
  *Share*. Scratch runs about fifty times slower, so the project notices it isn't compiled and
  switches to a piece-square evaluation fitted to the training data; it still searches 4-6 plies.
  Load and share without pressing the green flag first: after a run, the hash table and history
  lists are full, and Scratch would try to save them too (several MB).
- **Locally**: `python scratch/tools/serve.py`, then open <http://localhost:8777/play.html>
  (TurboWarp's player, loaded from jsDelivr). Add `?interp=1` to run the interpreter instead of
  the compiler, which is close to vanilla Scratch's speed.

Drag a piece, or click it and then its destination. The buttons start a new game, flip the board,
take back your last move (and Ruby's reply), make Ruby move now, choose your side (White, Black,
or Both to play both sides yourself) and set Ruby's thinking time (1, 3, 10 or 30 seconds).

## What it keeps from the C++ engine

Everything in `search.cpp` except threads and tablebases: iterative deepening with aspiration
windows, the transposition table (two-slot buckets, generation ageing), quiescence search with
futility and SEE pruning, razoring, reverse futility, null move, ProbCut, internal iterative
reduction, late move pruning and reductions, history/capture-history/continuation-history,
killers and counter moves, singular, double and negative extensions, the time manager, and every
tunable at its current default. Mate and draw rules are the same.

Differences: one thread, no Syzygy, no pondering, a much smaller opening book (the most played
moves from `Opening_Book.json`), and the network is `ruby_small_v2.bin` (one king bucket, 768 →
256 × 2 → 32 → 32 → 1). The 8-bucket nets have ~3.2M weights, past Scratch's 200,000-item list
limit.

Scratch has no 64-bit integers or bitwise operators, so the board is a 10 × 12 mailbox instead of
bitboards, and the hash is a sum of 46-bit keys instead of an XOR (adding a key when a piece
arrives and subtracting it when it leaves gives an order-free sum that stays exact).

## Building

Needs goboscript 3.2.1 (`goboscript.exe` from its GitHub releases) and Python with numpy.

```bash
python scratch/tools/gen_data.py
```

regenerates `data/` (weights, Zobrist keys, book, fitted evaluation, font) and `costumes/` from
`engine/ruby_small_v2.bin`, `Opening_Book.json` and the first `parsed/` shards. Then

```bash
goboscript build -i scratch -o scratch/ruby.sb3
```

## Layout

| File | Contents |
| --- | --- |
| `ruby.gs` | the sprite: costumes, start-up, TurboWarp detection |
| `lib/defs.gs` | constants and helper macros |
| `lib/board.gs` | mailbox board, move generation, make/unmake, SEE, draws |
| `lib/eval.gs` | the network (incremental first layer, sparse second layer) and the classic eval |
| `lib/search.gs` | transposition table, move ordering, quiescence, negamax, iterative deepening, book |
| `lib/gui.gs` | drawing (pen and stamps, a stroke font), mouse input, buttons, game flow |
| `lib/tests.gs` | perft / eval / search checks, run by broadcasts from the browser console |
| `tools/gen_data.py` | builds `data/` and `costumes/` |
| `tools/serve.py`, `play.html` | serve and run the project locally |

Recursion in Scratch has no local variables, so `nm`/`qs` take a frame number `fp` and keep their
state in lists indexed by it (the `DEPTH`, `ALPHA`, … macros in `search.gs`).

## Checks

With `play.html` open, broadcasts run the self-tests (results in the `TEST_OUT` list):

- `test_perft`: perft counts of the standard positions all match (start position, Kiwipete,
  positions 3 to 6).
- `test_eval`: the network's evaluations equal `ruby.exe`'s on the test positions, and an
  incrementally updated first layer equals a fresh one.
- `test_search`: finds the mates in the test positions and searches to the requested depth.
