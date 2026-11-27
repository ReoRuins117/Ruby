# Ruby in Scratch

Ruby's search and network, rewritten in [goboscript](https://github.com/aspizu/goboscript) and
compiled to Scratch projects with a playable board. There are two builds from the same source:

| Build | Runs in | Evaluation |
| --- | --- | --- |
| `ruby_tw.sb3` | TurboWarp only | the engine's own network (`engine/ruby_small.bin`: v4, 8 king buckets, 512 wide) |
| `ruby.sb3` | Scratch and TurboWarp | in TurboWarp the small 256 network (`ruby_small_v2.bin`); in Scratch a fitted piece-square table |

The 512 network's first layer is about 3.1M weights, a 19 MB `project.json`. scratch.mit.edu
takes 5 MB at most, so the full network can't be uploaded there; `ruby.sb3` (2.6 MB) can.

## Playing

- **TurboWarp** (recommended): open <https://turbowarp.org>, choose *File → Load from your
  computer* and pick `ruby_tw.sb3`. Ruby evaluates with its current network, giving exactly the
  integers `engine/nnue.cpp` gives.
- **Scratch**: open <https://scratch.mit.edu>, *Create → File → Load from your computer*, pick
  `ruby.sb3`, then *Share*. Scratch runs about fifty times slower, so the project notices it isn't
  compiled and switches to a piece-square evaluation fitted to the training data; it still
  searches 4-6 plies. Load and share without pressing the green flag first: after a run, the
  hash table and history lists are full, and Scratch would try to save them too (several MB).
- **Locally**: `python scratch/tools/serve.py`, then open
  <http://localhost:8777/play.html?project=ruby_tw.sb3> (TurboWarp's player, loaded from
  jsDelivr; without `?project=` it opens `ruby.sb3`). Add `&interp=1` to run the interpreter
  instead of the compiler, which is close to vanilla Scratch's speed.

Drag a piece, or click it and then its destination. The buttons start a new game, flip the board,
take back your last move (and Ruby's reply), make Ruby move now, choose your side (White, Black,
or Both to play both sides yourself) and set Ruby's thinking time (1, 3, 10 or 30 seconds).

**Bench** runs the engine's `bench`: the same four positions, each searched from empty tables to
depth 9 (depth 6 in vanilla Scratch), and shows the speed in nodes per second, with the total
nodes and search time. The node count is the same on every run of the same build, so a different
one means the search changed. Any button stops it, and the game in progress comes back afterwards.

## What it keeps from the C++ engine

Everything in `search.cpp` except threads and tablebases: iterative deepening with aspiration
windows, the transposition table (two-slot buckets, generation ageing), quiescence search with
futility and SEE pruning, razoring, reverse futility, null move, ProbCut, internal iterative
reduction, late move pruning and reductions with deeper/shallower re-searches,
history/capture-history/continuation-history, pawn correction history, killers and counter moves,
singular, double and negative extensions, the time manager, and every tunable at its SPSA-tuned
default. Mate and draw rules are the same. The network code follows `nnue.cpp`: king buckets,
mirroring, a first layer updated move by move and recalculated when a king changes bucket.

Differences: one thread, no Syzygy, no pondering, a much smaller opening book (the most played
moves from `Opening_Book.json`), and the uploadable build's smaller network.

Scratch has no 64-bit integers or bitwise operators, so the board is a 10 × 12 mailbox instead of
bitboards, and the hash is a sum of 46-bit keys instead of an XOR (adding a key when a piece
arrives and subtracting it when it leaves gives an order-free sum that stays exact). The pawn
correction history is indexed by the same kind of sum over the pawns, where the engine mixes the
pawn bitboards.

## Building

Needs goboscript 3.2.1 (`goboscript.exe` from its GitHub releases) and Python with numpy.

```bash
python scratch/tools/build.py
```

writes `data512/` from `engine/ruby_small.bin` (or `--net FILE`, any 8-bucket 512 network) with
Python reference evaluations for the self-test, then builds `ruby.sb3` and `ruby_tw.sb3`. It
takes a few minutes, mostly goboscript reading the 3.1M weights. `--tests` includes the
self-tests (see Checks); the normal builds leave them out.

After goboscript, `build.py` stores the number lists as JSON numbers (smaller, and nothing to
convert at start-up) and puts an empty sprite, "Start", in front of the engine's. The editor opens
on the first sprite, and opening the engine's ~6,500 blocks takes a while.

```bash
python scratch/tools/gen_data.py
```

regenerates `data/` (the 256 network, Zobrist keys, book, fitted evaluation, font) and
`costumes/` from `engine/ruby_small_v2.bin`, `Opening_Book.json` and the first `parsed/` shards.
`python scratch/tools/gen_nnue512.py` regenerates `lib/nnue512.gs`.

## Layout

| File | Contents |
| --- | --- |
| `ruby.gs` | the sprite: costumes, start-up, TurboWarp detection |
| `lib/config.gs` | which network to build with (written by `build.py`) |
| `lib/defs.gs` | constants and helper macros |
| `lib/board.gs` | mailbox board, move generation, make/unmake, SEE, draws |
| `lib/eval.gs` | the classic evaluation, and the switch between the networks |
| `lib/nnue256.gs`, `lib/nnue512.gs` | the networks: incremental first layer, sparse second layer |
| `lib/search.gs` | transposition table, move ordering, correction history, quiescence, negamax, iterative deepening, book |
| `lib/gui.gs` | drawing (pen and stamps, a stroke font), mouse input, buttons, game flow |
| `lib/tests.gs` | perft / eval / search checks, run by broadcasts from the browser console |
| `tools/build.py` | builds both projects |
| `tools/gen_data.py`, `tools/gen_nnue512.py` | build `data/`, `costumes/` and `lib/nnue512.gs` |
| `tools/serve.py`, `play.html` | serve and run the projects locally |

Recursion in Scratch has no local variables, so `nm`/`qs` take a frame number `fp` and keep their
state in lists indexed by it (the `DEPTH`, `ALPHA`, … macros in `search.gs`).

## Checks

In a `build.py --tests` build with `play.html` open, broadcasts run the self-tests (results in
the `TEST_OUT` list):

- `test_perft`: perft counts of the standard positions all match (start position, Kiwipete,
  positions 3 to 6).
- `test_eval`: the network's evaluations equal `ruby.exe`'s on the test positions, for both
  networks.
- `test_incr`: in random games (`fen|plies`) or given moves (`fen|uci uci ...`), the first layer
  updated move by move gives the same evaluation as working each position out from scratch, through
  castling, king bucket changes, en passant and promotions.
- `test_search`: finds the mates in the test positions and searches to the requested depth.
