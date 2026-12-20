#!/usr/bin/env python3
"""clean_book.py - make Opening_Book_clean.json: the opening book without the moves that lose ground.

  python book/clean_book.py --stockfish path/to/stockfish.exe --cache ~/RubyData/book_cleaning

The book counts what people played, so some popular moves in it are mistakes. This drops every move
Ruby could pick that Stockfish says loses --limit centipawns or more against the best move in the
position, then repeats: each removal can lift another move over the engine's 10% share filter
(MIN_GAMES and MIN_SHARE in engine/book.cpp), and that move has to be judged too.

Every position is checked, not just the ones reachable from the start, because Ruby can transpose
back into the book after thinking for itself. A move is judged at 200,000 nodes, and again at
2,000,000 if it looks 70 or more centipawns worse.

Scores are kept in <cache>/loss.json, so a later run only judges moves it hasn't seen. The dropped
moves are listed in <cache>/dropped.json. Needs python-chess.
"""
import argparse
import collections
import json
import multiprocessing as mp
import os
import subprocess

import chess
import chess.engine

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MIN_GAMES, MIN_SHARE = 10, 0.10          # the same as engine/book.cpp
stockfish_path, engine = None, None


def load_book(raw):
    """The book by position, ignoring the move counters, as the engine reads it."""
    book = collections.defaultdict(collections.Counter)
    for fen, moves in raw.items():
        book[" ".join(fen.split()[:4])].update(moves)
    return book


def choices(book, key):
    """The moves Ruby could pick in this position."""
    moves = book.get(key, {})
    total = sum(moves.values())
    return {m: n for m, n in moves.items() if total >= MIN_GAMES and n >= MIN_SHARE * total}


def init_worker(path):
    global stockfish_path
    stockfish_path = path


def evaluate(board, nodes, root_moves=None):
    info = engine.analyse(board, chess.engine.Limit(nodes=nodes), root_moves=root_moves)
    return info["score"].pov(board.turn).score(mate_score=2000)


def judge(task):
    """[(position, move, centipawns lost against the best move)] for one position's moves."""
    global engine
    if engine is None:                   # started on the first task, so a fully cached run needs none
        engine = chess.engine.SimpleEngine.popen_uci(
            stockfish_path, creationflags=getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0))
        engine.configure({"Threads": 1, "Hash": 64})
    key, moves = task
    board = chess.Board(key + " 0 1")
    best, out = evaluate(board, 200_000), []
    for uci in moves:
        move = chess.Move.from_uci(uci)
        top, value = best, evaluate(board, 200_000, [move])
        if top - value >= 70:
            top, value = evaluate(board, 2_000_000), evaluate(board, 2_000_000, [move])
        out.append((key, uci, top - value))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stockfish", default="stockfish", help="Stockfish executable")
    p.add_argument("--book", default=os.path.join(ROOT, "Opening_Book.json"))
    p.add_argument("--out", default=os.path.join(ROOT, "Opening_Book_clean.json"))
    p.add_argument("--cache", default=os.path.join("~", "RubyData", "book_cleaning"))
    p.add_argument("--limit", type=int, default=50, help="drop moves losing at least this many centipawns")
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    cache = os.path.expanduser(a.cache)
    os.makedirs(cache, exist_ok=True)
    loss_path = os.path.join(cache, "loss.json")

    with open(a.book, encoding="utf-8") as f:
        raw = json.load(f)
    book = load_book(raw)
    loss, dropped = {}, {}
    if os.path.exists(loss_path):
        with open(loss_path) as f:
            loss = {(k, m): v for k, m, v in json.load(f)}

    def save(path, table):
        with open(path + ".tmp", "w") as f:
            json.dump([[k, m, v] for (k, m), v in table.items()], f)
        os.replace(path + ".tmp", path)

    with mp.Pool(a.workers, init_worker, (a.stockfish,)) as pool:
        for rnd in range(1, 50):
            current = {k: ms for k in list(book) if (ms := choices(book, k))}
            new = {k: [m for m in ms if (k, m) not in loss] for k, ms in current.items()}
            new = {k: ms for k, ms in new.items() if ms}
            for result in pool.imap_unordered(judge, new.items(), 2):
                for k, m, lost in result:
                    loss[k, m] = lost
            if new:
                save(loss_path, loss)
            bad = [(k, m) for k, ms in current.items() for m in ms if loss[k, m] >= a.limit]
            print(f"round {rnd}: {sum(map(len, current.values()))} choices, "
                  f"{sum(map(len, new.values()))} newly judged, {len(bad)} dropped", flush=True)
            if not bad:
                break
            for k, m in bad:
                dropped[k, m] = loss[k, m]
                del book[k][m]

    out = {}
    for fen, moves in raw.items():
        key = " ".join(fen.split()[:4])
        moves = {m: n for m, n in moves.items() if (key, m) not in dropped}
        if moves:
            out[fen] = moves
    with open(a.out + ".tmp", "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, indent=2)
    os.replace(a.out + ".tmp", a.out)
    save(os.path.join(cache, "dropped.json"), dropped)
    print(f"dropped {len(dropped)} moves; positions {len(raw)} -> {len(out)}")


if __name__ == "__main__":
    main()
