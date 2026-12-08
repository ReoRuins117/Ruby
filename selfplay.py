#!/usr/bin/env python3
"""
selfplay.py - Ruby plays itself to make training games for the next network.

  python selfplay.py --engine C:/Users/joshu/RubyData/selfplay_v6/engine/ruby.exe --out C:/Users/joshu/RubyData/selfplay_v6
  python selfplay.py ... --workers 6 --games 1000        # stop after 1000 new games in total
  (create a file named STOP in --out to make every worker finish its game and quit; delete it to run again)

Each game starts with 8 or 9 random legal moves from the starting position, so no two games are alike;
openings that Ruby scores beyond --max-open centipawns either way are thrown away. Ruby then plays both
sides with a fixed node count per move (deterministic, so the random start is the only variety).
A game ends by the rules, or is adjudicated: a win once one side is ahead by --resign centipawns for
--resign-plies plies in a row (both sides agreeing), a draw after --max-plies plies.

Each worker appends to its own PGN (worker_N.pgn in --out). Every game starts from a FEN header holding
the position after the random moves, so those moves never become training positions. Then label the
games with Stockfish:  python parse_pgn.py parse --pgn <file> --allow-fen --out ...
"""
import argparse, glob, multiprocessing as mp, os, random, sys, time

import chess, chess.engine, chess.pgn


def start_engine(path):
    eng = chess.engine.SimpleEngine.popen_uci(path)
    # (Ponder is managed by python-chess, which never asks for pondering here, so it is not set.)
    opts = {"Threads": 1, "Hash": 16, "OwnBook": False, "Tablebase": False}
    try:
        eng.configure({k: v for k, v in opts.items() if k in eng.options})
    except BaseException:
        eng.quit()                                        # otherwise the engine thread keeps the worker alive
        raise
    return eng


def mover_score(info):
    """Centipawns from the side to move's view, mates as +-32000."""
    return info["score"].relative.score(mate_score=32000)


def random_opening(eng, rng, a):
    """A position after 8 or 9 random legal moves that Ruby thinks is roughly level."""
    while True:
        board = chess.Board()
        for _ in range(rng.choice((8, 9))):
            moves = list(board.legal_moves)
            if not moves:
                break
            board.push(rng.choice(moves))
        if board.is_game_over(claim_draw=True):
            continue
        info = eng.analyse(board, chess.engine.Limit(nodes=a.nodes))
        if abs(mover_score(info)) <= a.max_open:
            return chess.Board(board.fen())               # drop the move stack: the game starts here


def play_game(eng, rng, a, game_no):
    start = random_opening(eng, rng, a)
    board = start.copy()
    streak, leader, result, how = 0, None, None, None
    while result is None:
        if board.is_game_over(claim_draw=True):
            result, how = board.result(claim_draw=True), "rules"
            break
        if board.ply() - start.ply() >= a.max_plies:
            result, how = "1/2-1/2", "move limit"
            break
        play = eng.play(board, chess.engine.Limit(nodes=a.nodes), info=chess.engine.INFO_SCORE, game=game_no)
        if play.move is None:
            result, how = board.result(claim_draw=True), "rules"
            break
        if "score" in play.info:
            white = play.info["score"].white().score(mate_score=32000)
            side = chess.WHITE if white > 0 else chess.BLACK
            if abs(white) >= a.resign and side == leader:
                streak += 1
            else:
                streak, leader = (1, side) if abs(white) >= a.resign else (0, None)
            if streak >= a.resign_plies:
                result, how = ("1-0" if leader == chess.WHITE else "0-1"), "adjudicated"
        board.push(play.move)

    game = chess.pgn.Game()
    game.setup(start)
    node = game
    for mv in board.move_stack[len(start.move_stack):]:
        node = node.add_variation(mv)
    game.headers.update(Event="Ruby self-play", Site="local", White="Ruby", Black="Ruby", Result=result,
                        Round=str(game_no), Termination=how)
    return game


def worker(i, a, quota, counter):
    rng = random.Random((os.getpid() << 20) ^ int(time.time() * 1000) ^ i)
    path = os.path.join(a.out, f"worker_{i}.pgn")
    stop = os.path.join(a.out, "STOP")
    eng = start_engine(a.engine)
    try:
        n = 0
        while not os.path.exists(stop):
            with counter.get_lock():
                if quota and counter.value >= quota:
                    break
                counter.value += 1
            game = play_game(eng, rng, a, n)
            with open(path, "a", encoding="utf-8") as f:
                f.write(str(game) + "\n\n")
            n += 1
    finally:
        eng.quit()


def count_games(out):
    n = 0
    for p in glob.glob(os.path.join(out, "worker_*.pgn")):
        with open(p, encoding="utf-8") as f:
            n += sum(1 for line in f if line.startswith("[Event "))
    return n


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--engine", required=True, help="path to ruby.exe (a copy, so later deploys don't change it)")
    p.add_argument("--out", required=True, help="folder for worker_N.pgn")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--games", type=int, default=0, help="new games to play in total (0 = until STOP)")
    p.add_argument("--nodes", type=int, default=5000, help="nodes per move")
    p.add_argument("--max-open", type=int, default=300, help="reject random openings scored beyond this (cp)")
    p.add_argument("--resign", type=int, default=1000, help="adjudicate a win at this advantage (cp) ...")
    p.add_argument("--resign-plies", type=int, default=4, help="... held for this many plies in a row")
    p.add_argument("--max-plies", type=int, default=400, help="adjudicate a draw after this many plies")
    a = p.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)

    before = count_games(a.out)
    counter = mp.Value("i", 0)
    procs = [mp.Process(target=worker, args=(i, a, a.games, counter), daemon=True) for i in range(a.workers)]
    for pr in procs:
        pr.start()
    t0 = time.time()
    try:
        while any(pr.is_alive() for pr in procs):
            time.sleep(30)
            done = count_games(a.out) - before
            rate = done / max(time.time() - t0, 1) * 3600
            print(f"{time.strftime('%m-%d %H:%M')} games {before + done:,} ({done:,} this run, {rate:,.0f}/h)", flush=True)
    except KeyboardInterrupt:
        open(os.path.join(a.out, "STOP"), "w").close()
        print("Stopping: each worker finishes its current game (delete STOP to run again).")
        for pr in procs:
            pr.join()
    print(f"done: {count_games(a.out):,} games in {a.out}")


if __name__ == "__main__":
    main()
