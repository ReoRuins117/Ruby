#!/usr/bin/env python3
"""spsa.py - tune Ruby's search numbers (the RUBY_TUNABLES UCI options) with SPSA, using fastchess.

  python spsa.py ../ruby.exe --iterations 3000 --out ~/RubyTraining/spsa
  python spsa.py ../ruby.exe --out ~/RubyTraining/spsa          # same folder again: carries on

How it works: every step nudges all the numbers at once in a random direction (+c or -c each), plays
one game pair (one opening, both colours) between the "plus" and "minus" settings, and moves the
numbers a little towards whichever side scored better. Over thousands of pairs the numbers drift
towards stronger values. The schedule is OpenBench's: steps shrink as the run goes on, ending at
c_end (the "step" column of RUBY_TUNABLES) and a learning rate of r_end.

Several workers play pairs at the same time (--concurrency), each in its own fastchess process, and
each applies its result as soon as its pair ends. The state is saved after every pair to
<out>/state.json, so a run that is stopped (or a PC that restarts) carries on where it left off.
<out>/history.csv has the values after each pair. Each engine runs one thread; Ruby's book and the
Lichess tablebase are off. Stop with Ctrl+C.
"""
import argparse
import csv
import json
import os
import random
import re
import shutil
import subprocess
import sys
import threading
import time

HOME = os.path.expanduser("~")
DEFAULT_FASTCHESS = shutil.which("fastchess") or os.path.join(HOME, "RubyData", "tools", "fastchess.exe")
DEFAULT_OPENINGS = os.path.join(HOME, "RubyData", "books", "UHO_Lichess_4852_v1.epd")
ALPHA, GAMMA = 0.602, 0.101          # the standard SPSA exponents
RESULT = re.compile(r"Games: (\d+), Wins: (\d+), Losses: (\d+), Draws: (\d+)")


def read_tunables(engine):
    """Ask the engine for its tunables: name, int, default, min, max, c_end, r_end."""
    out = subprocess.run([engine], input="tunables\nquit\n", capture_output=True, text=True, timeout=30).stdout
    params = []
    for line in out.splitlines():
        f = [x.strip() for x in line.split(",")]
        if len(f) == 7 and f[1] == "int":
            params.append({"name": f[0], "value": float(f[2]), "default": int(f[2]), "min": int(f[3]),
                           "max": int(f[4]), "c_end": float(f[5]), "r_end": float(f[6])})
    if not params:
        sys.exit(f"{engine} printed no tunables")
    return params


class Spsa:
    def __init__(self, a, params, state_path, history_path):
        self.a, self.params = a, params
        self.state_path, self.history_path = state_path, history_path
        self.lock = threading.Lock()
        self.next_k = 0                # next step to hand out
        self.done = 0                  # steps finished
        self.score = [0, 0, 0]         # plus wins, losses, draws (only a progress hint)
        n = a.iterations
        self.A = 0.1 * n
        for p in params:
            p["c"] = p["c_end"] * n ** GAMMA
            p["a"] = p["r_end"] * p["c_end"] ** 2 * (self.A + n) ** ALPHA

    def save(self):
        state = {"iterations": self.a.iterations, "next_k": self.done, "score": self.score,
                 "values": {p["name"]: p["value"] for p in self.params}}
        tmp = self.state_path + ".tmp"
        with open(tmp, "w") as fh:
            json.dump(state, fh, indent=1)
        os.replace(tmp, self.state_path)

    def load(self):
        if not os.path.exists(self.state_path):
            return
        with open(self.state_path) as fh:
            state = json.load(fh)
        for p in self.params:
            if p["name"] in state["values"]:
                p["value"] = state["values"][p["name"]]
        self.next_k = self.done = state["next_k"]
        self.score = state.get("score", [0, 0, 0])
        print(f"Carrying on from step {self.done} of {self.a.iterations}", flush=True)

    def take(self):
        """Hand out the next step: its number, the signs, and the plus/minus settings."""
        with self.lock:
            if self.next_k >= self.a.iterations:
                return None
            k = self.next_k
            self.next_k += 1
            signs = [random.choice((-1, 1)) for _ in self.params]
            plus, minus = [], []
            for p, s in zip(self.params, signs):
                ck = p["c"] / (k + 1) ** GAMMA
                plus.append(min(max(round(p["value"] + s * ck), p["min"]), p["max"]))
                minus.append(min(max(round(p["value"] - s * ck), p["min"]), p["max"]))
            return k, signs, plus, minus

    def apply(self, k, signs, wins, losses, draws):
        with self.lock:
            for p, s in zip(self.params, signs):
                ck = p["c"] / (k + 1) ** GAMMA
                ak = p["a"] / (self.A + k + 1) ** ALPHA
                p["value"] = min(max(p["value"] + ak / ck * (wins - losses) * s, p["min"]), p["max"])
            self.done += 1
            self.score = [self.score[0] + wins, self.score[1] + losses, self.score[2] + draws]
            self.save()
            new_file = not os.path.exists(self.history_path)
            with open(self.history_path, "a", newline="") as fh:
                w = csv.writer(fh)
                if new_file:
                    w.writerow(["step", "time"] + [p["name"] for p in self.params])
                w.writerow([self.done, time.strftime("%Y-%m-%d %H:%M:%S")] + [f"{p['value']:.2f}" for p in self.params])
            if self.done % self.a.report == 0 or self.done == self.a.iterations:
                self.report()

    def report(self):
        moved = sorted(self.params, key=lambda p: -abs(p["value"] - p["default"]) / p["c_end"])
        top = ", ".join(f"{p['name']} {p['default']}->{p['value']:.1f}" for p in moved[:6])
        print(f"{time.strftime('%H:%M:%S')} step {self.done}/{self.a.iterations}  most moved: {top}", flush=True)


def play_pair(a, workdir, plus, minus, names):
    """One opening, both colours: plus vs minus. Returns plus's wins, losses, draws."""
    def opts(values):
        return [f"option.{n}={v}" for n, v in zip(names, values)]
    cmd = [a.fastchess,
           "-engine", f"cmd={a.engine}", "name=plus", *opts(plus),
           "-engine", f"cmd={a.engine}", "name=minus", *opts(minus),
           "-each", f"tc={a.tc}", "option.OwnBook=false", "option.Tablebase=false", f"option.Hash={a.hash}",
           "-openings", f"file={a.openings}", "format=epd", "order=random",
           "-srand", str(random.randrange(1, 2**31)),
           "-games", "2", "-rounds", "1", "-repeat", "-concurrency", "1", "-recover"]
    for _ in range(3):
        cfg = os.path.join(workdir, "config.json")      # fastchess would resume an old match from this
        if os.path.exists(cfg):
            os.remove(cfg)
        out = subprocess.run(cmd, cwd=workdir, capture_output=True, text=True).stdout
        found = RESULT.findall(out)
        if found:
            games, wins, losses, draws = map(int, found[-1])
            if games == 2:
                return wins, losses, draws
        print(f"A pair didn't finish; trying again. fastchess said:\n{out[-800:]}", flush=True)
        time.sleep(5)
    raise RuntimeError("fastchess failed three times in a row")


def worker(a, spsa, workdir, names, stop):
    os.makedirs(workdir, exist_ok=True)
    while not stop.is_set():
        job = spsa.take()
        if job is None:
            return
        k, signs, plus, minus = job
        try:
            w, l, d = play_pair(a, workdir, plus, minus, names)
        except Exception as e:
            print(f"Worker stopping: {e}", flush=True)
            stop.set()
            return
        spsa.apply(k, signs, w, l, d)


def main():
    p = argparse.ArgumentParser(description="SPSA-tune Ruby's search numbers with fastchess.")
    p.add_argument("engine", help="the Ruby build to tune")
    p.add_argument("--out", default=os.path.join(HOME, "RubyTraining", "spsa"), help="folder for the state and history")
    p.add_argument("--iterations", type=int, default=3000, help="game pairs in the whole run (default 3000)")
    p.add_argument("--tc", default="8+0.08")
    p.add_argument("--concurrency", type=int, default=3, help="pairs played at once (default 3)")
    p.add_argument("--hash", type=int, default=16)
    p.add_argument("--openings", default=DEFAULT_OPENINGS, help=".epd opening file")
    p.add_argument("--fastchess", default=DEFAULT_FASTCHESS)
    p.add_argument("--only", default="", help="comma-separated tunables to tune (default: all)")
    p.add_argument("--report", type=int, default=50, help="print progress every this many pairs")
    a = p.parse_args()
    a.engine = os.path.abspath(a.engine)
    a.out = os.path.abspath(os.path.expanduser(a.out))
    for path, what in ((a.fastchess, "fastchess"), (a.openings, "opening file"), (a.engine, "engine")):
        if not os.path.exists(path):
            sys.exit(f"No {what} at {path}")
    os.makedirs(a.out, exist_ok=True)

    params = read_tunables(a.engine)
    if a.only:
        wanted = set(a.only.split(","))
        params = [q for q in params if q["name"] in wanted]
    spsa = Spsa(a, params, os.path.join(a.out, "state.json"), os.path.join(a.out, "history.csv"))
    spsa.load()
    print(f"Tuning {len(params)} numbers over {a.iterations} pairs at {a.tc}, {a.concurrency} at once", flush=True)

    names = [q["name"] for q in params]
    stop = threading.Event()
    threads = [threading.Thread(target=worker, args=(a, spsa, os.path.join(a.out, f"worker{i}"), names, stop),
                                daemon=True) for i in range(a.concurrency)]
    for t in threads:
        t.start()
    try:
        while any(t.is_alive() for t in threads):
            time.sleep(1)
    except KeyboardInterrupt:
        print("Stopping after the pairs being played now...", flush=True)
        stop.set()
        for t in threads:
            t.join()
    spsa.report()
    w, l, d = spsa.score
    print(f"Done {spsa.done} pairs (plus side: {w} wins, {l} losses, {d} draws). Values now:")
    for q in params:
        print(f"  {q['name']:<14} {q['default']:>6} -> {round(q['value']):>6}   ({q['value']:.2f})")
    print("Test them with: fast_sprt.py ruby.exe ruby.exe " +
          " ".join(f"--option {q['name']}={round(q['value'])}" for q in params if round(q["value"]) != q["default"]))
    sys.exit(1 if stop.is_set() and spsa.done < a.iterations else 0)


if __name__ == "__main__":
    main()
