"""Ruby on two computers: lichess-bot runs this on the laptop as if it were ruby.exe.

Every search goes to two Rubys at once: the laptop's own ruby.exe and the desktop's (through
desktop_listener.py). The desktop's move is played when it answers in time. The laptop's move is
played instead when the desktop is off, goes silent for alive_timeout_ms (a power cut), or has not
answered by the time the laptop's Ruby would have had to move.

So the laptop alone keeps Ruby online, and the desktop only ever makes Ruby stronger.

Settings are in team_config.json next to this file. Each search's outcome is written to
logs/team_<date>.log next to this file. Only the Python standard library is needed.
"""
import collections
import json
import os
import queue
import re
import socket
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
events = queue.Queue()                 # (source, data) from every reader thread; one loop handles them


def load_config():
    path = os.environ.get("RUBY_TEAM_CONFIG") or os.path.join(HERE, "team_config.json")
    with open(path, encoding="utf-8") as f:
        cfg = json.load(f)
    lap = cfg.get("laptop", {})
    engine = lap.get("engine") or "../engine/ruby.exe"
    if not os.path.isabs(engine):
        engine = os.path.normpath(os.path.join(HERE, engine))
    return {
        "host": cfg.get("desktop_host", ""),
        "port": int(cfg.get("port", 47000)),
        "key": cfg["key"],
        "engine": engine,
        "lan_margin_ms": int(lap.get("lan_margin_ms", 150)),
        "alive_timeout": int(lap.get("alive_timeout_ms", 1200)) / 1000,
        "reconnect_every": float(lap.get("reconnect_every_s", 10)),
        "stop_wait": int(lap.get("stop_wait_ms", 300)) / 1000,
    }


class Log:
    def __init__(self):
        folder = os.path.join(HERE, "logs")
        os.makedirs(folder, exist_ok=True)
        self.path = os.path.join(folder, time.strftime("team_%Y-%m-%d.log"))
        self.tag = f"{os.getpid()}"

    def __call__(self, msg):
        try:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(f"{time.strftime('%H:%M:%S')} [{self.tag}] {msg}\n")
        except OSError:
            pass


log = Log()


# ------------------------------------------------------------------ the two Rubys
class Laptop:
    def __init__(self, path):
        self.proc = subprocess.Popen([path], cwd=os.path.dirname(path), stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, text=True, bufsize=1)
        self.pending = collections.deque()    # search ids still owed a bestmove, oldest first
        threading.Thread(target=self.read, daemon=True).start()

    def read(self):
        for line in self.proc.stdout:
            events.put(("laptop", line.rstrip("\r\n")))
        events.put(("laptop", None))

    def send(self, line):
        try:
            self.proc.stdin.write(line + "\n")
            self.proc.stdin.flush()
        except (OSError, ValueError):
            events.put(("laptop", None))


class Desktop:
    """One connection to desktop_listener.py. A new object for each connection."""
    generation = 0

    def __init__(self, sock):
        Desktop.generation += 1
        self.gen = Desktop.generation
        self.sock = sock
        self.alive = True
        self.last_heard = time.time()
        self.pending = collections.deque()
        threading.Thread(target=self.read, daemon=True).start()

    def read(self):
        why = "connection closed"
        try:
            for raw in self.sock.makefile("r", encoding="utf-8", newline="\n"):
                events.put(("desktop", (self.gen, raw.rstrip("\r\n"))))
        except socket.timeout:
            why = "went silent (power cut?)"
        except OSError:
            pass
        events.put(("desktop", (self.gen, why)))

    def send(self, line):
        if not self.alive:
            return
        try:
            self.sock.sendall((line + "\n").encode())
        except OSError:
            self.close()

    def close(self):
        if self.alive:
            self.alive = False
            try:
                self.sock.close()
            except OSError:
                pass


def connect_desktop(cfg):
    """Open and check a connection to the desktop, or return None. Runs off the main loop."""
    try:
        sock = socket.create_connection((cfg["host"], cfg["port"]), timeout=2)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        sock.settimeout(35)                         # the desktop starts ruby.exe before welcoming us
        sock.sendall(f"hello {cfg['key']} engine\n".encode())
        reply = b""
        while not reply.endswith(b"\n"):
            chunk = sock.recv(1)
            if not chunk:
                raise OSError("closed")
            reply += chunk
        if reply.strip() != b"welcome":
            raise OSError(f"unexpected reply {reply!r}")
        sock.settimeout(cfg["alive_timeout"])      # a silent desktop is a dead one; sends never block long
        return sock
    except OSError:
        return None


# ------------------------------------------------------------------ searches
class Search:
    ids = 0

    def __init__(self, go_line, cap, ponder):
        Search.ids += 1
        self.id = Search.ids
        self.go_line = go_line
        self.cap = cap                  # seconds after start (or ponderhit) to stop waiting for the desktop
        self.ponder = ponder
        self.started = time.time()
        self.stop_time = None
        self.laptop_best = None
        self.laptop_info = None         # the laptop's latest "info ... score ..." line
        self.desktop_best = None
        self.desktop_used = False       # sent to the desktop and still counting on it


def side_to_move(position_line):
    words = position_line.split()
    moves = words[words.index("moves") + 1:] if "moves" in words else []
    white = True
    if len(words) > 1 and words[1] == "fen" and len(words) > 3:
        white = words[3] == "w"
    return white if len(moves) % 2 == 0 else not white


def number_after(words, key):
    try:
        return int(words[words.index(key) + 1])
    except (ValueError, IndexError):
        return None


def desktop_cap(go_line, white):
    """How long to wait for the desktop: about as long as Ruby's own hard time limit would allow.

    A first guess from the old time formula; replaced as soon as the laptop's Ruby reports its real
    limits ("info string time soft .. hard .."). None means no clock (analysis, depth or nodes)."""
    words = go_line.split()
    movetime = number_after(words, "movetime")
    if movetime is not None:
        return movetime / 1000
    remaining = number_after(words, "wtime" if white else "btime")
    if remaining is None:
        return None
    inc = number_after(words, "winc" if white else "binc") or 0
    mtg_given = number_after(words, "movestogo") or 0
    usable = max(remaining - 50, 1)
    mtg = min(mtg_given, 50) if mtg_given > 0 else 35
    base = usable // mtg + inc * 3 // 4
    if usable < 3 * inc:
        base = usable // 4
    soft = max(min(base, usable // 3), 1)
    hard = max(min(base * 4, usable // (2 if mtg_given == 1 else 4)), soft)
    return hard / 1000


def shorten_clock(go_line, margin):
    """The desktop gets slightly less time, to leave room for the trip back over the network."""
    def cut(m):
        return f"{m.group(1)} {max(int(m.group(2)) - margin, 1)}"
    return re.sub(r"\b(wtime|btime|movetime) (\d+)", cut, go_line)


class Team:
    def __init__(self, cfg):
        self.cfg = cfg
        self.laptop = Laptop(cfg["engine"])
        self.desktop = None
        self.connecting = False
        self.quitting = False
        self.last_attempt = 0
        self.options = {}               # setoption lines by option name, re-sent after a reconnect
        self.position = "position startpos"
        self.search = None
        self.counts = collections.Counter()

    # ---- output to lichess-bot
    @staticmethod
    def out(line):
        sys.stdout.write(line + "\n")
        sys.stdout.flush()

    # ---- desktop connection
    def maybe_connect(self):
        if not self.cfg["host"] or self.quitting or self.connecting or (self.desktop and self.desktop.alive):
            return
        if time.time() - self.last_attempt < self.cfg["reconnect_every"]:
            return
        self.connecting = True
        self.last_attempt = time.time()

        def attempt():
            events.put(("connected", connect_desktop(self.cfg)))
        threading.Thread(target=attempt, daemon=True).start()

    def desktop_up(self, sock):
        self.connecting = False
        if sock is None:
            return
        self.desktop = Desktop(sock)
        log(f"desktop connected ({self.cfg['host']})")
        for line in self.options.values():
            self.desktop.send(line)
        self.desktop.send("ucinewgame")

    def desktop_down(self, why):
        if self.desktop and self.desktop.alive:
            log(f"desktop lost: {why}")
            self.desktop.close()
        if self.search and self.search.desktop_used:
            self.search.desktop_used = False
            if self.search.laptop_info and self.search.laptop_best is None:
                self.out(self.search.laptop_info)       # lichess-bot sees the laptop's progress from here on
        self.last_attempt = time.time()

    # ---- commands from lichess-bot
    def command(self, line):
        words = line.split()
        if not words:
            return True
        cmd = words[0]
        if cmd == "quit":
            self.quitting = True
            self.laptop.send("quit")
            if self.desktop:
                self.desktop.send("quit")
                self.desktop.close()
            return False
        if cmd == "setoption" and len(words) >= 3:
            name = " ".join(words[2:words.index("value")] if "value" in words else words[2:])
            self.options[name.lower()] = line
            self.laptop.send(line)
            if self.desktop and self.desktop.alive:
                self.desktop.send(line)
        elif cmd == "position":
            self.position = line
            self.laptop.send(line)
        elif cmd == "ucinewgame":
            self.laptop.send(line)
            if self.desktop and self.desktop.alive:
                self.desktop.send(line)
        elif cmd == "go":
            self.start_search(line)
        elif cmd == "ponderhit":
            self.laptop.send(line)
            if self.search:
                self.search.ponder = False
                self.search.started = time.time()
                if self.search.desktop_used:
                    self.desktop.send(line)
        elif cmd == "stop":
            self.laptop.send(line)
            if self.search:
                self.search.stop_time = time.time()
                if self.search.desktop_used:
                    self.desktop.send(line)
        else:                                       # uci, isready, anything else: the laptop answers
            self.laptop.send(line)
        return True

    def start_search(self, go_line):
        words = go_line.split()
        cap = desktop_cap(go_line, side_to_move(self.position))
        if cap is not None:
            cap += self.cfg["lan_margin_ms"] / 1000     # the desktop's answer still has to travel back
        s = Search(go_line, cap, "ponder" in words)
        self.search = s
        self.laptop.pending.append(s.id)
        self.laptop.send(go_line)
        if self.desktop and self.desktop.alive:
            s.desktop_used = True
            self.desktop.pending.append(s.id)
            self.desktop.send(self.position)
            self.desktop.send(shorten_clock(go_line, self.cfg["lan_margin_ms"]))

    # ---- output from the Rubys
    def laptop_line(self, line):
        if line is None:
            log("laptop ruby.exe stopped; quitting")
            return False
        s = self.search
        current = s is not None and self.laptop.pending and self.laptop.pending[0] == s.id
        if line.startswith("bestmove"):
            sid = self.laptop.pending.popleft() if self.laptop.pending else None
            if s and sid == s.id:
                s.laptop_best = line
            return True
        if current and line.startswith("info string time soft"):
            hard = number_after(line.split(), "hard")   # the laptop Ruby's own hard limit: wait no longer
            if hard is not None:
                s.cap = hard / 1000 + self.cfg["lan_margin_ms"] / 1000
        if not line.startswith("info") or not self.laptop.pending:
            self.out(line)                          # id/option/uciok/readyok, and info while idle
        elif current:
            if s.desktop_used:
                if " score " in line:
                    s.laptop_info = line            # kept in case the desktop drops out
            else:
                self.out(line)
        return True

    def desktop_line(self, gen, line):
        d = self.desktop
        if d is None or gen != d.gen or not d.alive:
            return
        if line in ("connection closed", "went silent (power cut?)"):
            self.desktop_down(line)
            return
        d.last_heard = time.time()
        if line == "#alive":
            return
        if line == "#engine-dead":
            self.desktop_down("the desktop's ruby.exe stopped")
            return
        s = self.search
        if line.startswith("bestmove"):
            sid = d.pending.popleft() if d.pending else None
            if s and sid == s.id and s.desktop_used:
                s.desktop_best = line
            return
        if s and s.desktop_used and d.pending and d.pending[0] == s.id and line.startswith("info"):
            self.out(line)

    # ---- deciding
    def decide(self):
        s = self.search
        if s is None or (s.ponder and s.stop_time is None):
            return                                  # while pondering nothing is played
        now = time.time()
        if s.desktop_best:
            self.finish("desktop", s.desktop_best)
            return
        if not s.desktop_used:
            if s.laptop_best:
                self.finish("laptop" if self.cfg["host"] else "laptop only", s.laptop_best)
            return
        if s.laptop_best is None:
            return                                  # the laptop is still thinking too; keep waiting
        late = (s.stop_time is not None and now - s.stop_time > self.cfg["stop_wait"]) or \
               (s.cap is not None and now - s.started > s.cap)
        if late:
            self.finish("laptop (desktop too slow)", s.laptop_best)

    def finish(self, source, bestmove):
        s = self.search
        self.search = None
        if source.startswith("laptop") and s.desktop_used:
            if s.laptop_info:
                self.out(s.laptop_info)
            self.desktop.send("stop")               # its answer arrives later and is ignored
        if source == "desktop":
            self.laptop.send("stop")
        self.out(bestmove)
        took = time.time() - s.started
        if s.ponder:                                # a ponder lichess-bot stopped: its move is thrown away
            log(f"ponder stopped after {took:.2f}s")
            return
        self.counts[source.split(" ")[0]] += 1
        detail = ""
        if s.laptop_best and s.desktop_best:
            same = s.laptop_best.split()[1] == s.desktop_best.split()[1]
            detail = " (laptop agreed)" if same else f" (laptop had {s.laptop_best.split()[1]})"
        log(f"{bestmove.split()[1]} from {source} after {took:.2f}s{detail}; "
            f"so far desktop {self.counts['desktop']}, laptop {self.counts['laptop']}")

    def tick(self):
        d = self.desktop
        if d and d.alive and time.time() - d.last_heard > self.cfg["alive_timeout"]:
            self.desktop_down(f"silent for {time.time() - d.last_heard:.1f}s (power cut?)")
        self.maybe_connect()                        # in the background; used from the next search on
        self.decide()


def read_stdin():
    for line in sys.stdin:
        events.put(("gui", line.strip()))
    events.put(("gui", "quit"))


def main():
    cfg = load_config()
    team = Team(cfg)
    log(f"started; desktop {cfg['host'] or '(none set)'}")
    team.maybe_connect()
    threading.Thread(target=read_stdin, daemon=True).start()
    running = True
    while running:
        try:
            source, data = events.get(timeout=0.02)
        except queue.Empty:
            team.tick()
            continue
        if source == "gui":
            running = team.command(data)
        elif source == "laptop":
            running = team.laptop_line(data)
        elif source == "desktop":
            team.desktop_line(*data)
        elif source == "connected":
            team.desktop_up(data)
        team.tick()
    try:
        team.laptop.proc.wait(3)
    except subprocess.TimeoutExpired:
        team.laptop.proc.kill()


if __name__ == "__main__":
    main()
