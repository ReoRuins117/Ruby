"""Ruby's desktop half: lets the laptop's lichess-bot use this computer's cores.

Run this on the desktop (double-click start_desktop.bat). It waits for the laptop's ruby_team.py to
connect over the home network, starts a ruby.exe for each game the laptop is playing, and passes
UCI lines both ways. The laptop stays in charge: if this computer goes off, the laptop plays on
with its own search.

Every connection is one job, and starts with one line from the laptop:
    hello <key> <job>
with the key from team_config.json. Only computers on the home network (private addresses) may
connect at all. Each connection runs in its own thread, so jobs never hold each other up. The job
types are in JOBS at the bottom; for now there is only "engine". Training and file copying are
meant to be added there later as new job types, with the same handshake. A job answers "welcome"
once it is ready, or "error <reason>" and closes.

The "engine" job is one game. On top of the plain UCI stream:
  - It sends "#alive" every 300 ms, so the laptop notices within about a second if this computer
    has lost power (a dead computer never closes its connections, it just goes silent).
  - Threads, Hash and SyzygyPath are this computer's own (from team_config.json), not the
    laptop's; the threads are shared out between the games in progress.

Only the Python standard library is needed (Python 3.8 or later).
"""
import hmac
import ipaddress
import json
import os
import socket
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
OWN_OPTIONS = {"threads", "hash", "syzygypath", "evalfile", "bookfile"}   # set here, not by the laptop

sessions_lock = threading.Lock()
sessions = []                          # the games being played, for sharing out threads


def log(msg):
    print(time.strftime("%H:%M:%S ") + msg, flush=True)


def load_config():
    path = os.environ.get("RUBY_TEAM_CONFIG") or os.path.join(HERE, "team_config.json")
    with open(path, encoding="utf-8") as f:
        cfg = json.load(f)
    desk = cfg.get("desktop", {})
    engine = desk.get("engine") or "../engine/ruby.exe"
    if not os.path.isabs(engine):
        engine = os.path.normpath(os.path.join(HERE, engine))
    return {
        "port": int(cfg.get("port", 47000)),
        "key": cfg["key"],
        "engine": engine,
        "threads": int(desk.get("threads") or max(1, (os.cpu_count() or 2) - 2)),
        "hash_mb": int(desk.get("hash_mb", 512)),
        "syzygy_path": desk.get("syzygy_path", ""),
        "max_games": int(desk.get("max_games", 4)),
        "test_freeze_after_go": float(desk.get("test_freeze_after_go", 0)),
    }


class EngineJob:
    """The "engine" job: one game the laptop is playing, with its own ruby.exe."""

    def __init__(self, cfg, conn, peer):
        self.cfg, self.conn, self.peer = cfg, conn, peer
        self.send_lock = threading.Lock()
        self.closed = threading.Event()
        self.frozen = False            # test only: act like a computer that just lost power
        self.threads = 0
        self.engine = None

    # ---- to the laptop
    def send(self, line):
        if self.frozen or self.closed.is_set():
            return
        try:
            with self.send_lock:
                self.conn.sendall((line + "\n").encode())
        except OSError:
            self.close()

    # ---- to ruby.exe
    def to_engine(self, line):
        try:
            self.engine.stdin.write(line + "\n")
            self.engine.stdin.flush()
        except (OSError, ValueError):
            self.close()

    def wanted_threads(self):
        with sessions_lock:
            games = max(1, len(sessions))
        return max(1, self.cfg["threads"] // games)

    def start_engine(self):
        """Start ruby.exe and give it this computer's options. True once it says readyok."""
        folder = os.path.dirname(self.cfg["engine"])
        self.engine = subprocess.Popen([self.cfg["engine"]], cwd=folder, stdin=subprocess.PIPE,
                                       stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                       text=True, bufsize=1,
                                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        self.to_engine("uci")
        self.threads = self.wanted_threads()
        self.to_engine(f"setoption name Threads value {self.threads}")
        self.to_engine(f"setoption name Hash value {self.cfg['hash_mb']}")
        if self.cfg["syzygy_path"]:
            self.to_engine(f"setoption name SyzygyPath value {self.cfg['syzygy_path']}")
        self.to_engine("isready")
        deadline = time.time() + 30
        while time.time() < deadline:
            line = self.engine.stdout.readline()
            if not line:
                return False
            if line.strip() == "readyok":
                return True
            if "ERROR" in line:
                log(f"  ruby.exe: {line.strip()}")
        return False

    def engine_reader(self):
        """ruby.exe's output, passed straight on to the laptop."""
        for line in self.engine.stdout:
            self.send(line.rstrip("\r\n"))
        if not self.closed.is_set():
            self.send("#engine-dead")
            log(f"  ruby.exe for {self.peer} stopped unexpectedly")
        self.close()

    def heartbeat(self):
        while not self.closed.wait(0.3):
            self.send("#alive")

    def freeze_later(self, seconds):
        time.sleep(seconds)
        log("  TEST: going silent, as if the power went out")
        self.frozen = True

    def run(self, reader):
        with sessions_lock:
            if len(sessions) >= self.cfg["max_games"]:
                log(f"refused {self.peer}: already playing {len(sessions)} games")
                self.send("error too many games")
                self.conn.close()
                return
            sessions.append(self)
        try:
            if not self.start_engine():
                log(f"ruby.exe did not start ({self.cfg['engine']})")
                return
            log(f"game connected from {self.peer} ({self.threads} threads)")
            self.send("welcome")
            threading.Thread(target=self.engine_reader, daemon=True).start()
            threading.Thread(target=self.heartbeat, daemon=True).start()
            for raw in reader:
                line = raw.strip()
                if not line:
                    continue
                words = line.split()
                if words[0] == "quit":
                    break
                if words[0] == "setoption" and len(words) >= 3 and words[1] == "name":
                    name = " ".join(words[2:words.index("value")] if "value" in words else words[2:])
                    if name.lower() in OWN_OPTIONS:
                        continue
                if words[0] == "go":
                    threads = self.wanted_threads()
                    if threads != self.threads:
                        self.threads = threads
                        self.to_engine(f"setoption name Threads value {threads}")
                    if self.cfg["test_freeze_after_go"] > 0 and "ponder" not in words:
                        threading.Thread(target=self.freeze_later,
                                         args=(self.cfg["test_freeze_after_go"],), daemon=True).start()
                self.to_engine(line)
        except OSError:
            pass
        finally:
            self.close()
            log(f"game from {self.peer} finished")

    def close(self):
        if self.closed.is_set():
            return
        self.closed.set()
        with sessions_lock:
            if self in sessions:
                sessions.remove(self)
        try:
            self.conn.close()
        except OSError:
            pass
        if self.engine and self.engine.poll() is None:
            try:
                self.engine.stdin.write("stop\nquit\n")
                self.engine.stdin.flush()
            except (OSError, ValueError):
                pass
            threading.Thread(target=self.reap, daemon=True).start()

    def reap(self):
        try:
            self.engine.wait(5)
        except subprocess.TimeoutExpired:
            self.engine.kill()


def run_engine_job(cfg, conn, peer, reader):
    EngineJob(cfg, conn, peer).run(reader)


# Job types, by the name the laptop gives in its hello line. Each gets (cfg, conn, peer, reader)
# in a thread of its own, and must answer "welcome" or "error <reason>".
JOBS = {
    "engine": run_engine_job,
}


def handle_connection(cfg, conn, peer):
    """Check the key, then hand the connection to its job."""
    reader = conn.makefile("r", encoding="utf-8", newline="\n")
    conn.settimeout(10)
    try:
        hello = reader.readline().split()
    except OSError:
        hello = []
    if len(hello) != 3 or hello[0] != "hello" or not hmac.compare_digest(hello[1], cfg["key"]):
        log(f"refused {peer}: wrong or missing key")
        conn.close()
        return
    job = JOBS.get(hello[2])
    if job is None:
        log(f"refused {peer}: unknown job {hello[2]!r}")
        try:
            conn.sendall(f"error unknown job {hello[2]}; this listener offers {' '.join(JOBS)}\n".encode())
        except OSError:
            pass
        conn.close()
        return
    conn.settimeout(None)
    job(cfg, conn, peer, reader)


def main():
    cfg = load_config()
    if not os.path.exists(cfg["engine"]):
        log(f"Can't find {cfg['engine']}. Set desktop.engine in team_config.json.")
        sys.exit(1)
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):    # Windows: refuse to share the port with a second copy
        server.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
    else:
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        server.bind(("0.0.0.0", cfg["port"]))
    except OSError:
        log(f"Port {cfg['port']} is in use: is the listener already running in another window?")
        sys.exit(1)
    server.listen()
    log(f"Ruby desktop listener on port {cfg['port']} (jobs: {', '.join(JOBS)}): {cfg['threads']} threads, "
        f"{cfg['hash_mb']} MB hash per game, engine {cfg['engine']}")
    log(f"This computer's name is {socket.gethostname()}; put that in team_config.json as desktop_host on the laptop.")
    log("Waiting for the laptop. Close this window to stop.")
    while True:
        conn, (addr, _) = server.accept()
        if not ipaddress.ip_address(addr).is_private:
            log(f"refused {addr}: not on the home network")
            conn.close()
            continue
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        threading.Thread(target=handle_connection, args=(cfg, conn, addr), daemon=True).start()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
