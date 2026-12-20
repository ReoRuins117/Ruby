# Ruby on two computers

The laptop keeps running lichess-bot. For every move, Ruby thinks on the laptop **and** on the
desktop at the same time, and plays the desktop's move. If the desktop is off, loses power, or
hasn't answered by the time the laptop's Ruby would have had to move, the laptop's own move is
played instead. The desktop can only make Ruby stronger; it can never make the bot go offline.

| File | Runs on | What it does |
|---|---|---|
| `ruby_team.py` | laptop | lichess-bot runs this instead of `ruby.exe`. It sends each position to both computers and picks the move. |
| `desktop_listener.py` | desktop | Waits for the laptop and starts a `desktop_ruby.exe` for each game. |
| `start_desktop.bat` | desktop | Starts the listener and restarts it if it stops. |
| `build_desktop.bat` | laptop | Builds `engine\desktop_ruby.exe`, a copy of Ruby that runs on any recent CPU. |
| `team_config.json` | both | Settings, including the shared key. Not in git. Both computers need the same key. |

## How a move is chosen

1. lichess-bot sends `position` and `go` to `ruby_team.py`.
2. The laptop's `ruby.exe` gets them as-is. The desktop gets them with 150 ms less on the clock,
   to cover the trip back over the network.
3. The desktop's `bestmove` is played as soon as it arrives.
4. The laptop's `bestmove` is played if the desktop:
   - isn't connected, or
   - goes silent for 1.2 s (the listener sends `#alive` every 0.3 s, so a power cut is noticed
     quickly), or
   - still hasn't answered when the laptop's Ruby reaches its own hard time limit (+150 ms).
5. While the desktop is off, the laptop tries to reconnect every 10 s in the background. A
   reconnected desktop is used from the next move.

Every move is logged in `remote/logs/team_<date>.log`, with which computer it came from and
whether the laptop agreed.

## Setting up the desktop

1. **Python 3.8 or later.** Only the standard library is used.
2. **These files, in the same folder layout as on the laptop:**
   - `remote\` (with the same `team_config.json`)
   - `engine\desktop_ruby.exe`
   - `engine\ruby_small.bin`
   - `Opening_Book.json`

   If the desktop is signed in to the same OneDrive, the Ruby folder syncs there by itself.
3. **Optional:** Syzygy tables. Set `desktop.syzygy_path` in `team_config.json` to where they are
   on the desktop.
4. **Start it.** Double-click `remote\start_desktop.bat`. The first time, Windows Firewall asks
   about Python: allow it on **private networks** only. The window prints the desktop's computer
   name.
5. **Keep it awake.** Set the desktop's power plan so it never goes to sleep while the listener is
   running.

## Setting up the laptop

1. Put the desktop's computer name (or its IP address) in `team_config.json` as `desktop_host`.
2. Point lichess-bot's `config.yml` at the stand-in engine:
   ```yaml
   engine:
     dir: "C:/path/to/Ruby/remote/"
     name: "ruby_team.py"
     interpreter: "C:/path/to/lichess-bot/venv/Scripts/python.exe"
     interpreter_options:
       - "-u"
     working_dir: "C:/path/to/Ruby/remote/"
   ```
   Everything else in `config.yml` stays the same. `uci_options` go to both computers, except that
   Threads, Hash and SyzygyPath on the desktop come from `team_config.json`.
3. Restart the bot.

To go back to the laptop on its own, put the old `dir`, `name` and `working_dir` back and remove
`interpreter`. Or leave the setup in place and set `desktop_host` to `""`.

## Settings in `team_config.json`

- `desktop.threads`: threads on the desktop, shared between the games in progress. `0` means all
  cores but two.
- `desktop.hash_mb`: hash for each game on the desktop.
- `laptop.lan_margin_ms`: how much less clock the desktop gets.
- `laptop.alive_timeout_ms`: how long a silent desktop is trusted.

## The listener's protocol (for adding jobs later)

Every connection to the listener is one job. The laptop's first line is:

```
hello <key> <job>
```

The listener then does the following:
- It refuses anything that isn't from a private (home network) address or doesn't have the right
  key.
- It hands the connection to the job named in `JOBS` at the bottom of `desktop_listener.py`.
- The job answers `welcome` when it's ready, or `error <reason>` and closes.

Each connection runs in its own thread, so a long job never holds up the games. For now the
only job is `engine`, which is one game. The planned training jobs (`sync` to copy `train.py`
and new data shards, `train` to run and resume training on the desktop's GPU) fit in as new
entries in `JOBS` with the same handshake.

## Keeping the two Rubys the same

`desktop_ruby.exe` must be built from the same source as the laptop's `ruby.exe`. Otherwise the
two computers are playing different versions of Ruby. After rebuilding `ruby.exe`, run:

```
remote\build_desktop.bat C:\path\to\the\engine\source
```

Then type `bench` into both exes. They should report the same node count.
