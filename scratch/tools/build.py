"""Builds both Scratch projects.

  python scratch/tools/build.py [--net engine/ruby_small.bin] [--goboscript PATH] [--tests]

  ruby.sb3     uploadable to scratch.mit.edu: classic eval in Scratch, the 256 network
               (data/, from ruby_small_v2.bin) in TurboWarp.
  ruby_tw.sb3  TurboWarp only: the engine's own 8-bucket 512 network. Its first layer is about
               3.1M weights, a ~13 MB project.json, past the 5 MB scratch.mit.edu accepts.

The 512 network's data is written to scratch/data512/ (not in git) from --net each time, with
reference evaluations for the self-test worked out in Python. lib/config.gs picks the network
(and --tests the self-tests in lib/tests.gs) while building, and is left empty afterwards.

After goboscript, each project is touched up:
  - list items that are all numbers are stored as JSON numbers instead of text, so the project is
    smaller and Scratch doesn't convert ~3M strings when reading the weights;
  - an empty sprite "Start" goes first. The editor opens on the first sprite, and opening one
    with thousands of blocks takes a long time.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
SCRATCH = os.path.dirname(HERE)
ROOT = os.path.dirname(SCRATCH)
sys.path.insert(0, HERE)
import gen_data  # noqa: E402

CONFIG = os.path.join(SCRATCH, "lib", "config.gs")
CONFIG_TEXT = "# config.gs - build settings, rewritten by tools/build.py. Empty: the Scratch-uploadable build.\n"
DEFAULT_GOBOSCRIPT = r"C:\Users\joshu\RubyTraining\tools\goboscript\goboscript.exe"
NUMBER = re.compile(r"-?\d+(\.\d+)?")
START_NOTE = (
    "Ruby, a chess engine in Scratch.\n\n"
    "Press the green flag to play. The board, the engine and the buttons are all in the sprite "
    "\"ruby\" ({blocks} blocks, so it takes a while to open). This sprite is empty so that the "
    "project opens quickly in the editor.\n\n"
    "{eval_note}"
)


def find_goboscript(given):
    for candidate in (given, shutil.which("goboscript"), DEFAULT_GOBOSCRIPT):
        if candidate and os.path.exists(candidate):
            return candidate
    sys.exit("goboscript not found: pass --goboscript PATH")


def write_net512(net_path):
    folder = os.path.join(SCRATCH, "data512")
    os.makedirs(folder, exist_ok=True)
    q = gen_data.read_net(net_path, hidden_expected=512)
    assert q["buckets"] == 8, "the TurboWarp build expects an 8-bucket network"
    gen_data.write_net(q, folder)
    evals = gen_data.write_tests(q, folder)
    print(f"data512/ written from {net_path}; test evals {' '.join(map(str, evals))}")


def as_number(text):
    return int(text) if "." not in text else float(text)


def touch_up(path, eval_note):
    """Number lists as numbers, and an empty "Start" sprite in front of the engine's."""
    with zipfile.ZipFile(path) as zin:
        files = {info.filename: zin.read(info.filename) for info in zin.infolist()}
    project = json.loads(files["project.json"])
    targets = project["targets"]
    stage = next(t for t in targets if t["isStage"])
    sprites = [t for t in targets if not t["isStage"]]
    for target in targets:
        for lst in target["lists"].values():
            items = lst[1]
            if items and all(isinstance(v, str) and NUMBER.fullmatch(v) for v in items):
                lst[1] = [as_number(v) for v in items]
    engine = next(t for t in sprites if t["name"] == "ruby")
    blank = next(c for c in engine["costumes"] if c["name"] == "blank")
    blocks = sum(1 for b in engine["blocks"].values() if isinstance(b, dict) and not b.get("shadow"))
    start = {
        "isStage": False, "name": "Start", "variables": {}, "lists": {}, "broadcasts": {}, "blocks": {},
        "comments": {"start_note": {"blockId": None, "x": 40, "y": 40, "width": 460, "height": 220,
                                    "minimized": False,
                                    "text": START_NOTE.format(blocks=f"{blocks:,}", eval_note=eval_note)}},
        "currentCostume": 0, "costumes": [dict(blank)], "sounds": [], "volume": 100, "layerOrder": 1,
        "visible": False, "x": 0, "y": 0, "size": 100, "direction": 90, "draggable": False,
        "rotationStyle": "all around",
    }
    for sprite in sprites:
        sprite["layerOrder"] = sprite.get("layerOrder", 1) + 1
    project["targets"] = [stage, start] + sprites
    files["project.json"] = json.dumps(project, separators=(",", ":")).encode()
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zout:
        for name, data in files.items():
            zout.writestr(name, data)
    return blocks, len(files["project.json"])


def build(goboscript, config, output, eval_note):
    with open(CONFIG, "w", newline="\n") as fh:
        fh.write(CONFIG_TEXT + config)
    path = os.path.join(SCRATCH, output)
    result = subprocess.run([goboscript, "build", "-i", SCRATCH, "-o", path], capture_output=True, text=True)
    text = result.stdout + result.stderr
    if result.returncode != 0 or "error" in text.lower():
        print(text)
        sys.exit(f"building {output} failed")
    blocks, json_size = touch_up(path, eval_note)
    print(f"{output}: {os.path.getsize(path) / 1e6:.1f} MB, project.json {json_size / 1e6:.1f} MB, "
          f"{blocks:,} blocks")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--net", default=os.path.join(ROOT, "engine", "ruby_small.bin"))
    parser.add_argument("--goboscript")
    parser.add_argument("--tests", action="store_true", help="include the self-tests (lib/tests.gs)")
    args = parser.parse_args()
    goboscript = find_goboscript(args.goboscript)
    write_net512(args.net)
    tests = "%define TESTS\n" if args.tests else ""
    try:
        build(goboscript, tests, "ruby.sb3",
              "In TurboWarp it evaluates with a small version of Ruby's network; in Scratch, which "
              "is much slower, with a piece-square table. For full strength, use ruby_tw.sb3 in "
              "TurboWarp.")
        build(goboscript, tests + "%define NET512\n", "ruby_tw.sb3",
              "This version carries Ruby's full network (about 3 million weights) and is meant "
              "for TurboWarp: it is too big to upload to scratch.mit.edu.")
    finally:
        with open(CONFIG, "w", newline="\n") as fh:
            fh.write(CONFIG_TEXT)


if __name__ == "__main__":
    main()
