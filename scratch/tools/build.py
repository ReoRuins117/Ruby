"""Builds both Scratch projects.

  python scratch/tools/build.py [--net engine/ruby_small.bin] [--goboscript PATH]

  ruby.sb3     uploadable to scratch.mit.edu: classic eval in Scratch, the 256 network
               (data/, from ruby_small_v2.bin) in TurboWarp.
  ruby_tw.sb3  TurboWarp only: the engine's own 8-bucket 512 network. Its first layer is about
               3.1M weights, a ~13 MB project.json, past the 5 MB scratch.mit.edu accepts.

The 512 network's data is written to scratch/data512/ (not in git) from --net each time, with
reference evaluations for the self-test worked out in Python. lib/config.gs picks the network
while building and is left empty (the uploadable build) afterwards.
"""
import argparse
import os
import shutil
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SCRATCH = os.path.dirname(HERE)
ROOT = os.path.dirname(SCRATCH)
sys.path.insert(0, HERE)
import gen_data  # noqa: E402

CONFIG = os.path.join(SCRATCH, "lib", "config.gs")
CONFIG_TEXT = "# config.gs - build settings, rewritten by tools/build.py. Empty: the Scratch-uploadable build.\n"
DEFAULT_GOBOSCRIPT = r"C:\Users\joshu\RubyTraining\tools\goboscript\goboscript.exe"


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


def build(goboscript, config, output):
    with open(CONFIG, "w", newline="\n") as fh:
        fh.write(CONFIG_TEXT + config)
    result = subprocess.run([goboscript, "build", "-i", SCRATCH, "-o", os.path.join(SCRATCH, output)],
                            capture_output=True, text=True)
    text = result.stdout + result.stderr
    if result.returncode != 0 or "error" in text.lower():
        print(text)
        sys.exit(f"building {output} failed")
    size = os.path.getsize(os.path.join(SCRATCH, output)) / 1e6
    print(f"{output}: {size:.1f} MB")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--net", default=os.path.join(ROOT, "engine", "ruby_small.bin"))
    parser.add_argument("--goboscript")
    args = parser.parse_args()
    goboscript = find_goboscript(args.goboscript)
    write_net512(args.net)
    try:
        build(goboscript, "", "ruby.sb3")
        build(goboscript, "%define NET512\n", "ruby_tw.sb3")
    finally:
        with open(CONFIG, "w", newline="\n") as fh:
            fh.write(CONFIG_TEXT)


if __name__ == "__main__":
    main()
