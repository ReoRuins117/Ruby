"""Builds the data files and costumes the Scratch version of Ruby compiles in.

  python scratch/tools/gen_data.py [network.bin]

Writes scratch/data/*.txt (one list item per line) and scratch/costumes/*.svg. Run it again after
changing the network, the fitted evaluation or the artwork; goboscript only reads the results.

  network   ruby_small_v2.bin by default: version 1 (one king bucket), 256 hidden, 32 second-layer,
            for the Scratch-uploadable build. tools/build.py writes the 512 network for TurboWarp.
  zobrist   46-bit keys that are added and subtracted instead of XORed (Scratch has no XOR). A
            position's key is a sum of at most ~36 of them, so it stays exact below 2^53.
  classic   a tapered piece-square table fitted to the training shards' evals, used in vanilla
            Scratch where the network is too slow.
  book      the most played opening moves from Opening_Book.json, keyed by position.
"""
import json
import os
import random
import struct
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SCRATCH = os.path.dirname(HERE)
ROOT = os.path.dirname(SCRATCH)
DATA = os.path.join(SCRATCH, "data")
COSTUMES = os.path.join(SCRATCH, "costumes")


def write_list(name, values, folder=None):
    with open(os.path.join(folder or DATA, name + ".txt"), "w", newline="\n") as fh:
        for v in values:
            fh.write(f"{v}\n")


# ---------------------------------------------------------------- network
# King bucket by the king's square from its own side's view (index 0 = a8), as in nnue.cpp.
KING_BUCKET = [7] * 32 + [6] * 16 + [4, 4, 5, 5, 5, 5, 4, 4] + [0, 1, 2, 3, 3, 2, 1, 0]


def read_net(path, hidden_expected=256):
    """Version 1 (one bucket, 768 inputs) or 2 (8 king buckets, 6144 inputs) networks."""
    with open(path, "rb") as fh:
        magic, version, inputs, hidden, hidden2 = struct.unpack("<4sIIII", fh.read(20))
        assert magic == b"RUBY" and (version, inputs) in ((1, 768), (2, 6144)), "unexpected network file"

        def take(dtype, *shape):
            n = int(np.prod(shape))
            return np.frombuffer(fh.read(n * np.dtype(dtype).itemsize), dtype=dtype).reshape(shape).astype(np.int64)

        q = dict(ft_w=take("<i2", inputs, hidden), ft_b=take("<i2", hidden),
                 l1_w=take("<i2", hidden2, 2 * hidden), l1_b=take("<i4", hidden2),
                 l2_w=take("<i2", hidden2, hidden2), l2_b=take("<i4", hidden2),
                 out_w=take("<i2", hidden2), out_b=take("<i4", 1))
        assert not fh.read(1), "extra bytes at the end of the network file"
    assert hidden == hidden_expected and hidden2 == 32, f"the Scratch code assumes {hidden_expected} and 32"
    q["buckets"] = inputs // 768
    return q


def king_key(index):
    """Bucket * 2 + mirrored for a king on index (a8 = 0 from its own side's view)."""
    return KING_BUCKET[index] * 2 + ((index & 7) >= 4)


def mover_features(board64, buckets=1):
    """Dataset board (a8 = 0 from the mover's view, 1-6 mine, 7-12 theirs) -> (mine, theirs) feature lists."""
    key_m = key_t = 0
    if buckets > 1:
        key_m = king_key(list(board64).index(6))
        key_t = king_key(list(board64).index(12) ^ 56)
    mine, theirs = [], []
    for idx, kind in enumerate(board64):
        if not kind:
            continue
        mine.append((key_m >> 1) * 768 + (idx ^ (7 * (key_m & 1))) * 12 + kind - 1)
        # The opponent's view: flip the board vertically and swap whose pieces are whose.
        code = kind - 6 if kind > 6 else kind + 6
        theirs.append((key_t >> 1) * 768 + ((idx ^ 56) ^ (7 * (key_t & 1))) * 12 + code - 1)
    return mine, theirs


def net_eval(q, boards):
    """Exact integer evaluation (as nnue.cpp) for dataset-layout boards, mover-relative centipawns."""
    out = np.empty(len(boards), dtype=np.int64)
    for start in range(0, len(boards), 4096):
        chunk = boards[start:start + 4096]
        n = len(chunk)
        inputs = q["ft_w"].shape[0]
        xm = np.zeros((n, inputs), dtype=np.int64)
        xt = np.zeros((n, inputs), dtype=np.int64)
        for i, b in enumerate(chunk):
            m, t = mover_features(b, q["buckets"])
            xm[i, m] = 1
            xt[i, t] = 1
        am = np.clip(q["ft_b"] + xm @ q["ft_w"], 0, 255)
        at = np.clip(q["ft_b"] + xt @ q["ft_w"], 0, 255)
        x = np.concatenate([am, at], axis=1)
        h1 = np.clip((q["l1_b"] + x @ q["l1_w"].T) >> 8, 0, 255)
        h2 = np.clip((q["l2_b"] + h1 @ q["l2_w"].T) >> 8, 0, 255)
        o = q["out_b"][0] + h2 @ q["out_w"]
        out[start:start + n] = np.trunc(o * 400 / (1024 * 255)).astype(np.int64)
    return out


def write_net(q, folder=None):
    write_list("ft_w", q["ft_w"].reshape(-1), folder)          # feature * hidden + i
    write_list("ft_b", q["ft_b"], folder)
    write_list("l1_w", q["l1_w"].T.reshape(-1), folder)        # input * 32 + j (transposed: inputs are sparse)
    write_list("l1_b", q["l1_b"], folder)
    write_list("l2_w", q["l2_w"].reshape(-1), folder)          # j * 32 + i
    write_list("l2_b", q["l2_b"], folder)
    write_list("out_w", q["out_w"], folder)
    write_list("out_b", q["out_b"], folder)


# ---------------------------------------------------------------- FEN helpers (a1 = 0 squares)
PIECES = "PNBRQKpnbrqk"


def parse_fen(fen):
    parts = fen.split()
    sq = [0] * 64
    rank, file = 7, 0
    for c in parts[0]:
        if c == "/":
            rank -= 1
            file = 0
        elif c.isdigit():
            file += int(c)
        else:
            sq[rank * 8 + file] = PIECES.index(c) + 1
            file += 1
    side = 0 if parts[1] == "w" else 1
    rights = parts[2] if len(parts) > 2 else "-"
    castle = sum(bit for ch, bit in (("K", 1), ("Q", 2), ("k", 4), ("q", 8)) if ch in rights)
    return sq, side, castle


def to_dataset(sq, side):
    """a1-indexed board + side -> mover-relative dataset layout."""
    out = [0] * 64
    for s, p in enumerate(sq):
        if not p:
            continue
        kind = (p - 1) % 6 + 1
        mine = (p <= 6) == (side == 0)
        idx = (s ^ 56) if side == 0 else s                  # a8 = 0 from the mover's view
        out[idx] = kind if mine else kind + 6
    return out


# ---------------------------------------------------------------- zobrist and book
def make_zobrist():
    rng = random.Random(20240607)
    zp = [rng.getrandbits(46) for _ in range(12 * 64)]      # (piece - 1) * 64 + square
    zc = [rng.getrandbits(46) for _ in range(16)]
    zep = [rng.getrandbits(46) for _ in range(8)]
    zside = rng.getrandbits(46)
    write_list("zobrist", zp + zc + zep + [zside])
    return zp, zc, zside


def book_key(fen, zp, zc, zside):
    """The Scratch board's hash without its en passant term."""
    sq, side, castle = parse_fen(fen)
    h = sum(zp[(p - 1) * 64 + s] for s, p in enumerate(sq) if p) + zc[castle]
    if side:
        h += zside
    return h


def write_book(zp, zc, zside, min_games=150, max_ply=14):
    with open(os.path.join(ROOT, "Opening_Book.json")) as fh:
        book = json.load(fh)
    keys, moves = [], []
    for fen, counts in book.items():
        total = sum(counts.values())
        parts = fen.split()
        ply = (int(parts[5]) - 1) * 2 + (parts[1] == "b") if len(parts) > 5 else 0
        if total < min_games or ply > max_ply:
            continue
        good = sorted(((n, m) for m, n in counts.items() if n * 20 >= total), reverse=True)[:6]
        if not good:
            continue
        keys.append(book_key(fen, zp, zc, zside))
        moves.append(" ".join(f"{m}:{n}" for n, m in good))
    assert len(set(keys)) == len(keys), "book key collision"
    write_list("book_key", keys)
    write_list("book_moves", moves)
    return len(keys)


# ---------------------------------------------------------------- classic evaluation
PHASE = [0, 0, 1, 1, 2, 4, 0]


def fit_classic(shards=4, limit=600_000):
    """Mover-relative tapered piece-square tables fitted to the shards' evals (ridge regression)."""
    files = sorted(f for f in os.listdir(os.path.join(ROOT, "parsed")) if f.startswith("shard_"))[:shards]
    boards, cps = [], []
    for f in files:
        z = np.load(os.path.join(ROOT, "parsed", f))
        keep = np.abs(z["cp"].astype(np.int64)) < 1500
        boards.append(z["boards"][keep])
        cps.append(z["cp"][keep].astype(np.float64))
    boards = np.concatenate(boards)[:limit]
    cps = np.concatenate(cps)[:limit]
    n = len(boards)
    kinds = boards.astype(np.int64)
    present = kinds > 0
    feat = np.where(present, np.arange(64)[None, :] * 12 + kinds - 1, 0)
    phase = np.zeros(n)
    for k in range(1, 13):
        phase += (kinds == k).sum(axis=1) * PHASE[(k - 1) % 6 + 1]
    phase = np.minimum(phase, 24) / 24.0
    # Normal equations over 1536 features: [mg tables | eg tables].
    ata = np.zeros((1536, 1536))
    atb = np.zeros(1536)
    for start in range(0, n, 4000):
        sl = slice(start, start + 4000)
        m = len(kinds[sl])
        x = np.zeros((m, 1536))
        rows = np.repeat(np.arange(m), 64)
        f = feat[sl].reshape(-1)
        p = present[sl].reshape(-1)
        ph = np.repeat(phase[sl], 64)
        np.add.at(x, (rows[p], f[p]), ph[p])
        np.add.at(x, (rows[p], f[p] + 768), 1 - ph[p])
        ata += x.T @ x
        atb += x.T @ cps[sl]
    ata += np.eye(1536) * 50.0
    w = np.linalg.solve(ata, atb)
    tables = np.round(w).astype(np.int64)
    write_list("classic", tables)                             # [mg | eg], feature = mover index * 12 + code - 1
    return n, tables


# ---------------------------------------------------------------- font (strokes on a 4 x 6 grid)
FONT = {
    "A": "0,0 0,4 2,6 4,4 4,0|0,3 4,3", "B": "0,0 0,6 3,6 4,5 4,4 3,3 0,3|3,3 4,2 4,1 3,0 0,0",
    "C": "4,6 1,6 0,5 0,1 1,0 4,0", "D": "0,0 0,6 2,6 4,4 4,2 2,0 0,0", "E": "4,6 0,6 0,0 4,0|0,3 3,3",
    "F": "4,6 0,6 0,0|0,3 3,3", "G": "4,5 3,6 1,6 0,5 0,1 1,0 3,0 4,1 4,3 2,3", "H": "0,0 0,6|4,0 4,6|0,3 4,3",
    "I": "1,6 3,6|2,6 2,0|1,0 3,0", "J": "4,6 4,1 3,0 1,0 0,1", "K": "0,0 0,6|4,6 0,2|1,3 4,0",
    "L": "0,6 0,0 4,0", "M": "0,0 0,6 2,3 4,6 4,0", "N": "0,0 0,6 4,0 4,6", "O": "1,0 0,1 0,5 1,6 3,6 4,5 4,1 3,0 1,0",
    "P": "0,0 0,6 3,6 4,5 4,4 3,3 0,3", "Q": "1,0 0,1 0,5 1,6 3,6 4,5 4,1 3,0 1,0|2,2 4,0",
    "R": "0,0 0,6 3,6 4,5 4,4 3,3 0,3|2,3 4,0", "S": "4,5 3,6 1,6 0,5 0,4 1,3 3,3 4,2 4,1 3,0 1,0 0,1",
    "T": "0,6 4,6|2,6 2,0", "U": "0,6 0,1 1,0 3,0 4,1 4,6", "V": "0,6 2,0 4,6", "W": "0,6 1,0 2,3 3,0 4,6",
    "X": "0,0 4,6|0,6 4,0", "Y": "0,6 2,3 4,6|2,3 2,0", "Z": "0,6 4,6 0,0 4,0",
    "0": "1,0 0,1 0,5 1,6 3,6 4,5 4,1 3,0 1,0|0,1 4,5", "1": "1,5 2,6 2,0|1,0 3,0", "2": "0,5 1,6 3,6 4,5 4,4 0,0 4,0",
    "3": "0,5 1,6 3,6 4,5 4,4 3,3 4,2 4,1 3,0 1,0 0,1|1,3 3,3", "4": "3,0 3,6 0,2 4,2",
    "5": "4,6 0,6 0,3 3,3 4,2 4,1 3,0 0,0", "6": "4,5 3,6 1,6 0,5 0,1 1,0 3,0 4,1 4,2 3,3 0,3",
    "7": "0,6 4,6 1,0", "8": "1,3 0,4 0,5 1,6 3,6 4,5 4,4 3,3 1,3 0,2 0,1 1,0 3,0 4,1 4,2 3,3",
    "9": "0,1 1,0 3,0 4,1 4,5 3,6 1,6 0,5 0,4 1,3 4,3",
    ".": "2,0 2,0.4", ",": "2,0.6 1.5,-0.6", ":": "2,1 2,1.4|2,4 2,4.4", "-": "1,3 3,3", "+": "0.5,3 3.5,3|2,1.5 2,4.5",
    "/": "0,0 4,6", "(": "3,6 2,5 1.5,3 2,1 3,0", ")": "1,6 2,5 2.5,3 2,1 1,0", "=": "0.5,2 3.5,2|0.5,4 3.5,4",
    "#": "1,0 1.5,6|2.5,0 3,6|0,2 4,2|0,4 4,4", "!": "2,6 2,2|2,0 2,0.4", "?": "0,5 1,6 3,6 4,5 4,4 2,3 2,2|2,0 2,0.4",
    "'": "2,6 2,4.5", ">": "0.5,5 3.5,3 0.5,1", "<": "3.5,5 0.5,3 3.5,1", "%": "0,0 4,6|0.5,5.5 0.5,5|3.5,0.5 3.5,1",
    "*": "2,1 2,5|0.5,2 3.5,4|0.5,4 3.5,2", "_": "0,-0.5 4,-0.5", "[": "3,6 1.5,6 1.5,0 3,0", "]": "1,6 2.5,6 2.5,0 1,0",
    "|": "2,-0.5 2,6.5", "~": "0,3 1,4 3,2 4,3", "$": "4,5 1,5 0,4 1,3 3,3 4,2 3,1 0,1|2,6 2,0",
}
CHARSET = " ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.,:-+/()=#!?'><%*_[]|~$"


def write_font():
    """chars: the character set (item n = character n). font_start/font_len: segments of character n.
    font_seg: x1, y1, x2, y2 per segment, grid units."""
    starts, lens, segs = [], [], []
    for ch in CHARSET:
        starts.append(len(segs) // 4 + 1)
        count = 0
        for stroke in FONT.get(ch, "").split("|"):
            if not stroke:
                continue
            pts = [tuple(float(v) for v in p.split(",")) for p in stroke.split()]
            if len(pts) == 1:
                pts.append(pts[0])
            for a, b in zip(pts, pts[1:]):
                segs += [a[0], a[1], b[0], b[1]]
                count += 1
        lens.append(count)
    write_list("font_chars", [("_space_" if c == " " else c) for c in CHARSET])
    write_list("font_start", starts)
    write_list("font_len", lens)
    write_list("font_seg", [f"{v:g}" for v in segs])


# ---------------------------------------------------------------- costumes
PIECE_PATHS = {
    # 40 x 40 artboard, pieces stand on y = 35.
    "P": ['<path d="M12.5 35 H27.5 V32.5 Q27.5 29.5 24 28.5 Q22 27 22.5 22.5 H17.5 Q18 27 16 28.5 Q12.5 29.5 12.5 32.5 Z"/>',
          '<circle cx="20" cy="17" r="5.2"/>'],
    "R": ['<path d="M11 35 H29 V31.5 H26.5 L25.5 19.5 H27.5 V11 H24 V14 H21.8 V11 H18.2 V14 H16 V11 H12.5 V19.5 H14.5 L13.5 31.5 H11 Z"/>',
          '<path d="M14.5 19.5 H25.5 M13.8 28.5 H26.2" fill="none" class="d"/>'],
    "B": ['<path d="M11.5 35 H28.5 V32 H11.5 Z"/>',
          '<path d="M14.5 31 Q13 24 20 11.5 Q27 24 25.5 31 Z"/>',
          '<circle cx="20" cy="9.5" r="2.3"/>',
          '<path d="M22.5 17.5 L18.5 22.5 M16.5 27.5 H23.5" fill="none" class="d"/>'],
    "N": ['<path d="M12 35 H29 V32 H27.5 Q29 22 25.5 15 Q22.5 9.5 17.5 8.5 L16.5 5.5 L14 9.5 Q10 12.5 9 17 L8 21 Q8.5 23.5 11 23 L14.5 21 Q16.5 20.5 18 18.5 Q17.5 23.5 14 27.5 L12.5 32 H12 Z"/>',
          '<circle cx="14.2" cy="13.5" r="1.2" class="e"/>',
          '<path d="M10.2 20.3 L11.4 19.6" fill="none" class="d"/>'],
    "Q": ['<path d="M11 35 H29 V32 H11 Z"/>',
          '<path d="M12.5 31 L9.5 14.5 L15.5 24 L16.5 11.5 L20 23 L23.5 11.5 L24.5 24 L30.5 14.5 L27.5 31 Z"/>',
          '<circle cx="9.5" cy="13" r="2"/><circle cx="16.5" cy="10" r="2"/><circle cx="23.5" cy="10" r="2"/><circle cx="30.5" cy="13" r="2"/>',
          '<path d="M13.5 28 H26.5" fill="none" class="d"/>'],
    "K": ['<path d="M11 35 H29 V32 H11 Z"/>',
          '<path d="M12.5 31 Q10.5 23.5 14.5 20 Q20 16.5 25.5 20 Q29.5 23.5 27.5 31 Z"/>',
          '<path d="M18.5 4.5 H21.5 V7.5 H24 V10.5 H21.5 V17.5 H18.5 V10.5 H16 V7.5 H18.5 Z"/>',
          '<path d="M14 27.5 H26" fill="none" class="d"/>'],
}


def piece_svg(letter, white):
    fill, stroke, detail = ("#fbf8f2", "#1c1c1c", "#1c1c1c") if white else ("#2a2a2e", "#0c0c0c", "#d8d4cc")
    body = "".join(PIECE_PATHS[letter])
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="40" height="40" viewBox="0 0 40 40">'
            f'<style>.d{{stroke:{detail};stroke-width:1.2}}.e{{fill:{detail};stroke:none}}</style>'
            f'<g fill="{fill}" stroke="{stroke}" stroke-width="1.5" stroke-linejoin="round" stroke-linecap="round">{body}</g></svg>\n')


def rect_svg(w, h, fill, opacity=1.0, rx=0):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">'
            f'<rect width="{w}" height="{h}" rx="{rx}" fill="{fill}" fill-opacity="{opacity}"/></svg>\n')


def write_costumes():
    os.makedirs(COSTUMES, exist_ok=True)
    files = {}
    for letter in "PNBRQK":
        files[f"w{letter}"] = piece_svg(letter, True)
        files[f"b{letter}"] = piece_svg(letter, False)
    files["sq_light"] = rect_svg(40, 40, "#ead9b9")
    files["sq_dark"] = rect_svg(40, 40, "#a87d5c")
    files["sq_last"] = rect_svg(40, 40, "#d9c33a", 0.45)
    files["sq_sel"] = rect_svg(40, 40, "#3d8bd9", 0.5)
    files["sq_check"] = rect_svg(40, 40, "#e0352b", 0.6)
    files["dot"] = ('<svg xmlns="http://www.w3.org/2000/svg" width="40" height="40" viewBox="0 0 40 40">'
                    '<circle cx="20" cy="20" r="6" fill="#1f3b2a" fill-opacity="0.45"/></svg>\n')
    files["ring"] = ('<svg xmlns="http://www.w3.org/2000/svg" width="40" height="40" viewBox="0 0 40 40">'
                     '<circle cx="20" cy="20" r="17.5" fill="none" stroke="#1f3b2a" stroke-opacity="0.45" stroke-width="4"/></svg>\n')
    files["blank"] = '<svg xmlns="http://www.w3.org/2000/svg" width="2" height="2" viewBox="0 0 2 2"></svg>\n'
    for name, text in files.items():
        with open(os.path.join(COSTUMES, name + ".svg"), "w", newline="\n") as fh:
            fh.write(text)
    with open(os.path.join(SCRATCH, "backdrop.svg"), "w", newline="\n") as fh:
        fh.write('<svg xmlns="http://www.w3.org/2000/svg" width="480" height="360" viewBox="0 0 480 360">'
                 '<rect width="480" height="360" fill="#23211f"/>'
                 '<rect x="334" y="4" width="142" height="352" rx="6" fill="#2f2c29"/></svg>\n')


# ---------------------------------------------------------------- reference evals for testing
TEST_FENS = [
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 b - - 0 10",
    "4k3/6KP/8/8/8/8/7p/8 w - - 0 1",
    "rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1",
    "6k1/5ppp/8/8/8/8/5PPP/3R2K1 b - - 0 1",
]


def write_tests(q, folder=None):
    boards = np.array([to_dataset(*parse_fen(f)[:2]) for f in TEST_FENS])
    evals = net_eval(q, boards)
    write_list("test_fens", TEST_FENS, folder)
    write_list("test_evals", evals, folder)
    return evals


def main():
    net = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "engine", "ruby_small_v2.bin")
    os.makedirs(DATA, exist_ok=True)
    q = read_net(net)
    write_net(q)
    print("network written from", net)
    zp, zc, zside = make_zobrist()
    print("book positions:", write_book(zp, zc, zside))
    n, _ = fit_classic()
    print("classic eval fitted on", n, "positions")
    write_font()
    write_costumes()
    print("test evals:", list(write_tests(q)))


if __name__ == "__main__":
    main()
