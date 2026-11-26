#!/usr/bin/env python3
"""
train_policy.py - train a small move-ordering "policy head" on top of a finished, frozen Ruby network.

  python train_policy.py --net ~/RubyTraining/v5/best.pt --net-bin engine/ruby_small.bin
                         --data C:/Users/joshu/RubyData/parsed_t76_moves --out ~/RubyTraining/policy_v5
  python train_policy.py --net ... --out ... --resume          # continue after the last finished pass
  python train_policy.py --net ... --out ... --export-only     # re-export best.pt

Then copy --out/ruby_policy.bin next to ruby.exe (or point the engine's PolicyFile option at it).

The eval network is not changed. The head reads its clipped feature layer - the same 2*hidden numbers
the engine's accumulator already holds at every node - and scores every quiet move by the piece that
moves and where it goes. The engine adds those scores to its quiet-move ordering at deeper nodes
(search.cpp: PolicyMul, PolicyDepth). Because the head is tied to one network's feature layer, it
must be retrained for every new network; the engine checks this with a fingerprint (see below).

Data: shard_*.npz files from convert_binpack.py that have a `move` column (shards converted before
that column existed are skipped, so convert into a fresh folder). The target is the move Stockfish
played from the position, which is always quiet: the converter drops captures, promotions and checks.
The last --val-files shards are held out for validation.

Head:
  a      = the frozen network's accumulator, clipped to 0..1, mover's half first (2 * hidden values)
  h      = clamp(w1 a + b1, 0, 1)                       (--width values, default 32)
  logits = w2 h + b2                                     (384 values)
  output = (piece type - 1) * 64 + destination square, piece type 1-6 = P N B R Q K of the mover,
           square mover-relative as in the dataset (0 = a8 from the mover's view)
Training is softmax cross-entropy over the outputs a quiet move could have (an empty destination,
a piece of that type present, pawns only to ranks 3-7), with the played move as the target.

Export file ruby_policy.bin (little-endian):
  header  char[4] "RPOL", u32 version (1), u32 inputs (2*hidden), u32 width, u32 outputs (384),
          u64 fingerprint = FNV-1a 64 of the network file the head was trained for
  w1      i16[width][inputs]   scale 256
  b1      i32[width]           scale 255*256, plus 128 so that >> 8 rounds to nearest
  w2      i16[384][width]      scale 256
  b2      i32[384]             scale 255*256
Integer inference in C (acc as for the eval):
  a       = clamp(acc, 0, 255), mover's values first
  h       = clamp((w1 a + b1) >> 8, 0, 255)
  logit   = w2[o] h + b2[o]                               (65280 = a logit of 1.0)
"""
import argparse, csv, glob, math, os, struct, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from train import (MAX_WEIGHT, NUM_FEATURES, Q_FT, Q_W, SHIFT, RubyNet, Stream, fnv1a64, learning_rate,
                   perspectives, quantise, save_checkpoint, weights_bytes)

OUTPUTS = 6 * 64
PIECE_NAMES = "PNBRQK"
# Quiet pawn moves land on ranks 3-7 from the mover's view: rows 1-5 of the a8-first board.
PAWN_TARGETS = torch.zeros(64, dtype=torch.bool)
PAWN_TARGETS[8:48] = True


# ----------------------------------------------------------------------------- model
class PolicyHead(nn.Module):
    def __init__(self, inputs, width=32):
        super().__init__()
        self.inputs, self.width = inputs, width
        self.l1 = nn.Linear(inputs, width)
        self.out = nn.Linear(width, OUTPUTS)
        with torch.no_grad():
            nn.init.constant_(self.l1.bias, 0.5)        # start inside the clipped ReLU's active range
            nn.init.zeros_(self.out.bias)

    def forward(self, a):
        return self.out(self.l1(a).clamp(0, 1))

    def limit_weights(self):
        """Keep weights small enough for the C engine's 32-bit integer sums."""
        with torch.no_grad():
            for layer in (self.l1, self.out):
                layer.weight.clamp_(-MAX_WEIGHT, MAX_WEIGHT)


def candidates(boards):
    """(n, 384) bool: the outputs a quiet move in this position could have."""
    codes = boards.long()
    empty = codes == 0
    present = torch.stack([(codes == t).any(1) for t in range(1, 7)], 1)          # (n, 6)
    allowed = present.unsqueeze(2) & empty.unsqueeze(1)                           # (n, 6, 64)
    allowed[:, 0] &= PAWN_TARGETS.to(boards.device)
    return allowed.reshape(len(boards), OUTPUTS)


def targets(boards, moves):
    """Output index of each played move, and which positions have a usable one."""
    frm, to = (moves & 63).long(), ((moves >> 6) & 63).long()
    rows = torch.arange(len(boards), device=boards.device)
    piece = boards[rows, frm].long()
    ok = (moves != 0) & (piece >= 1) & (piece <= 6) & (boards[rows, to] == 0)
    return (piece - 1).clamp(min=0) * 64 + to, ok


def masked_logits(head, net, boards):
    with torch.no_grad():
        a = net.accumulator(boards)
    return head(a).masked_fill(~candidates(boards), -1e9)


# ----------------------------------------------------------------------------- data
def has_moves(path):
    with np.load(path) as d:
        return "move" in d.files


def read_moves(path):
    with np.load(path) as d:
        quiet = (d["flags"] & 1) == 0
        return d["boards"][quiet], d["move"][quiet]


def count_moves(path):
    with np.load(path) as d:
        return int(((d["flags"] & 1) == 0).sum())


class MoveStream(Stream):
    """train.Stream, yielding (boards, moves) instead of (boards, cp, res)."""

    def load(self, group, seed):
        parts = [read_moves(f) for f in group]
        b, m = (np.concatenate([p[k] for p in parts]) for k in range(2))
        perm = np.random.default_rng(seed).permutation(len(m))
        return torch.from_numpy(b[perm]), torch.from_numpy(m[perm].astype(np.int32))


def split_files(dirs, val_files):
    files = []
    for d in dirs:
        found = sorted(glob.glob(os.path.join(d, "shard_*.npz")))
        usable = [f for f in found if has_moves(f)]
        if len(usable) < len(found):
            print(f"Note: {len(found) - len(usable)} of {len(found)} shards in {d} have no move column; skipped.")
        files += usable
    if len(files) <= val_files:
        sys.exit("ERROR: not enough shards with a move column. Convert a binpack with the current convert_binpack.py.")
    return files[:-val_files], files[-val_files:]


# ----------------------------------------------------------------------------- evaluation
@torch.no_grad()
def evaluate(head, net, boards, moves, device, batch=32768):
    head.eval()
    loss = top1 = top3 = rank = count = choices = 0.0
    for b, m in zip(boards.split(batch), moves.split(batch)):
        b, m = b.to(device), m.to(device)
        target, ok = targets(b, m)
        b, target = b[ok], target[ok]
        logits = masked_logits(head, net, b)
        picked = logits.gather(1, target.unsqueeze(1))
        better = (logits > picked).sum(1).float()                  # moves ranked above the played one
        loss += F.cross_entropy(logits, target, reduction="sum").item()
        top1 += (better == 0).sum().item()
        top3 += (better < 3).sum().item()
        rank += better.sum().item()
        choices += candidates(b).sum().item()
        count += len(b)
    head.train()
    n = max(count, 1)
    return dict(loss=loss / n, top1=top1 / n, top3=top3 / n, rank=1 + rank / n, choices=choices / n)


def show(name, r):
    print(f"{name}: loss {r['loss']:.4f} | played move first {100 * r['top1']:.1f}%, in top 3 {100 * r['top3']:.1f}% | "
          f"average rank {r['rank']:.2f} of {r['choices']:.1f} candidate outputs", flush=True)


def load_val(files, limit):
    boards, moves = [], []
    for f in files:
        b, m = read_moves(f)
        boards.append(b); moves.append(m)
        if sum(map(len, moves)) >= limit:
            break
    b, m = np.concatenate(boards)[:limit], np.concatenate(moves)[:limit]
    print(f"val: {len(m):,} positions from {len(files)} held-out shard(s)", flush=True)
    return torch.from_numpy(b), torch.from_numpy(m.astype(np.int32))


# ----------------------------------------------------------------------------- the frozen network
def load_net(path, device):
    ck = torch.load(path, map_location=device)
    net = RubyNet(ck["hidden"], ck.get("buckets", 1)).to(device)
    net.load_state_dict(ck["model"])
    net.eval().requires_grad_(False)
    return net


def fingerprint(net, net_bin):
    """FNV-1a of the network file the engine will load, checked against the checkpoint when given."""
    q = quantise(net)
    print("Fingerprinting the network...", flush=True)
    h = fnv1a64(weights_bytes(q))
    if net_bin:
        with open(net_bin, "rb") as fh:
            on_disk = fnv1a64(fh.read())
        if on_disk != h:
            sys.exit(f"ERROR: {net_bin} is not the export of --net. Train the head for the network the engine will use.")
    return h, q


# ----------------------------------------------------------------------------- C export
def quantise_head(head):
    def int_array(tensor, scale, dtype):
        info = np.iinfo(dtype)
        return np.rint(tensor.detach().cpu().numpy() * scale).clip(info.min, info.max).astype(dtype)

    bias_scale = Q_FT * Q_W
    return dict(w1=int_array(head.l1.weight, Q_W, np.int16),
                b1=int_array(head.l1.bias, bias_scale, np.int32) + Q_W // 2,
                w2=int_array(head.out.weight, Q_W, np.int16),
                b2=int_array(head.out.bias, bias_scale, np.int32))


def write_head(p, inputs, width, net_hash, path):
    tmp = path + ".tmp"
    with open(tmp, "wb") as fh:
        fh.write(struct.pack("<4sIIIIQ", b"RPOL", 1, inputs, width, OUTPUTS, net_hash))
        for name in ("w1", "b1", "w2", "b2"):
            fh.write(p[name].astype(p[name].dtype.newbyteorder("<")).tobytes())
    os.replace(tmp, path)


def integer_logits(q, p, boards, batch=1024):
    """Run the integer network and head exactly as the C engine will."""
    buckets = q["ft_w"].shape[0] // NUM_FEATURES
    ft = np.vstack([q["ft_w"], np.zeros((1, q["ft_w"].shape[1]), np.int16)]).astype(np.int32)
    w1, w2 = p["w1"].astype(np.int32), p["w2"].astype(np.int32)
    out = []
    for chunk in boards.split(batch):
        us, them = (ids.numpy() for ids in perspectives(chunk, buckets))
        a = np.hstack([np.clip(ft[ids].sum(1) + q["ft_b"], 0, Q_FT) for ids in (us, them)])
        h = np.clip((a @ w1.T + p["b1"]) >> SHIFT, 0, Q_FT)
        out.append(h @ w2.T + p["b2"])
    return torch.from_numpy(np.concatenate(out).astype(np.int64))


def export(head, net, q, net_hash, val_b, device, path):
    p = quantise_head(head)
    write_head(p, head.inputs, head.width, net_hash, path)
    sample = val_b[:5000]
    allowed = candidates(sample)
    with torch.no_grad():
        float_best = masked_logits(head, net, sample.to(device)).argmax(1).cpu()
    int_best = integer_logits(q, p, sample).masked_fill(~allowed, -2**62).argmax(1)
    agree = (float_best == int_best).float().mean().item()
    print(f"Exported {path} (network fingerprint {net_hash:016x})\n"
          f"Integer vs float check on {len(sample):,} positions: same top move {100 * agree:.1f}%", flush=True)
    # Start position, white to move: mover-relative index i is square i ^ 56.
    start = torch.tensor([[10, 8, 9, 11, 12, 9, 8, 10] + [7] * 8 + [0] * 32 + [1] * 8 + [4, 2, 3, 5, 6, 3, 2, 4]],
                         dtype=torch.uint8)
    logits = integer_logits(q, p, start).masked_fill(~candidates(start), -2**62)[0]
    best = logits.argsort(descending=True)[:6].tolist()
    names = [f"{PIECE_NAMES[o // 64]}{'abcdefgh'[(o % 64 ^ 56) & 7]}{((o % 64 ^ 56) >> 3) + 1}" for o in best]
    print("Start position, favourite destinations: " + " ".join(names), flush=True)


# ----------------------------------------------------------------------------- training
def train(a, device):
    net = load_net(a.net, device)
    net_hash, q = fingerprint(net, a.net_bin)
    inputs = 2 * net.hidden
    train_files, val_files = split_files(a.data, a.val_files)
    print("Counting training positions...", flush=True)
    sizes = [count_moves(f) for f in train_files]
    per_pass = min(a.pass_size or sum(sizes), sum(sizes))
    print(f"train: {sum(sizes):,} positions in {len(train_files)} shards", flush=True)
    stream = MoveStream(train_files, sizes, a.shuffle_positions, False)
    val_b, val_m = load_val(val_files, a.val_limit)

    os.makedirs(a.out, exist_ok=True)
    last_path, best_path = os.path.join(a.out, "last.pt"), os.path.join(a.out, "best.pt")
    head = PolicyHead(inputs, a.width).to(device)
    opt = torch.optim.Adam(head.parameters(), lr=a.lr)
    first_epoch, step, best = 0, 0, float("inf")
    if a.resume:
        if not os.path.exists(last_path):
            sys.exit(f"ERROR: nothing to resume in {a.out}.")
        ck = torch.load(last_path, map_location=device)
        if ck["net_hash"] != net_hash or ck["width"] != a.width:
            sys.exit("ERROR: last.pt was trained for another network or --width.")
        head.load_state_dict(ck["head"])
        opt.load_state_dict(ck["opt"])
        first_epoch, step, best = ck["epoch"] + 1, ck["step"], ck["best"]
        print(f"Resuming after pass {first_epoch}.")
    show("Untrained head (about uniform), validation", evaluate(head, net, val_b, val_m, device))

    steps_per_epoch = math.ceil(per_pass / a.batch_size)
    total_steps = steps_per_epoch * a.epochs
    log_path = os.path.join(a.out, "log.csv")
    if not os.path.exists(log_path):
        with open(log_path, "w", newline="") as fh:
            csv.writer(fh).writerow(["pass", "train_loss", "val_loss", "val_top1", "val_top3", "val_rank", "seconds"])
    print(f"Training on {device}: {a.epochs} passes of about {steps_per_epoch:,} steps, head {inputs} -> {a.width} -> "
          f"{OUTPUTS}", flush=True)
    try:
        for epoch in range(first_epoch, a.epochs):
            start, running, i, seen, dropped = time.time(), 0.0, 0, 0, 0
            for group in stream(seed=epoch + 1):
                boards_all, moves_all = (t.to(device) for t in group)
                del group
                for first in range(0, len(moves_all), a.batch_size):
                    if seen >= per_pass:
                        break
                    boards, moves = boards_all[first:first + a.batch_size], moves_all[first:first + a.batch_size]
                    target, ok = targets(boards, moves)
                    dropped += int((~ok).sum())
                    boards, target = boards[ok], target[ok]
                    for g in opt.param_groups:
                        g["lr"] = learning_rate(step, total_steps, a.lr)
                    loss = F.cross_entropy(masked_logits(head, net, boards), target)
                    if not torch.isfinite(loss):
                        sys.exit("ERROR: loss became NaN or infinite. Try a lower --lr, or use --resume.")
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                    head.limit_weights()
                    step += 1
                    i += 1
                    seen += len(moves)
                    running += loss.item()
                    if i % a.print_every == 0:
                        print(f"  pass {epoch + 1} step {i:,}/{steps_per_epoch:,} | loss {running / i:.4f} | "
                              f"{seen / (time.time() - start):,.0f} positions/s", flush=True)
                if seen >= per_pass:
                    break
            if dropped:
                print(f"  ({dropped:,} positions had a move that didn't fit the board and were skipped)")
            result = evaluate(head, net, val_b, val_m, device)
            seconds = time.time() - start
            show(f"Pass {epoch + 1}/{a.epochs} ({seconds:.0f} s), validation", result)
            improved = result["loss"] < best
            best = min(best, result["loss"])
            state = dict(head=head.state_dict(), opt=opt.state_dict(), epoch=epoch, step=step, best=best,
                         width=a.width, inputs=inputs, net_hash=net_hash)
            save_checkpoint(last_path, **state)
            if improved:
                save_checkpoint(best_path, **state)
            with open(log_path, "a", newline="") as fh:
                csv.writer(fh).writerow([epoch + 1, running / max(i, 1), result["loss"], result["top1"],
                                         result["top3"], result["rank"], round(seconds)])
    except KeyboardInterrupt:
        print("\nStopped. Finished passes are saved; use --resume to continue.")

    if os.path.exists(best_path):
        finish(a, device, net, q, net_hash, val_b)


def finish(a, device, net, q, net_hash, val_b):
    ck = torch.load(os.path.join(a.out, "best.pt"), map_location=device)
    if ck["net_hash"] != net_hash:
        sys.exit("ERROR: best.pt was trained for another network.")
    head = PolicyHead(ck["inputs"], ck["width"]).to(device)
    head.load_state_dict(ck["head"])
    head.eval()
    export(head, net, q, net_hash, val_b, device, os.path.join(a.out, a.export_name))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--net", required=True, help="the finished network's checkpoint (train.py's best.pt)")
    p.add_argument("--net-bin", default=None, help="its exported .bin, to check they match (recommended)")
    p.add_argument("--data", action="append", required=True, help="folder with shard_*.npz files that have moves")
    p.add_argument("--out", required=True, help="where checkpoints, the log and ruby_policy.bin go")
    p.add_argument("--width", type=int, default=32, choices=[16, 32, 48, 64], help="hidden layer size of the head")
    p.add_argument("--epochs", type=int, default=4, help="passes through the training data")
    p.add_argument("--batch-size", type=int, default=16384)
    p.add_argument("--lr", type=float, default=1e-3, help="peak learning rate")
    p.add_argument("--pass-size", type=int, default=None, help="positions per pass (default: all)")
    p.add_argument("--val-files", type=int, default=2, help="shards held out for validation (the last ones)")
    p.add_argument("--val-limit", type=int, default=200_000, help="validation positions")
    p.add_argument("--shuffle-positions", type=int, default=8_000_000,
                   help="positions read and shuffled together (about 70 bytes each, on the GPU too)")
    p.add_argument("--print-every", type=int, default=200, help="steps between progress lines")
    p.add_argument("--resume", action="store_true", help="continue from last.pt in --out")
    p.add_argument("--export-only", action="store_true", help="re-export best.pt without training")
    p.add_argument("--export-name", default="ruby_policy.bin")
    p.add_argument("--cpu", action="store_true", help="run without the GPU")
    a = p.parse_args()
    a.data = [os.path.abspath(os.path.expanduser(d)) for d in a.data]
    a.out = os.path.abspath(os.path.expanduser(a.out))
    a.net = os.path.abspath(os.path.expanduser(a.net))

    torch.manual_seed(1)
    device = "cpu" if a.cpu else "cuda"
    if device == "cuda" and not torch.cuda.is_available():
        sys.exit("ERROR: PyTorch can't see a GPU. Install a CUDA build of torch, or pass --cpu.")
    print("Device:", torch.cuda.get_device_name(0) if device == "cuda" else "CPU")

    if a.export_only:
        net = load_net(a.net, device)
        net_hash, q = fingerprint(net, a.net_bin)
        _, val_files = split_files(a.data, a.val_files)
        val_b, _ = load_val(val_files, a.val_limit)
        finish(a, device, net, q, net_hash, val_b)
    else:
        train(a, device)


if __name__ == "__main__":
    main()
