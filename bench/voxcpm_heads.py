"""Alignment heads of a VoxCPM2 checkpoint, from native en_dev clips recorded with bench.run_voxcpm --record.

Score: rank correlation between the read position (attention peak over the target text, 3-smoothed) and time. Keeps the
heads in the config if their average still follows the text (worst clip >= --keep); else takes the five heads with the
best worst clip, the rule the config's heads were chosen by. Prints the scores; --write saves the choice as JSON.

    python -m bench.voxcpm_heads --record out_dev/attn --write heads.json
"""
import argparse
import json
from pathlib import Path

from bench import superbench as sb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--record", type=Path, required=True)
    ap.add_argument("--keep", type=float, default=0.9)
    ap.add_argument("--write", type=Path)
    args = ap.parse_args()

    import numpy as np
    import torch
    import torch.nn.functional as F

    clips = [torch.load(f, weights_only=True)["rows"].float() for f in sorted(args.record.glob("*.pt"))]

    def rank(p):  # average ranks
        _, inv, n = np.unique(p, return_inverse=True, return_counts=True)
        return (np.cumsum(n) - (n - 1) / 2)[inv]

    def rho(m):  # m [steps, tokens]
        p = F.avg_pool1d(m[:, None], 3, 1, 1)[:, 0].argmax(-1).numpy()
        return float(np.corrcoef(rank(p), np.arange(len(p)))[0, 1]) if p.std() else 0.0

    _, L, H, _ = clips[0].shape
    R = np.array([[[rho(x[:, i, h]) for h in range(H)] for i in range(L)] for x in clips])
    order = [(int(k // H), int(k % H)) for k in np.argsort(-R.min(0).ravel())]
    print(f"{len(clips)} clips\n| head | mean | worst |\n|---|---|---|")
    for i, h in order[:12]:
        print(f"| {i}.{h} | {R[:, i, h].mean():.3f} | {R[:, i, h].min():.3f} |")

    def average(heads):
        r = [rho(torch.stack([x[:, i, h] for i, h in heads]).mean(0)) for x in clips]
        return round(sum(r) / len(r), 3), round(min(r), 3)

    current = [tuple(map(int, h.split("."))) for h in sb.CONFIG["voxcpm"]["heads"]]
    old, new = average(current), average(order[:5])
    kept = old[1] >= args.keep
    chosen = [f"{i}.{h}" for i, h in (current if kept else order[:5])]
    print(f"config heads averaged: mean {old[0]} worst {old[1]}; five best averaged: mean {new[0]} worst {new[1]}")
    print("kept the config's heads" if kept else "changed the heads", chosen)
    if args.write:
        args.write.write_text(json.dumps({"heads": chosen, "kept": kept, "config_heads": old, "five_best": new}) + "\n")


if __name__ == "__main__":
    main()
