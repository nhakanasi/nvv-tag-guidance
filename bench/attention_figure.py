"""Figure for the paper's Section 2.3: attention around a [laughter] tag in CosyVoice 2, native and with excitation (b = 2).

fig_attention_layers: one real clip over time in an early, a middle and a late layer. Rows: words; columns: speech time,
0.24 s each. The middle layer is one of the two that give the read position. Shade: the word's share of the layer's
attention on the whole sentence, mean over heads, attention as the model uses it, so with the bias under excitation.

    python -m bench.attention_figure --out out [--clip en_1412] [--figs paper/figures]

Reads <out>/attn/cosyvoice_maps.pt (out/scripts/attn_maps.py).
"""
import argparse
import re
from pathlib import Path

import numpy as np
import torch
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch, Rectangle

from bench.token_figures import BAND, INK, MUTED, plt, tag_text

BLUES = LinearSegmentedColormap.from_list("blues", ["#eef4fb", "#b5d2f3", "#6aa5ea", "#2a66b8", "#0d366b"])
FRAME = "#eb6834"  # the tag's row, the one colour outside the blues
CELL, COLS = 6, 15  # speech tokens (25/s) per cell, cells
BEFORE, AFTER = 2, 3  # words shown around the tag
SETTINGS = (("Native", "base", 0), ("With excitation", "e2", 1))


def words(clip):
    """[(word, its text-token indices)] around the tag, and the tag's row."""
    spans = [m.span() for m in re.finditer(r"\[\w+\]|[^\s\[]+", clip["text"])]
    k = next(i for i, (a, _) in enumerate(spans) if a == clip["offsets"][clip["tag"]][0])
    lo = max(k - BEFORE, 0)
    return [(clip["text"][a:b], [t for t, (x, y) in enumerate(clip["offsets"]) if y > x and x < b and y > a])
            for a, b in spans[lo:k + AFTER + 1]], k - lo


def grid(clip, name, channel, rows, layer):
    """[rows, COLS] attention (%) of one layer (from 0), from where the first shown word is read on."""
    maps = clip[name]["maps"][:, layer, channel].float().numpy()
    maps = 100 * maps / maps.sum(1, keepdims=True)
    pos = np.array(clip[name]["pos"])[1:len(maps) + 1]
    first, step = rows[0][1][0], np.arange(len(pos))  # the first two steps have no read position yet
    arrive = np.flatnonzero((abs(pos - clip["tag"]) <= 1) & (step > 1))[0]
    start = np.flatnonzero((pos < first) & (step < arrive))[-1] + 1
    cells = [maps[start + c * CELL:start + (c + 1) * CELL] for c in range(COLS)]
    return np.array([[m[:, t].sum(1).mean() if len(m) else np.nan for m in cells] for _, t in rows])


def draw(clip, path, layers=(3, 12, 24), top=60):
    rows, tag = words(clip)
    a, h, gap, left, width = 0.0458, 0.09, 0.085, 0.78, 3.03
    n, side = len(rows), COLS * a
    block = n * h + 0.1
    height = 2 * block + 0.5
    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, width), ylim=(0, height))
    ax.axis("off")
    right = left + 3 * side + 2 * gap
    for s, (name, key, channel) in enumerate(SETTINGS):
        base = height - 0.16 - s * block - n * h
        ax.text(0.12, base + n * h / 2, name.replace(" ", "\n"), ha="center", va="center", rotation=90, fontsize=6.5,
                fontweight="bold", family="DejaVu Sans", color=INK, linespacing=0.95)
        for r, (word, _) in enumerate(rows):
            y = base + (n - 1 - r) * h
            if r == tag:
                ax.add_patch(FancyBboxPatch((left - 0.51, y + 0.001), 0.46, h - 0.002, fc=BAND, ec="none",
                                            boxstyle="round,pad=0,rounding_size=0.02"))
                tag_text(ax, left - 0.28, y + h / 2, size=5.7)
            else:
                ax.text(left - 0.06, y + h / 2 - 0.02, word, ha="right", va="baseline", fontsize=6, color=MUTED)
        for k, layer in enumerate(layers):
            x = left + k * (side + gap)
            g = grid(clip, key, channel, rows, layer - 1)
            for r in range(n):
                for c in range(COLS):
                    ax.add_patch(Rectangle((x + c * a, base + (n - 1 - r) * h), a, h, fc=BLUES(float(g[r, c] / top)),
                                           ec="white", lw=0.6))
            ax.add_patch(FancyBboxPatch((x, base), side, n * h, boxstyle="round,pad=0.012,rounding_size=0.03", fc="none",
                                        ec="#b4c3d6", lw=0.7, zorder=2))
            ax.add_patch(Rectangle((x, base + (n - 1 - tag) * h), side, h, fc="none", ec=FRAME, lw=0.9, zorder=3))
            if s == 0:
                ax.text(x + side / 2, height - 0.105, f"Layer {layer}", ha="center", va="baseline", fontsize=5.5,
                        fontweight="bold", family="DejaVu Sans", color=INK)
            else:
                for sec in range(int(CELL * COLS / 25) + 1):
                    t = x + sec * 25 / CELL * a
                    ax.text(t, base - 0.1, str(sec), ha="center", va="baseline", fontsize=6, color=INK)
                ax.text(x + side / 2, base - 0.195, "speech time (s)", ha="center", va="baseline", fontsize=6, color=INK)
    ax.text(left - 0.06, height - 0.105, "text", ha="right", va="baseline", fontsize=6, color=INK)
    y, x, end = 0.075, left + 0.17, right - 0.26  # the scale, as wide as the grids
    ax.text(left - 0.06, y - 0.02, "attention", ha="right", va="baseline", fontsize=6, color=INK)
    ax.text(left, y - 0.02, "0%", ha="left", va="baseline", fontsize=6, color=INK)
    ax.text(right, y - 0.02, f"≥{top}%", ha="right", va="baseline", fontsize=6, color=INK)
    for k in range(80):
        ax.add_patch(Rectangle((x + k * (end - x) / 80, y - 0.028), (end - x) / 80 * 1.1, 0.056, fc=BLUES(k / 79), ec="none"))
    save(fig, path)


def save(fig, path):
    for ext, date in (("svg", "Date"), ("pdf", "CreationDate")):
        fig.savefig(path.with_suffix(f".{ext}"), metadata={date: None})
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--clip", default="en_1412")
    ap.add_argument("--figs", type=Path, default=Path("paper/figures"))
    args = ap.parse_args()
    clips = torch.load(args.out / "attn" / "cosyvoice_maps.pt", weights_only=False)
    draw(clips[args.clip], args.figs / "fig_attention_layers")


if __name__ == "__main__":
    main()
