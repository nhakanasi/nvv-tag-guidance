"""Figure: what attention excitation (b = 2) does to CosyVoice 2's attention and to the time it reads near the tag.

fig_attention_layers (one column).
(a) One laughter clip in layers 2, 11 and 23 (from 0, of 24); layer 11 is one of the two layers, 11 and 16, that give the
    read position. Rows: words; columns: 0.24 s of speech each, from 1 s before the read position comes within one text token
    of the tag. Shade: the word's share of the layer's attention on the whole sentence, mean over heads. Three settings:
    native; excitation, the model's own attention (each layer's scores before its bias is added); excitation, attention as
    used (with the bias). The clip is the one typical() picks.
(b) Steps (25/s) the read position stays within one text token of the tag, native and with excitation: median over
    the 50 laughter clips and over all 400 clips (8 tags, laughter included).

    python -m bench.attention_figure [--figs paper/figures]

Reads results/attn/cosyvoice_attention_figure.pt, which holds only what the figure shows. To rebuild it from the full data:

    python -m bench.attention_figure --maps <out>/attn/cosyvoice_maps.pt --results <results folder>

--maps: attention of the 50 laughter clips (not in git, 116 MB); --results: the folder with attn/cosyvoice_{base,e2}.pt and
cosyvoice_tag_spans.json (on main).
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch, Rectangle

from bench.token_figures import BAND, INK, MUTED, plt

DATA = Path(__file__).resolve().parent.parent / "results" / "attn" / "cosyvoice_attention_figure.pt"
BLUES = LinearSegmentedColormap.from_list("blues", ["#eef4fb", "#b5d2f3", "#6aa5ea", "#2a66b8", "#0d366b"])
NATIVE, EXCITED = "#2a66b8", "#0d366b"
FRAME = "#eb6834"  # the tag's row, the one colour outside the blues
LAYERS, READ = (2, 11, 23), 11  # from 0; READ is one of the two read-position layers
CELL, COLS, TOP = 6, 15, 60  # speech tokens (25/s) per cell, cells, the scale's upper end in %
LEAD = 4  # cells shown before the read position comes within one text token of the tag
BEFORE, AFTER = 2, 3  # words shown around the tag
SETTINGS = (("Native", "base", 0),
            ("With excitation: the model's own attention (without the bias)", "e2", 0),
            ("With excitation: attention as used (with the bias)", "e2", 1))


def near_tag(results):
    """{clip: {type, base, e2}}: steps whose read position is within one text token of the tag."""
    spans = json.loads((results / "cosyvoice_tag_spans.json").read_text())
    runs = {n: torch.load(results / "attn" / f"cosyvoice_{n}.pt", weights_only=True) for n in ("base", "e2")}
    steps = {n: {i: int(((r["pos"] >= 0) & (abs(r["pos"] - spans[i][0]) <= 1)).sum()) for i, r in d.items()}
             for n, d in runs.items()}
    return {i: {"type": r["type"], "base": steps["base"][i], "e2": steps["e2"][i]} for i, r in runs["base"].items()}


def typical(near):
    """The laughter clip whose change in steps near the tag is closest to the median change; ties go to the clip whose
    native and excited steps are closest to their medians, then to the lower id."""
    clips = sorted(i for i, r in near.items() if r["type"] == "laugh")
    v = np.array([[near[i]["base"], near[i]["e2"]] for i in clips])
    change, mid = v[:, 1] - v[:, 0], np.median(v, 0)
    return clips[np.lexsort((abs(v - mid).sum(1), abs(change - np.median(change))))[0]]


def reduce(maps, results):
    near = near_tag(results)
    clip = typical(near)
    c = torch.load(maps, weights_only=False)[clip]
    runs = {n: {"maps": c[n]["maps"][:, list(LAYERS)].clone(), "pos": torch.tensor(c[n]["pos"])} for n in ("base", "e2")}
    torch.save({"near": near, "id": clip, "text": c["text"], "offsets": c["offsets"], "tag": c["tag"], "layers": LAYERS, **runs},
               DATA)


def words(clip):
    """[(word, its text-token indices)] around the tag, and the tag's row."""
    spans = [m.span() for m in re.finditer(r"\[\w+\]|[^\s\[]+", clip["text"])]
    k = next(i for i, (a, _) in enumerate(spans) if a == clip["offsets"][clip["tag"]][0])
    lo = max(k - BEFORE, 0)
    return [(clip["text"][a:b], [t for t, (x, y) in enumerate(clip["offsets"]) if y > x and x < b and y > a])
            for a, b in spans[lo:k + AFTER + 1]], k - lo


def grid(clip, name, channel, rows, k):
    """[rows, COLS] attention (%) of the k-th kept layer, from LEAD cells before the tag is reached."""
    maps = clip[name]["maps"][:, k, channel].float().numpy()
    maps = 100 * maps / maps.sum(1, keepdims=True)
    pos = clip[name]["pos"].numpy()[1:len(maps) + 1]
    start = np.flatnonzero(pos < clip["tag"] - 1)[-1] + 1 - LEAD * CELL  # the last approach: it can touch the tag earlier
    cells = [maps[start + c * CELL:start + (c + 1) * CELL] for c in range(COLS)]
    return np.array([[m[:, t].sum(1).mean() if len(m) else np.nan for m in cells] for _, t in rows])


def example(ax, clip, top, left, right):
    """Panel (a), from y = top downwards."""
    rows, tag = words(clip)
    n, h, gap, head = len(rows), 0.09, 0.07, 0.16
    side = (right - left - 2 * gap) / len(LAYERS)
    a = side / COLS

    def text(x, y, s, ha="center", size=6.5, color=INK):
        ax.text(x, y, s, ha=ha, va="baseline", fontsize=size, color=color)

    for k, layer in enumerate(LAYERS):
        text(left + k * (side + gap) + side / 2, top - 0.08, f"Layer {layer}" + (" (read position)" if layer == READ else ""))
    base = top - 0.08
    for name, key, channel in SETTINGS:
        base -= head + n * h
        text(left, base + n * h + 0.045, name, ha="left")
        for r, (word, _) in enumerate(rows):
            y = base + (n - 1 - r) * h
            if r == tag:
                ax.add_patch(FancyBboxPatch((left - 0.46, y + 0.001), 0.42, h - 0.002, fc=BAND, ec="none",
                                            boxstyle="round,pad=0,rounding_size=0.02"))
            text(left - 0.06, y + 0.024, word, ha="right", color=INK if r == tag else MUTED)
        for k, layer in enumerate(LAYERS):
            x, g = left + k * (side + gap), grid(clip, key, channel, rows, k)
            for r in range(n):
                for c in range(COLS):
                    ax.add_patch(Rectangle((x + c * a, base + (n - 1 - r) * h), a, h, fc=BLUES(float(g[r, c] / TOP)),
                                           ec="white", lw=0.6))
            read = layer == READ
            ax.add_patch(FancyBboxPatch((x, base), side, n * h, boxstyle="round,pad=0.012,rounding_size=0.03", fc="none",
                                        ec=NATIVE if read else "#b4c3d6", lw=1.1 if read else 0.7, zorder=2))
            ax.add_patch(Rectangle((x, base + (n - 1 - tag) * h), side, h, fc="none", ec=FRAME, lw=0.9, zorder=3))
    for k in range(len(LAYERS)):
        x = left + k * (side + gap)
        for sec in range(int(CELL * COLS / 25) + 1):
            text(x + sec * 25 / CELL * a, base - 0.1, str(sec))
        text(x + side / 2, base - 0.195, "speech time (s)")
    y, x, end = base - 0.33, left + 0.17, right - 0.26  # the scale, as wide as the grids
    text(left - 0.06, y - 0.02, "attention", ha="right")
    text(left, y - 0.02, "0%", ha="left")
    text(right, y - 0.02, f"≥{TOP}%", ha="right")
    for k in range(80):
        ax.add_patch(Rectangle((x + k * (end - x) / 80, y - 0.028), (end - x) / 80 * 1.1, 0.056, fc=BLUES(k / 79), ec="none"))


def aggregate(ax, near):
    """Panel (b): median steps near the tag, one line per group from native to excitation."""
    for g, (name, keep) in enumerate((("Laughter", lambda r: r["type"] == "laugh"), ("All 8 tags", lambda r: True))):
        v = np.array([[r["base"], r["e2"]] for r in near.values() if keep(r)])
        native, excited = np.median(v, 0)
        ax.plot([native, excited], [-g, -g], color="#b5d2f3", lw=2, zorder=1)
        ax.plot(native, -g, "o", ms=4, mfc="white", mec=NATIVE, mew=1)
        ax.plot(excited, -g, "o", ms=4, mfc=EXCITED, mec=EXCITED, mew=1)
        ax.text(native - 1, -g - 0.03, f"{native:g}", ha="right", va="center", fontsize=6.5, color=INK)
        ax.text(excited + 1, -g - 0.03, f"{excited:g}", ha="left", va="center", fontsize=6.5, color=INK)
        ax.text(11.6, -g - 0.03, name, ha="right", va="center", fontsize=6.5, color=INK)
        print(f"(b) {name}, {len(v)} clips: median {native:g} to {excited:g}, longer in {int((v[:, 1] > v[:, 0]).sum())}")
    ax.set(xlim=(15, 48), ylim=(-1.5, 0.5))
    ax.axis("off")


def draw(data, path):
    width, height, left = 3.03, 3.2, 0.52
    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, width), ylim=(0, height))
    ax.axis("off")
    example(ax, data, height - 0.03, left, width - 0.03)
    aggregate(fig.add_axes([0.7 / width, 0, (width - 0.73) / width, 0.34 / height]), data["near"])
    for y, name in ((height - 0.11, "(a)"), (0.41, "(b)")):
        ax.text(0.01, y, name, fontsize=7.5, fontweight="bold", color=INK, va="baseline")
    ax.text(left, 0.41, "Steps near the tag (median)", fontsize=6.5, color=INK, va="baseline")
    for x, name, face, edge in ((1.84, "native", "white", NATIVE), (2.32, "with excitation", EXCITED, EXCITED)):
        ax.plot(x, 0.435, "o", ms=4, mfc=face, mec=edge, mew=1)
        ax.text(x + 0.06, 0.41, name, fontsize=6.5, color=INK, va="baseline")
    save(fig, path)


def save(fig, path):
    for ext, date in (("svg", "Date"), ("pdf", "CreationDate")):
        fig.savefig(path.with_suffix(f".{ext}"), metadata={date: None})
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--maps", type=Path, help="rebuild the reduced data from this file first")
    ap.add_argument("--results", type=Path, default=DATA.parent.parent)
    ap.add_argument("--figs", type=Path, default=Path("paper/figures"))
    args = ap.parse_args()
    if args.maps:
        DATA.parent.mkdir(parents=True, exist_ok=True)
        reduce(args.maps, args.results)
    data = torch.load(DATA, weights_only=True)
    print("(a)", data["id"], data["near"][data["id"]], data["text"])
    draw(data, args.figs / "fig_attention_layers")


if __name__ == "__main__":
    main()
