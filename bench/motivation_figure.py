"""Figure for Sections 2.2 and 2.3: what a tag does to CosyVoice 2's predictions, and how long the model reads near it.

fig_motivation (one column), native decoding on NVV-SuperBench.
(a) Laughter, cough and sigh clips (150): probability that the next speech token is NVV-associated, by read position
    relative to the tag, under the untagged and the tagged text, for the same native speech. Curves from
    results/fig_motivation_curves.json (see its note).
(b) All 400 clips: share whose NVV the verifier finds at its place, by the time the read position stays within two
    text tokens of the tag (quartiles, each point at its clips' mean; 95% Wilson band).

    python -m bench.motivation_figure [--figs paper/figures]

Reads results/attn/cosyvoice_base.pt, results/cosyvoice_tag_spans.json and the run-1 labels of Qwen3.8-Omni-Flash.
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent / "results"
INK, GRAY, BLUE, BAND = "#0f1c2e", "#8492a3", "#2a66b8", "#e3edf9"
NEAR, RATE = 2, 25  # text tokens around the tag; speech tokens per second
plt.rcParams.update({"font.family": "Times New Roman", "pdf.fonttype": 42})


def wilson(k, n, z=1.96):
    mid, half = (k + z * z / 2) / (n + z * z), z * np.sqrt(k * (n - k) / n + z * z / 4) / (n + z * z)
    return 100 * (mid - half), 100 * (mid + half)


def axes(fig, rect):
    w, h = fig.get_size_inches()
    ax = fig.add_axes([rect[0] / w, rect[1] / h, rect[2] / w, rect[3] / h])
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set(color=INK, linewidth=0.6)
    ax.tick_params(width=0.6, length=2, pad=1.5, labelsize=6.5, colors=INK)
    return ax


def profile(ax):
    c, x = json.loads((ROOT / "fig_motivation_curves.json").read_text()), np.arange(-6, 7)
    ax.axvspan(-0.5, 0.5, color=BAND, lw=0, zorder=0)
    for key, color, ls, at in (("no_tag", GRAY, (0, (3, 1.5)), (1.9, 11.5)), ("native", BLUE, "-", (1.9, 18.5))):
        ax.fill_between(x, c[key]["lo"], c[key]["hi"], color=color, alpha=0.2, lw=0)
        ax.plot(x, c[key]["mean"], color=color, lw=1.2, ls=ls)
        ax.plot(0, c[key]["mean"][6], "o", ms=3, color=color, mec="white", mew=0.4, zorder=4)
        ax.text(*at, f"{c[key]['mean'][6]:.0f}%", va="center", fontsize=6.5, fontweight="bold", color=INK)
    ax.set(xlim=(-6, 6), ylim=(0, 40), xticks=[-6, -3, 0, 3, 6], xticklabels=["−6", "−3", "tag", "+3", "+6"], yticks=[0, 20, 40])
    ax.set_xlabel("read position (text tokens)", fontsize=7, labelpad=1.5, color=INK)
    ax.set_ylabel("NVV-associated tokens (%)", fontsize=6.4, labelpad=1, color=INK)


def durations():
    """[clips, 2]: seconds the read position stays within NEAR text tokens of the tag; whether the NVV is verified."""
    import torch
    traces = torch.load(ROOT / "attn" / "cosyvoice_base.pt", weights_only=True)
    spans = json.loads((ROOT / "cosyvoice_tag_spans.json").read_text())
    pred = json.loads((ROOT / "nvv_pred/qwen3.8-omni-flash/run1/cosyvoice_base/cosyvoice_base.json").read_text(encoding="utf-8"))
    rows = []
    for q in pred.values():
        a, g, pos = q.get("pred_pos"), q.get("gt_pos"), traces[q["id"]]["pos"].numpy()
        hit = bool(q.get("present") and a and g and abs(a["index"] - g["index"]) <= 2)
        rows.append((int((np.abs(pos - spans[q["id"]][0]) <= NEAR)[pos >= 0].sum()) / RATE, hit))
    return np.array(rows, float)


def success(ax):
    v = durations()
    edges = np.quantile(v[:, 0], [0, .25, .5, .75, 1])
    edges[-1] += 1e-9
    parts = [v[(v[:, 0] >= a) & (v[:, 0] < b)] for a, b in zip(edges[:-1], edges[1:])]
    x, k, n = [q[:, 0].mean() for q in parts], [int(q[:, 1].sum()) for q in parts], [len(q) for q in parts]
    y = 100 * np.array(k) / np.array(n)
    lo, hi = np.array([wilson(a, b) for a, b in zip(k, n)]).T
    ax.fill_between(x, lo, hi, color=BLUE, alpha=0.2, lw=0)
    ax.plot(x, y, "o-", color=BLUE, lw=1.2, ms=3, mec="white", mew=0.4)
    ax.annotate(f"{y[0]:.0f}%", (x[0], y[0]), (3, -8), textcoords="offset points", fontsize=6.5, fontweight="bold", color=INK)
    ax.annotate(f"{y[-1]:.0f}%", (x[-1], y[-1]), (0, 5), textcoords="offset points", ha="center", fontsize=6.5, fontweight="bold", color=INK)
    print("(b)", [f"{a:.2f} s: {c}/{d}" for a, c, d in zip(x, k, n)])
    ax.set(xlim=(0, 3), ylim=(0, 100), xticks=[0, 1, 2, 3], yticks=[0, 50, 100])
    ax.set_xlabel("time near the tag (s)", fontsize=7, labelpad=1.5, color=INK)
    ax.set_ylabel("NVV verified (%)", fontsize=7, labelpad=1, color=INK)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--figs", type=Path, default=Path("paper/figures"))
    args = ap.parse_args()
    fig = plt.figure(figsize=(3.03, 1.58))
    profile(axes(fig, (0.3, 0.27, 1.16, 1.02)))
    success(axes(fig, (1.87, 0.27, 1.1, 1.02)))
    for x, name in ((0.01, "(a)"), (1.55, "(b)")):
        fig.text(x / 3.03, 1.33 / 1.58, name, fontsize=7.5, fontweight="bold", color=INK)
    keys = [Line2D([], [], color=GRAY, lw=1.2, ls=(0, (3, 1.5))), Line2D([], [], color=BLUE, lw=1.2), Patch(color=GRAY, alpha=0.3, lw=0)]
    fig.legend(keys, ["Tag removed", "Tag present", "95% interval"], loc="upper center", ncol=3, fontsize=6.5, frameon=False,
               borderaxespad=0.1, borderpad=0, handlelength=1.5, handletextpad=0.4, columnspacing=1.1, labelcolor=INK)
    fig.savefig(args.figs / "fig_motivation.pdf")
    fig.savefig(args.figs / "fig_motivation.png", dpi=400)


if __name__ == "__main__":
    main()
