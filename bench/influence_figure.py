"""Figure for the paper's Section 2.2: what a tag does to CosyVoice 2's next audio token, and why it matters.

fig_presence (one column).
(a) Laughter, cough and sigh clips: the probability that the next audio token is an NVV token (labels as in
bench/token_figures.py), by read position relative to the tag, on the untagged text, on the tagged text, and under presence
guidance (l1 = 2) where its window is active. Teacher-forced on the unguided speech, so every condition continues the same
speech. Mean over clips, 95% bootstrap bands.
(b) The same clips as generated, unguided: how often the verifier hears the NVV at its place, by the share of NVV tokens
among the audio tokens spoken while the read position is within 2 text tokens of the tag (under 5%, 5-10%, 10-20%, 20% and
over; each point at its clips' mean). 95% Wilson band. The other five tags are left out, as the NVV tokens are not defined
from their sounds.

    python -m bench.influence_figure --out out [--figs paper/figures]

Reads <out>/attn/cosyvoice_{influence,dist}.pt and
<out>/nvv_pred/qwen3.8-omni-flash/run1/cosyvoice_base.
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from bench.attention_figure import save
from bench.excite.attn_report import hits
from bench.token_figures import INK, LAUGH, labels, plt

SPAN = np.arange(-6, 7)
NONE, NATIVE, GUIDED = "#8492a3", "#6aa5ea", LAUGH  # no tag, native, with guidance


def nvv_probability(out):
    """[clips, no tag/native/guided, SPAN] probability (%) that the next token is an NVV token."""
    lab, res = torch.as_tensor(labels(out)) == 1, []
    for r in torch.load(out / "attn" / "cosyvoice_dist.pt", weights_only=False).values():
        c, n = r["c"].float().log_softmax(-1), r["n"].float().log_softmax(-1)
        guided = torch.where(r["win"][:, None], (c + 2 * (c - n)).softmax(-1), c.exp())
        p, x = [100 * q[:, lab].sum(1).numpy() for q in (n.exp(), c.exp(), guided)], r["x"].numpy()
        res.append([[q[x == k].mean() if (x == k).any() else np.nan for k in SPAN] for q in p])
    return np.array(res)


def outcomes(out):
    """[clips, 2]: share of NVV tokens (%) spoken around the tag, and whether the NVV was heard there; unguided."""
    lab = labels(out) == 1
    heard, res = hits(out / "nvv_pred" / "qwen3.8-omni-flash" / "run1", "cosyvoice_base"), []
    for i, r in torch.load(out / "attn" / "cosyvoice_influence.pt", weights_only=False).items():
        pos = np.r_[-1, r["pos"].numpy()][:len(r["tokens"])]
        near = np.abs(pos - r["tag"][0]) <= 2
        near[:2] = False  # the first two steps have no read position yet
        if r["type"] in ("laugh", "cough", "sigh") and i in heard and near.any():
            res.append((100 * lab[r["tokens"].numpy()[near]].mean(), heard[i]))
    return np.array(res, float)


def axes(fig, rect):
    """Plain axes at (left, bottom, width, height) in inches."""
    w, h = fig.get_size_inches()
    ax = fig.add_axes([rect[0] / w, rect[1] / h, rect[2] / w, rect[3] / h])
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set(color=INK, linewidth=0.6)
    ax.tick_params(width=0.6, length=2, pad=1.5, labelsize=6.5, colors=INK)
    return ax


def profile(ax, v):
    rng = np.random.default_rng(0)
    draws = rng.integers(0, len(v), (1000, len(v)))
    ax.axvspan(-0.5, 0.5, color="#e3edf9", lw=0, zorder=0)
    at = int(np.flatnonzero(SPAN == 0)[0])
    for k, (name, color) in enumerate((("No tag", NONE), ("Native", NATIVE), ("Guided", GUIDED))):
        mean = np.nanmean(v[:, k], 0)
        lo, hi = np.nanpercentile([np.nanmean(v[d, k], 0) for d in draws], (2.5, 97.5), axis=0)
        ax.fill_between(SPAN, lo, hi, color=color, alpha=0.2, lw=0)
        ax.plot(SPAN, mean, color=color, lw=1.2, ls=(0, (3, 1.5)) if k == 0 else "-")
        ax.text(*((1.8, 13), (1.8, 18.5), (0.75, 33))[k], f"{mean[at]:.0f}%", va="center", fontsize=6.5,
                fontweight="bold", color=color)
        ax.plot(0, mean[at], "o", ms=3, color=color, mec="white", mew=0.4, zorder=4)
        print("(a)", name, mean.round(0), f"at the tag {mean[at]:.1f} [{lo[at]:.1f}, {hi[at]:.1f}]")
    ax.set(xlim=(-6, 6), ylim=(0, 40), xticks=[-6, -3, 0, 3, 6], xticklabels=["−6", "−3", "tag", "+3", "+6"], yticks=[0, 20, 40])
    ax.set_xlabel("text position (tokens)", fontsize=7, labelpad=1.5, color=INK)
    ax.set_ylabel("predicted NVV tokens (%)", fontsize=7, labelpad=1, color=INK)


def wilson(k, n, z=1.96):
    mid, half = (k + z * z / 2) / (n + z * z), z * np.sqrt(k * (n - k) / n + z * z / 4) / (n + z * z)
    return 100 * (mid - half), 100 * (mid + half)


def logistic(x, y):
    X, b = np.c_[np.ones(len(x)), x], np.zeros(2)
    for _ in range(50):
        p = 1 / (1 + np.exp(-X @ b))
        cov = np.linalg.inv(X.T @ (X * (p * (1 - p))[:, None]))
        b = b + cov @ (X.T @ (y - p))
    return b, cov


def success(ax, v):
    parts = [v[(v[:, 0] >= a) & (v[:, 0] < b)] for a, b in ((0, 5), (5, 10), (10, 20), (20, 101))]
    x, y = [np.array([q[:, k].mean() for q in parts]) for k in (0, 1)]
    lo, hi = np.array([wilson(q[:, 1].sum(), len(q)) for q in parts]).T
    ax.fill_between(x, lo, hi, color=NATIVE, alpha=0.2, lw=0)
    ax.plot(x, 100 * y, "o-", color=NATIVE, lw=1.2, ms=3, mec="white", mew=0.4)
    for k, at, ha in ((0, (3, -8), "left"), (-1, (0, 5), "center")):
        ax.annotate(f"{100 * y[k]:.0f}%", (x[k], 100 * y[k]), at, textcoords="offset points", ha=ha, fontsize=6.5,
                    fontweight="bold", color=NATIVE)
    b, cov = logistic(v[:, 0] / 10, v[:, 1])
    print("(b)", [f"{a:.0f}%: {100 * c:.0f}% (n = {len(q)})" for a, c, q in zip(x, y, parts)],
          "logistic: odds x%.2f per 10 points, z = %.1f" % (np.exp(b[1]), b[1] / np.sqrt(cov[1, 1])))
    ax.set(xlim=(0, 30), ylim=(0, 100), xticks=[0, 10, 20, 30], yticks=[0, 50, 100])
    ax.set_xlabel("spoken NVV tokens (%)", fontsize=7, labelpad=1.5, color=INK)
    ax.set_ylabel("NVV heard (%)", fontsize=7, labelpad=1, color=INK)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--figs", type=Path, default=Path("paper/figures"))
    args = ap.parse_args()
    fig = plt.figure(figsize=(3.03, 1.58))
    profile(axes(fig, (0.3, 0.27, 1.16, 1.02)), nvv_probability(args.out))
    success(axes(fig, (1.87, 0.27, 1.1, 1.02)), outcomes(args.out))
    for x, name in ((0.01, "(a)"), (1.55, "(b)")):
        fig.text(x / 3.03, 1.33 / 1.58, name, fontsize=7.5, fontweight="bold", color=INK, va="baseline")
    keys = [Line2D([], [], color=NONE, lw=1.2, ls=(0, (3, 1.5))), Line2D([], [], color=NATIVE, lw=1.2),
            Line2D([], [], color=GUIDED, lw=1.2), Patch(color=NONE, alpha=0.3, lw=0)]
    fig.legend(keys, ["No tag", "Native", "With guidance", "95% interval"], loc="upper center", ncol=4, fontsize=6.5,
               frameon=False, borderaxespad=0.1, borderpad=0, handlelength=1.5, handletextpad=0.4, columnspacing=1.1,
               labelcolor=INK)
    save(fig, args.figs / "fig_presence")


if __name__ == "__main__":
    main()
