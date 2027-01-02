"""What the paper's diagnostic figures share (bench/influence_figure.py, bench/attention_figure.py): fonts, colours, the tag
drawn in the paper's typewriter font, and the NVV labels of CosyVoice 2's audio tokens.

labels() reads <out>/attn/cosyvoice_influence.pt and <out>/vocalsound_tokens/voc_{laughter,cough,sigh}.json.
"""
import json
import subprocess

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.font_manager import FontProperties  # noqa: E402
from matplotlib.patches import PathPatch  # noqa: E402
from matplotlib.textpath import TextPath  # noqa: E402
from matplotlib.transforms import Affine2D  # noqa: E402

LAUGH = "#0d366b"
INK, MUTED, BAND = "#0f1c2e", "#8492a3", "#c9dff8"
VOCAB = 6564

# The paper's fonts: Times for text, Inconsolata (from the TeX installation) for tags, as \\texttt sets them.
plt.rcParams.update({"font.family": "Times New Roman",
                     "svg.fonttype": "path", "pdf.fonttype": 42})
TAG_FONT = subprocess.run(["kpsewhich", "Inconsolatazi4-Regular.otf"], capture_output=True, text=True).stdout.strip()
TAG_FONT = FontProperties(fname=TAG_FONT) if TAG_FONT else FontProperties(family="monospace")


def labels(out):
    """[VOCAB] 1: NVV token, -1: speech token, 0: neither.

    An NVV token is over 3 times as frequent in recorded laughs, coughs and sighs (VocalSound) as in CosyVoice 2's own
    speech away from any tag; a speech token, under a third. It marks a vocal sound against speech, not which sound:
    laughs, coughs and sighs share most of these tokens (out/scripts/token_label_check.py)."""
    def counts(clips):
        return np.bincount(np.concatenate([np.asarray(c, int) for c in clips]), minlength=VOCAB).astype(float)

    speech = []
    for r in torch.load(out / "attn" / "cosyvoice_influence.pt", weights_only=False).values():
        pos = np.r_[-1, r["pos"].numpy()][:len(r["tokens"])]
        far = np.abs(pos - r["tag"][0]) > 6
        far[:2] = False  # the first two steps have no read position yet
        speech.append(r["tokens"].numpy()[far])
    a = counts(c for kind in ("laughter", "cough", "sigh")
               for c in json.loads((out / "vocalsound_tokens" / f"voc_{kind}.json").read_text()).values())
    b = counts(speech)
    ratio = ((a + .5) / (a.sum() + .5 * VOCAB)) / ((b + .5) / (b.sum() + .5 * VOCAB))
    return np.where(a + b < 2, 0, np.where(ratio > 3, 1, np.where(ratio < 1 / 3, -1, 0)))


def tag_text(ax, x, y, text="[laughter]", size=6.3, right=False):
    """`text` centred at (x, y), in inches, or ending at x, as outlines, so that the PDF embeds no OpenType font."""
    tag = TextPath((0, 0), text, size=size, prop=TAG_FONT)
    e = tag.get_extents()
    ax.add_patch(PathPatch(tag, fc=INK, ec="none", transform=Affine2D().translate(
        -e.x1 if right else -(e.x0 + e.x1) / 2, -(e.y0 + e.y1) / 2).scale(1 / 72).translate(x, y) + ax.transData))
