"""Edit locality: how much of each clip a method changes, inside and outside its window, against the unguided clip.

The distance is the per-frame mean absolute difference of log-mel spectrograms (80 bins, 25 frames/s, the token
rate of both models) between a system's clip and the base clip of the same item, seed and voice. Its scale is set by
base_s1, the base clip with another seed: a change that is local stays well below base_s1 outside the window.

OmniVoice (fixed length; clips decoded from the saved tokens without post-processing, so the frames align): the distance in the main window (0.3 s margin), outside it, and more
than FAR frames (1 s) away from it. Audio tokens are not compared: OmniVoice commits tokens in order of confidence
over the whole clip, so any change reorders the commits everywhere and the tokens outside the window differ about
as often as with a new seed, while the audio stays close.

CosyVoice 2 (open length; every token before the window is unchanged by construction): the share of speech tokens
before the first changed one, the distance before the window (frames align) and, after a DTW alignment to the base
clip, inside and after it. base_s1 has no window: its distance is over the whole clip.

    python -m bench.window.locality --out out --model omnivoice --systems p2 e2 e2_d0 ...

Needs the clips and the token files of bench.window.sweep_<model> (including base and base_s1).
"""
import argparse
import statistics
from pathlib import Path

from bench import superbench as sb

FAR = 25  # frames (1 s at 25 frames/s)


class LogMel:
    def __init__(self):
        import torchaudio

        self.sr = 24000
        self.mel = torchaudio.transforms.MelSpectrogram(self.sr, n_fft=1024, hop_length=self.sr // 25, n_mels=80)

    def __call__(self, audio):
        """Log-mel [frames, 80] of a 24 kHz clip (a path or a 1-D float array)."""
        import soundfile as sf
        import torch

        if isinstance(audio, Path):
            audio, sr = sf.read(audio, dtype="float32")
            assert sr == self.sr, sr
        return torch.log(self.mel(torch.as_tensor(audio, dtype=torch.float32)) + 1e-5).T.numpy()


class OmniDecoder:
    """OmniVoice's audio tokens to audio, without its post-processing (silence removal, fades, padding), which changes
    each clip's length differently: decoded, frame t of every system is token t."""

    def __init__(self):
        import os

        import torch
        from omnivoice.models.omnivoice import OmniVoice

        self.torch = torch
        ckpt = os.environ.get("OMNIVOICE_CKPT", "k2-fsa/OmniVoice")
        self.tokenizer = OmniVoice.from_pretrained(ckpt, device_map="cuda", dtype=torch.float16).audio_tokenizer

    def __call__(self, tokens):
        with self.torch.inference_mode():
            t = self.torch.from_numpy(tokens).long().to(self.tokenizer.device).unsqueeze(0)
            return self.tokenizer.decode(t).audio_values[0].float().cpu().numpy().reshape(-1)


def dtw_path(cost):
    """Monotone alignment of the rows of `cost` [n, m] to its columns: for each row, its matched column."""
    import numpy as np

    n, m = cost.shape
    acc = np.full((n + 1, m + 1), np.inf)
    acc[0, 0] = 0.0
    for i in range(1, n + 1):
        c, prev = cost[i - 1], acc[i - 1]
        enter = np.minimum(prev[:-1], prev[1:]) + c  # into (i, j) from (i-1, j-1) or (i-1, j)
        # then rightwards within the row: acc[i, j] = min over k <= j of enter[k] + c[k+1..j], a running minimum
        run = np.concatenate([[0.0], np.cumsum(c)])
        acc[i, 1:] = run[1:] + np.minimum.accumulate(enter - run[1:])
    match, i, j = [0] * n, n, m
    while i > 0 and j > 0:
        match[i - 1] = j - 1
        k = int(np.argmin([acc[i - 1, j - 1], acc[i - 1, j], acc[i, j - 1]]))
        i, j = (i - 1, j - 1) if k == 0 else (i - 1, j) if k == 1 else (i, j - 1)
    return match


def frame_dist(a, b):
    import numpy as np

    n = min(len(a), len(b))
    return np.abs(a[:n] - b[:n]).mean(1)


def aligned_dist(a, b):
    """Per frame of `a`, the distance to the frame of `b` DTW aligns it to."""
    import numpy as np

    cost = np.abs(a[:, None, :] - b[None, :, :]).mean(-1)
    match = dtw_path(cost)
    return cost[np.arange(len(a)), match]


def omnivoice(args, mel):
    import numpy as np

    tok = {s: np.load(args.out / "tokens" / f"omnivoice_{s}.npz") for s in ["base", "base_s1"] + args.systems}
    ids = sb.reported("omnivoice", sorted({k.split("/")[0] for k in tok["base"].files}))
    rows = ["| system | in window | outside | > 1 s away | outside / new seed |", "|---|---|---|---|---|"]
    decode = OmniDecoder()

    def frames(s, i):
        return mel(decode(tok[s][f"{i}/tokens"]))

    base = {i: frames("base", i) for i in ids}
    stats = {}
    for s in ["base_s1"] + args.systems:
        r = {"in": [], "out": [], "far": []}
        for i in ids:
            win = tok["base"][f"{i}/main"]
            d = frame_dist(frames(s, i), base[i])[:len(win)]
            win = win[:len(d)]
            idx = np.nonzero(win)[0]
            gap = np.minimum(np.abs(np.arange(len(d)) - idx.min()), np.abs(np.arange(len(d)) - idx.max()))
            r["in"].append(d[win].mean())
            r["out"].append(d[~win].mean())
            if (gap > FAR).any():
                r["far"].append(d[(gap > FAR) & ~win].mean())
        stats[s] = {k: statistics.fmean(v) for k, v in r.items()}
    for s, v in stats.items():
        rows.append(f"| {s} | {v['in']:.2f} | {v['out']:.2f} | {v['far']:.2f} | "
                    f"{v['out'] / stats['base_s1']['out']:.2f} |")
    return rows


def cosyvoice(args, mel):
    import numpy as np

    tok = {s: np.load(args.out / "tokens" / f"cosyvoice_{s}.npz") for s in ["base", "base_s1"] + args.systems}
    ids = sorted({k.split("/")[0] for k in tok["base"].files} & {k.split("/")[0] for s in args.systems
                                                                  for k in tok[s].files})
    rows = ["| system | tokens unchanged | before window | in window | after window | after / new seed |",
            "|---|---|---|---|---|---|"]
    base = {i: mel(args.out / "cosyvoice_base" / f"{i}.wav") for i in ids}
    seed = statistics.fmean(aligned_dist(mel(args.out / "cosyvoice_base_s1" / f"{i}.wav"), base[i]).mean()
                            for i in ids)
    rows.append(f"| base_s1 | {statistics.fmean(first_change(tok['base_s1'], tok['base'], i) for i in ids):.2f} | "
                f"- | - | {seed:.2f} | 1.00 |")
    for s in args.systems:
        r = {"kept": [], "pre": [], "in": [], "post": []}
        for i in ids:
            guided = np.nonzero(tok[s][f"{i}/guided"])[0]
            if not len(guided):
                continue
            a = mel(args.out / f"cosyvoice_{s}" / f"{i}.wav")
            lo, hi = guided[0], guided[-1] + 1
            r["kept"].append(first_change(tok[s], tok["base"], i))
            if lo > 0:
                r["pre"].append(frame_dist(a[:lo], base[i][:lo]).mean())
            d = aligned_dist(a, base[i])
            r["in"].append(d[lo:hi].mean())
            if hi < len(d):
                r["post"].append(d[hi:].mean())
        v = {k: statistics.fmean(x) if x else float("nan") for k, x in r.items()}
        rows.append(f"| {s} | {v['kept']:.2f} | {v['pre']:.2f} | {v['in']:.2f} | {v['post']:.2f} | "
                    f"{v['post'] / seed:.2f} |")
    return rows


def first_change(a, b, i):
    """Share of b's tokens before the first that a changes."""
    import numpy as np

    x, y = a[f"{i}/tokens"], b[f"{i}/tokens"]
    n = min(len(x), len(y))
    diff = np.nonzero(x[:n] != y[:n])[0]
    return (diff[0] if len(diff) else n) / len(y)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", required=True, choices=["omnivoice", "cosyvoice"])
    ap.add_argument("--systems", nargs="+", required=True)
    args = ap.parse_args()
    mel = LogMel()
    print("\n".join((omnivoice if args.model == "omnivoice" else cosyvoice)(args, mel)))


if __name__ == "__main__":
    main()
