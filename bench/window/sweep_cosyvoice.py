"""Where the methods act, CosyVoice 2: the window's margin, a global window, and the window's source.

Same code path, seed and voice as run_cosyvoice.py; each system changes only the steps presence guidance (p2, l1 = 2)
or excitation (e2, b = 2) act at:

  <m>_d0, <m>_d2   the attention window with a margin of 0 and 2 text tokens (main runs: 1; a token is about 0.3 s)
  <m>_global       every step
  <m>_dur          a duration window in place of the attention one: the steps from the start of the word before the
                   tag to the end of the word after it, placed at the voice prompt's speaking rate (speech tokens per
                   character of its transcript) with a margin of 0.3 s, as OmniVoice's window

for m in p2 and e2, plus base, p2 and e2 as in the main runs and base_s1 (seed 1, how much a new seed changes).
Every system saves its speech tokens and, per token, whether it was sampled in the window to
<out>/tokens/cosyvoice_<system>.npz, for bench.window.locality. A system whose clips are already in <out> (base, p2,
e2, p2_global) is re-synthesized for its tokens only, and each clip is checked to be the one on disk. Resumes a
stopped run.

    python -m bench.window.sweep_cosyvoice --out out [--systems e2_d0 e2_global ...]
"""
import argparse
import re
import time
from pathlib import Path

from bench import run_cosyvoice
from bench import superbench as sb
from bench.excite.attn_omnivoice import same_audio

RATE = 25  # CosyVoice 2 speech tokens per second
MARGIN_S = sb.CONFIG["omnivoice"]["dilate_s"]
MAIN = sb.CONFIG["cosyvoice"]["dilate"]
# name -> (setting, window: a margin in text tokens, "global" or "dur", seed)
SYSTEMS = {"base": ("base", MAIN, 0), "base_s1": ("base", MAIN, 1), "p2": ("p2", MAIN, 0), "e2": ("e2", MAIN, 0)}
for _m in ("p2", "e2"):
    SYSTEMS.update({f"{_m}_d0": (_m, 0, 0), f"{_m}_d2": (_m, 2, 0), f"{_m}_global": (_m, "global", 0),
                    f"{_m}_dur": (_m, "dur", 0)})


def chars(text):
    return len(re.sub(r"\s", "", text))


def duration_gate(it, sf):
    """Gate on the step count: token n is in the window if its time n / RATE lies within the estimated span."""
    from tagguide.tags import word_span

    ref_wav, ref_text = sb.ref_for(it["id"])
    per_char = RATE * sf.info(str(ref_wav)).duration / chars(ref_text)
    text, tag = it["text"], it["tag"]
    s = text.find(tag)
    a, b = word_span(text, s, s + len(tag))
    lo = max(0, int(chars(text[:a]) * per_char - MARGIN_S * RATE))
    hi = int((chars(text[:b]) - chars(tag)) * per_char + MARGIN_S * RATE) + 1
    step = {"n": 0}

    def gate(pos):  # called after sampling token n - 1: whether token n is sampled in the window
        step["n"] += 1
        return lo <= step["n"] < hi
    return gate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--systems", nargs="+", default=list(SYSTEMS), choices=list(SYSTEMS))
    ap.add_argument("--per_type", type=int, default=0, help="first N items of each type (0: all)")
    run_cosyvoice.add_args(ap)
    args = ap.parse_args()

    import numpy as np
    import soundfile as sf
    import torch

    items = sb.items("cosyvoice", per_type=args.per_type)
    done = sb.done_rows(args.out)
    tok_dir = args.out / "tokens"
    tok_dir.mkdir(parents=True, exist_ok=True)
    saved = {}
    for name in args.systems:
        path = tok_dir / f"cosyvoice_{name}.npz"
        saved[name] = dict(np.load(path)) if path.exists() else {}
    cosy = run_cosyvoice.Cosy(args)
    for k, it in enumerate(items):
        for name in args.systems:
            system = f"cosyvoice_{name}"
            if f"{it['id']}/tokens" in saved[name]:
                continue
            setting, kind, seed = SYSTEMS[name]
            job = cosy.job(it, sb.SETTINGS[setting])
            if kind == "global":
                job["gate"] = lambda pos: True
            elif kind == "dur":
                job["gate"] = duration_gate(it, sf)
            else:
                job["dilate"] = kind
            torch.manual_seed(seed)
            torch.cuda.synchronize()
            start = time.perf_counter()
            audio = cosy.synth(it, job).numpy()
            torch.cuda.synchronize()
            gen_s = time.perf_counter() - start
            wav = args.out / system / f"{it['id']}.wav"
            if (system, it["id"]) in done:
                same = same_audio(audio, wav, torch, sf)
            else:
                same = True
                wav.parent.mkdir(exist_ok=True)
                sf.write(wav, audio, cosy.sample_rate)
                sb.append_jsonl(args.out / "windows.jsonl",
                                {"id": it["id"], "system": system, "in_window": round(job.get("in_window", 0.0), 4)})
                sb.append_jsonl(args.out / "timing.jsonl", {"id": it["id"], "system": system, "type": it["type"],
                                                           "gen_s": round(gen_s, 3),
                                                           "out_s": round(len(audio) / cosy.sample_rate, 2)})
            saved[name][f"{it['id']}/tokens"] = np.array(job["tokens"], dtype=np.int16)
            saved[name][f"{it['id']}/guided"] = np.array(job["guided"], dtype=bool)
            saved[name][f"{it['id']}/same"] = np.array(same)
            np.savez_compressed(tok_dir / f"{system}.npz", **saved[name])
        print(f"[cosyvoice {k + 1}/{len(items)}] {it['id']}", flush=True)


if __name__ == "__main__":
    main()
