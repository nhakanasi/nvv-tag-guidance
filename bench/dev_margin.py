"""How far OmniVoice's rule-based window boundaries fall from where the words are spoken, on unguided dev clips.

The window (tagguide.omnivoice.Guide.window) places the start of the word before the tag and the end of the word
after it from the model's duration estimator, then widens both sides by a margin delta. Here we take those two
predicted boundaries from the logged windows (<out>/windows.jsonl: lo = A_s - delta, hi = A_e + delta + 1, in frames
of the generated length T) and compare them with where the words are spoken in the unguided clip,
by forced alignment of its text (torchaudio's MMS_FA), mapped in proportion (OmniVoice trims silence after
decoding). The error distribution sets delta without any NVV score.

    python -m bench.dev_margin --out out_dev [--delta 0.3]
"""
import argparse
import re
import statistics

from bench import superbench as sb

FPS = 25


def norm(word):
    """MMS_FA's alphabet: lowercase a-z and apostrophe."""
    return re.sub(r"[^a-z']", "", word.lower())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=sb.Path, required=True)
    ap.add_argument("--delta", type=float, default=sb.CONFIG["omnivoice"]["dilate_s"], help="margin the run used (s)")
    ap.add_argument("--lang", default="en_dev", choices=sb.LANGS)
    args = ap.parse_args()

    import soundfile as sf
    import torch
    import torchaudio
    from torchaudio.pipelines import MMS_FA as bundle

    model, aligner = bundle.get_model().to("cuda").eval(), bundle.get_aligner()
    tokenizer = bundle.get_tokenizer()
    win = {r["id"]: r for r in sb.read_jsonl(args.out / "windows.jsonl") if r["system"] == "omnivoice_base"}
    dil = args.delta * FPS
    err = {"start": [], "end": []}  # predicted minus spoken, seconds (positive: predicted late)
    for it in sb.items("omnivoice", lang=args.lang):
        w = win.get(it["id"])
        path = args.out / "omnivoice_base" / f"{it['id']}.wav"
        if w is None or not path.exists():
            continue
        head, tail = it["text"].split(it["tag"], 1)
        before, after = [norm(t) for t in head.split()], [norm(t) for t in tail.split()]
        keep = [k for k, t in enumerate(before + after) if t]  # words with letters
        words = [(before + after)[k] for k in keep]
        x, sr = sf.read(path, dtype="float32", always_2d=True)
        dur = len(x) / sr
        wav = torchaudio.functional.resample(torch.from_numpy(x.mean(axis=1)), sr, bundle.sample_rate)
        with torch.inference_mode():
            emission, _ = model(wav[None].to("cuda"))
            spans = aligner(emission[0], tokenizer(words))
        sec = wav.size(0) / bundle.sample_rate / emission.size(1)  # seconds per emission frame
        at = {k: (sp[0].start * sec, sp[-1].end * sec) for k, sp in zip(keep, spans)}
        k_before, k_after = len(before) - 1, len(before)
        if k_before in at and w["lo"] > 0:
            err["start"].append((w["lo"] + dil) / w["T"] * dur - at[k_before][0])
        if k_after in at and w["hi"] < w["T"]:
            err["end"].append((w["hi"] - 1 - dil) / w["T"] * dur - at[k_after][1])

    print(f"{len(err['start'])} start and {len(err['end'])} end boundaries")
    print("| boundary | median error (s) | 50% within (s) | 80% within | 90% within | 95% within |")
    print("|---|---|---|---|---|---|")
    for side, e in err.items():
        a = sorted(abs(v) for v in e)
        q = lambda p: a[min(len(a) - 1, int(p * len(a)))]
        print(f"| {side} | {statistics.median(e):+.2f} | {q(.5):.2f} | {q(.8):.2f} | {q(.9):.2f} | {q(.95):.2f} |")
    # a margin delta covers a boundary when it widens the window past the spoken word: start late by at most delta,
    # end early by at most delta
    need = [v for v in err["start"]] + [-v for v in err["end"]]
    for d in (0.0, 0.15, 0.3, 0.45, 0.6, 0.9):
        print(f"delta {d:.2f} s covers {sum(v <= d for v in need) / len(need):.0%} of boundaries")
    print(f"median shortfall to cover: {statistics.median(need):.2f} s")


if __name__ == "__main__":
    main()
