"""Score dev clips without the judge: FlexSED's posterior for the tag's sound class inside the tag's window.

Used to choose hyperparameters on the dev set (bench/make_dev.py), so neither the test items nor the judge play a
part in the choice. Only the types FlexSED has a class for are scored (CLASS); the rest count for WER and SIM-o
only (bench/quality.py). The window is the one the guided run used (<out>/windows.jsonl, written by the runners):
OmniVoice frames of the generated length T, mapped onto the saved clip in proportion (its post-processing trims
silence); CosyVoice 2 speech tokens at 25/s. The unguided clip is scored in the window of the item's first guided
system listed.

Per system: mean in-window peak, items detected (peak >= FlexSED's event threshold for the class), and items
detected / missed against the first system (exact sign test).

    python -m bench.dev_flexsed --out out_dev --model omnivoice --systems base p1 p2 p4 e1 e2 e4

Needs the VLSP checkout (FlexSED wrapper and checkpoint): VLSP_DIR, default ../VLSP. Writes <out>/flexsed_<model>.json.
"""
import argparse
import json
import os
import statistics
import sys
from pathlib import Path

from bench import superbench as sb
from bench.stats import sign_test

CLASS = {"laugh": "laughter", "sigh": "sigh", "breath": "breathing", "quick_breath": "breathing", "cough": "cough"}
FPS = 25


def flexsed():
    """FlexSED tracks(wav) -> ({class: posterior per frame}, seconds per frame), with VLSP's 14 prompts and thresholds."""
    vlsp = Path(os.environ.get("VLSP_DIR", sb.ROOT.parent / "VLSP"))
    sys.path[:0] = [str(vlsp)]
    import nvv14_eval
    import nvv_tags as nt
    from nvv.audio import resample
    from nvv.verify import TagConfirmer

    nt.TAG_PROMPT, nt.HI = nvv14_eval.PROMPTS, nvv14_eval.HI
    ana = nt.Analyzer.__new__(nt.Analyzer)
    ana.sed = TagConfirmer(nt.VSE / "third_party" / "FlexSED", nt.FLEXSED_CKPT, "cuda")
    return (lambda x, sr: ana.tracks(resample(x, sr, nt.SR))), nvv14_eval.HI


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", required=True, choices=["omnivoice", "cosyvoice"])
    ap.add_argument("--systems", nargs="+", required=True, help="settings; the first is the reference")
    ap.add_argument("--lang", default="en_dev", choices=sb.LANGS)
    args = ap.parse_args()

    import numpy as np
    import soundfile as sf

    items = {it["id"]: it for it in sb.items(args.model, lang=args.lang) if it["type"] in CLASS}
    win = {}
    for r in sb.read_jsonl(args.out / "windows.jsonl"):
        if r.get("lo") is not None:
            win[(r["system"], r["id"])] = r
    tracks, hi = flexsed()
    peak = {}
    for s in args.systems:
        system = f"{args.model}_{s}"
        for i, it in items.items():
            w = win.get((system, i)) or next((win[(f"{args.model}_{g}", i)] for g in args.systems
                                              if (f"{args.model}_{g}", i) in win), None)
            path = args.out / system / f"{i}.wav"
            if w is None or not path.exists():
                continue
            x, sr = sf.read(path, dtype="float32", always_2d=True)
            dur = len(x) / sr
            a, b = (w["lo"] / w["T"] * dur, w["hi"] / w["T"] * dur) if "T" in w else (w["lo"] / FPS, w["hi"] / FPS)
            tr, hop = tracks(x.mean(axis=1), sr)  # hop: seconds per posterior frame
            p = np.asarray(tr[CLASS[it["type"]]])
            t = np.arange(len(p)) * hop
            inside = p[(t >= a) & (t < b)]
            peak.setdefault(s, {})[i] = float(inside.max()) if len(inside) else 0.0
    (args.out / f"flexsed_{args.model}.json").write_text(json.dumps(peak), encoding="utf-8")

    ref = args.systems[0]
    print("| setting | items | mean in-window peak | detected | detected / missed vs", ref, "| p |")
    print("|---|---|---|---|---|---|")
    for s in args.systems:
        ids = sorted(set(peak.get(s, {})) & set(peak.get(ref, {})))
        det = {i: peak[s][i] >= hi[CLASS[items[i]["type"]]] for i in ids}
        base = {i: peak[ref][i] >= hi[CLASS[items[i]["type"]]] for i in ids}
        fx, bk = sum(det[i] and not base[i] for i in ids), sum(base[i] and not det[i] for i in ids)
        cells = ("-", "-") if s == ref else (f"{fx} / {bk}", f"{sign_test(fx, bk):.3g}")
        print(f"| {s} | {len(ids)} | {statistics.fmean(peak[s][i] for i in ids):.3f} | {sum(det.values())} | "
              f"{cells[0]} | {cells[1]} |")


if __name__ == "__main__":
    main()
