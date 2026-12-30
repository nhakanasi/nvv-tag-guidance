"""Dev gate and summary table of the full runs (metrics only, no judge).

    python -m bench.server_table gate --out out_dev --model voxcpm   # prints the settings that pass, logs all
    python -m bench.server_table table --write results/table1/table.md
    python -m bench.server_table table --lang en_t2 --write results/table1/table_track2.md

Run-on: a clip of 22 s or more, or more than twice as long as the original model's for the same sentence and seed.
WER is capped at 100% per clip, as in bench/quality.py; every score is the mean over clips, averaged over seeds.
RTF: total generation time over total audio, from out_rtf (nothing else on the GPU), without each run's first clip.
"""
import argparse
import statistics as st
from collections import defaultdict
from pathlib import Path

from bench import superbench as sb

LONG_S, RATIO = 22.0, 2.0
SETTINGS = [("base", "original"), ("p2", "presence"), ("e2", "excitation"), ("p2e2", "both")]
ROWS = [("omnivoice", "OmniVoice", "_cfg4", "CFG 4", 3), ("cosyvoice", "CosyVoice 2", None, None, 3),
        ("voxcpm", "VoxCPM2", "_cfg4", "CFG 4", 3), ("voxcpmnv", "VoxCPM2 fine-tuned", "_cfg4", "CFG 4", 3),
        ("chatterbox", "Chatterbox Turbo", None, None, 3), ("ming", "Ming-3.0-tts-0.5B", "_cfg4", "CFG 4", 3),
        ("dia", "Dia", "_cfg6", "CFG 6", 3)]


def rows(path):
    return sb.read_jsonl(path) if Path(path).exists() else []


def load(out, name, key):
    d = defaultdict(dict)
    for r in rows(Path(out) / name):
        if name != "mos.jsonl" or r["metric"] == "utmos":
            d[r["system"]][r["id"]] = r[key]
    return d


def run_ons(length, base):
    return sorted(i for i, s in length.items() if s >= LONG_S or (i in base and s > RATIO * base[i]))


def gate(args):
    length, wer = load(args.out, "timing.jsonl", "out_s"), load(args.out, "quality.jsonl", "wer")
    ref = f"{args.model}_base"
    n = len(length[ref])
    mean = {s: st.fmean(min(w, 1) for w in v.values()) for s, v in wer.items() if v}
    keep, lines = [], []
    for name, label in SETTINGS[1:]:
        s = f"{args.model}_{name}"
        if len(length[s]) != n or len(wer[s]) != n or len(wer[ref]) != n:
            lines.append(f"{args.model} {label}: skipped, the dev test is incomplete ({len(wer[s])} of {n} clips scored)")
            continue
        extra = len(run_ons(length[s], length[ref])) - len(run_ons(length[ref], length[ref]))
        diff = 100 * (mean[s] - mean[ref])
        why = f"{extra} extra run-on clips, WER {diff:+.1f} points against the original ({n} dev sentences)"
        ok = extra < 3 and diff <= 10
        lines.append(f"{args.model} {label}: {'passed' if ok else 'FAILED the dev test'}: {why}")
        keep += [name] if ok else []
    with open(args.log, "a", encoding="utf-8") as f:
        f.write("".join(f"- {x}\n" for x in lines))
    print(" ".join(keep))


def table(args):
    t2 = args.lang == "en_t2"  # seed 0, plus the original with seed 1 (for best-of-2) in a row of its own
    outs = ["out_t2", "out_t2_s1"] if t2 else ["out", "out_s1", "out_s2"]
    data = [{k: load(o, f, key) for k, f, key in (("len", "timing.jsonl", "out_s"), ("wer", "quality.jsonl", "wer"),
                                                  ("sim", "quality.jsonl", "sim"), ("mos", "mos.jsonl", "value"))}
            for o in outs]
    speed = defaultdict(list)
    for r in rows("out_rtf/timing.jsonl"):
        speed[r["system"]].append(r)
    lines = ["| Model | Setting | Clips done | WER % | SIM-o | UTMOS | RTF | Run-on clips |", "|---|---|---|---|---|---|---|---|"]
    for model, title, cfg, cfg_label, seeds in ROWS:
        want = set(sb.reported(model, [i["id"] for i in sb.items(model, lang=args.lang)]))
        cells = [(name, label, data[:1 if t2 else seeds]) for name, label in SETTINGS]
        cells += [("base", "original, seed 1", data[1:2])] if t2 else []
        cells += [("base" + cfg, cfg_label, data[:1])] if cfg else []
        for name, label, used in cells:
            s, k = f"{model}_{name}", len(used)
            clips, on, score = 0, 0, {"wer": [], "sim": [], "mos": []}
            for d in used:
                length = {i: v for i, v in d["len"][s].items() if i in want}
                clips += len(length)
                on += len(run_ons(length, d["len"][f"{model}_base"]))
                for m in score:
                    v = [min(x, 1) if m == "wer" else x for i, x in d[m][s].items() if i in want]
                    if len(v) == len(want):  # only complete seeds
                        score[m].append(st.fmean(v))
            full = clips == k * len(want)
            cell = lambda m, f: f(st.fmean(score[m])) if full and len(score[m]) == k else "–"
            t = speed[s][1:]
            rtf = f"{sum(r['gen_s'] for r in t) / sum(r['out_s'] for r in t):.3f}" if t else "–"
            lines.append(f"| {title} | {label} | {clips} of {k * len(want)} | {cell('wer', lambda x: f'{100 * x:.2f}')} | "
                         f"{cell('sim', lambda x: f'{x:.3f}')} | {cell('mos', lambda x: f'{x:.2f}')} | {rtf} | {on} |")
    text = "\n".join(lines) + "\n"
    if args.write:
        args.write.write_text(text, encoding="utf-8")
    print(text)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(required=True)
    g = sub.add_parser("gate")
    g.add_argument("--out", required=True)
    g.add_argument("--model", required=True)
    g.add_argument("--log", required=True)
    g.set_defaults(run=gate)
    t = sub.add_parser("table")
    t.add_argument("--write", type=Path)
    t.add_argument("--lang", default="en", choices=["en", "en_t2"])
    t.set_defaults(run=table)
    args = ap.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
