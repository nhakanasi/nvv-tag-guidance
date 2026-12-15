"""Results over several judge runs: per-run F1 (mean and spread) and fixed / broken by majority vote.

F1 follows the benchmark's definition (TP: target present within the collar; FP: present elsewhere, plus every NVV
heard but not asked for; FN: target not hit), computed here so that it does not depend on eval_metrics.py.

The judge is noisy (eval/superbench JUDGE_SPREAD.md: a clip's hit flips between runs on about 2% of OmniVoice and
16% of CosyVoice 2 clips), so a clip counts as a hit when most runs hit it. A run hits a clip when the target is
present within the collar of the marked position. Positions are counted the same way for the prediction and the
reference (the judge pipeline's own word or character count), so a hyphenated word or a marker spelled differently
from its type (`<hissing>` for hiss) does not turn a hit into a miss as it does in the benchmark's scorer.

    python -m bench.majority --out out --systems omnivoice_base omnivoice_p2 omnivoice_e2 [--lang vi]

The first system is the reference for fixed / broken.
"""
import argparse
import json
import re
import statistics
from pathlib import Path

from bench import superbench as sb
from bench.score import DELTA, UNIT
from bench.stats import sign_test

MARK = re.compile(r"<[^<>]+>")


def ref_index(text_with_mark, unit):
    """Position of the first marker: words (or characters) before it."""
    before = MARK.split(text_with_mark, 1)[0]
    return len(before.split()) if unit == "word" else len(re.sub(r"\s", "", before))


def runs(out, judge, system):
    root = out / "nvv_pred" / judge
    keep = lambda run: {i: v for i, v in run.items() if i in set(sb.reported(system, run))}
    return [keep({v["id"]: v for v in json.loads(p.read_text(encoding="utf-8")).values()})
            for p in sorted(root.glob(f"run*/{system}/{system}.json"))]


def hit(pred, ref, delta):
    """`ref`: the reference position counted like the prediction (the judge pipeline's gt_pos), else ours."""
    pos, gt = pred.get("pred_pos"), pred.get("gt_pos")
    ref = gt["index"] if gt else ref
    return bool(pred.get("present") and pos and abs(pos["index"] - ref) <= delta)


def f1(run, gt, delta):
    tp = sum(hit(p, gt[i], delta) for i, p in run.items())
    fp = sum(bool(p.get("present")) - hit(p, gt[i], delta) + len(p.get("hallucinated_events") or [])
             for i, p in run.items())
    fn = len(run) - tp
    prec, rec = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return 2 * prec * rec / (prec + rec) if prec + rec else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--systems", nargs="+", required=True)
    ap.add_argument("--lang", default="en", choices=list(UNIT))
    ap.add_argument("--judge", default=sb.CONFIG["judge"]["model"])
    args = ap.parse_args()

    unit, delta = UNIT[args.lang], DELTA[args.lang]
    gt = {r["id"]: ref_index(r["text_with_mark"], unit) for r in json.loads(sb.dataset(args.lang).read_text("utf-8"))}
    votes, lines = {}, ["| system | runs | F1 per run | F1 mean (sd) | majority hits | fixed / broken | p |",
                        "|---|---|---|---|---|---|---|"]
    for system in args.systems:
        rs = runs(args.out, args.judge, system)
        ids = sorted(set.intersection(*(set(r) for r in rs)))
        votes[system] = {i: sum(hit(r[i], gt[i], delta) for r in rs) * 2 > len(rs) for i in ids}
        scores = [f1({i: r[i] for i in ids}, gt, delta) for r in rs]
        cells = ["-", "-"]
        if system != args.systems[0]:
            ref = votes[args.systems[0]]
            common = [i for i in ids if i in ref]
            fx = sum(votes[system][i] and not ref[i] for i in common)
            bk = sum(ref[i] and not votes[system][i] for i in common)
            cells = [f"{fx} / {bk}", f"{sign_test(fx, bk):.3g}"]
        sd = statistics.stdev(scores) if len(scores) > 1 else 0.0
        lines.append(f"| {system} | {len(rs)} | {' '.join(f'{x:.3f}' for x in scores)} | {statistics.fmean(scores):.3f} "
                     f"({sd:.3f}) | {sum(votes[system].values())}/{len(ids)} | " + " | ".join(cells) + " |")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
