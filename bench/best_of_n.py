"""Best-of-N native sampling, selected by the verifier (no judge calls here: it reads runs already made).

For each item, judge run 1 picks the lowest of native seeds 0 ... N-1 that it judges a hit, or seed 0 if it judges
none a hit; runs 2 and 3 score the pick, so selection and scoring never share a run. Native seed 0 is scored on the
same two runs for reference. Give one folder per seed, in seed order, each holding <model>_base judged 3 times.

    python -m bench.best_of_n --model omnivoice --outs out out_s1 out_s2 out_s3 ... [--ns 2 4 8]

With quality.jsonl in the folders, also prints the picks' mean WER (capped) and SIM-o.
"""
import argparse
import json
import statistics
from pathlib import Path

from bench import superbench as sb
from bench.majority import f1, hit, ref_index, runs
from bench.score import DELTA, UNIT
from bench.stats import sign_test

SCORING = (1, 2)  # runs 2 and 3, as indices


def pick(selection, i, n, gt, delta):
    """The seed run 1 selects for item i; `selection`: run 1's predictions per seed."""
    return next((s for s in range(n) if hit(selection[s][i], gt[i], delta)), 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--outs", nargs="+", type=Path, required=True, help="folders of native seeds 0, 1, 2, ...")
    ap.add_argument("--ns", nargs="+", type=int, default=[2, 4, 8])
    ap.add_argument("--judge", default=sb.CONFIG["judge"]["model"])
    ap.add_argument("--lang", default="en", choices=["en", "en_t2"], help="en_t2: Track 2")
    args = ap.parse_args()

    delta, system = DELTA["en"], f"{args.model}_base"
    gt = {r["id"]: ref_index(r["text_with_mark"], UNIT["en"])
          for r in json.loads(sb.dataset(args.lang).read_text("utf-8"))}
    judged = [runs(out, args.judge, system) for out in args.outs]  # [seed][run] -> {id: prediction}
    for out, rs in zip(args.outs, judged):
        if len(rs) != 3:
            raise SystemExit(f"{out}: {system} has {len(rs)} judge runs, needs 3")
    ids = sorted(set.intersection(*(set(r) for rs in judged for r in rs)))
    quality = []
    for out in args.outs:
        path = out / "quality.jsonl"
        rows = sb.read_jsonl(path) if path.exists() else []
        quality.append({r["id"]: r for r in rows if r["system"] == system})

    native = None
    print("| N | items | F1 (runs 2, 3) | F1 mean | items hit in both runs | gained / lost | p | not seed 0 | WER | SIM-o |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for n in [1] + [n for n in args.ns if n <= len(args.outs)]:
        seed = {i: pick([rs[0] for rs in judged], i, n, gt, delta) for i in ids}
        scores = [f1({i: judged[seed[i]][k][i] for i in ids}, gt, delta) for k in SCORING]
        both = {i: all(hit(judged[seed[i]][k][i], gt[i], delta) for k in SCORING) for i in ids}
        native = native or both
        up, down = sum(both[i] and not native[i] for i in ids), sum(native[i] and not both[i] for i in ids)
        q = [quality[seed[i]].get(i) for i in ids]
        wer, sim = (f"{statistics.fmean(min(r['wer'], 1.0) for r in q):.4f}",
                    f"{statistics.fmean(r['sim'] for r in q):.4f}") if all(q) else ("-", "-")
        print(f"| {n} | {len(ids)} | {' '.join(f'{x:.3f}' for x in scores)} | {statistics.fmean(scores):.3f} | "
              f"{sum(both.values())} | {up} / {down} | {sign_test(up, down):.3g} | "
              f"{sum(s > 0 for s in seed.values())} | {wer} | {sim} |")


if __name__ == "__main__":
    main()
