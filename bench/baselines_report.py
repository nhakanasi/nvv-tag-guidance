"""The baseline rows of the results table (bench/run_baseline.py), each next to CosyVoice 2 on the same items.

Per row: items, F1 of one judge run (run 1), hits in that run, WER, SIM-o and RTF (eval/superbench/BASELINES.md
gives the formulas). The CosyVoice 2 rows (unguided, presence, excitation) are recomputed on the baseline's items,
also from judge run 1, so each baseline compares only with the CosyVoice 2 rows under it.

    python -m bench.baselines_report --root <Para>/eval/superbench [--models voxcpm voxcpmnv dia drama]
"""
import argparse
import json
import statistics
from pathlib import Path

from bench import superbench as sb
from bench.majority import f1, hit, ref_index, runs
from bench.score import DELTA, UNIT

WER_CAP = 1.0


def row(out, system, ids, gt, judge):
    delta = DELTA["en"]
    first = [{i: r[i] for i in ids if i in r} for r in runs(out, judge, system)[:1]]
    judged = first[0] if first and len(first[0]) == len(ids) else None
    q = {r["id"]: r for r in sb.read_jsonl(out / "quality.jsonl") if r["system"] == system} \
        if (out / "quality.jsonl").exists() else {}
    t = [r for r in sb.read_jsonl(out / "timing.jsonl") if r["system"] == system and r["id"] in set(ids)]
    cells = [f"{f1(judged, gt, delta):.3f}", str(sum(hit(judged[i], gt[i], delta) for i in ids))] \
        if judged else ["-", "-"]
    if all(i in q for i in ids):
        cells += [f"{statistics.fmean(min(q[i]['wer'], WER_CAP) for i in ids):.3f}",
                  f"{statistics.fmean(q[i]['sim'] for i in ids):.3f}"]
    else:
        cells += ["-", "-"]
    cells.append(f"{sum(r['gen_s'] for r in t) / sum(r['out_s'] for r in t):.2f}" if t else "-")
    return f"| {system} | {len(ids)} | " + " | ".join(cells) + " |"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True, help="folder holding out/ and out_baselines/")
    ap.add_argument("--models", nargs="+", default=["voxcpm", "voxcpmnv", "dia", "drama"])
    args = ap.parse_args()

    judge = sb.CONFIG["judge"]["model"]
    gt = {r["id"]: ref_index(r["text_with_mark"], UNIT["en"])
          for r in json.loads(sb.dataset("en").read_text(encoding="utf-8"))}
    lines = ["| system | items | F1 (run 1) | hits (run 1) | WER | SIM-o | RTF |", "|---|---|---|---|---|---|---|"]
    for m in args.models:
        folder = args.root / "out_baselines" / f"{m}_base"
        ids = sorted(p.stem for p in folder.glob("*.wav")) if folder.exists() else []
        if not ids:
            continue
        lines.append(row(args.root / "out_baselines", f"{m}_base", ids, gt, judge))
        cosy = set(i["id"] for i in sb.items("cosyvoice"))
        shared = [i for i in ids if i in cosy]
        if shared and len(shared) < len(ids):  # the baseline again, on the items CosyVoice 2 also has
            lines.append(row(args.root / "out_baselines", f"{m}_base", shared, gt, judge))
        for s in ["cosyvoice_base", "cosyvoice_p2", "cosyvoice_e2"]:
            if shared:
                lines.append(row(args.root / "out", s, shared, gt, judge))
    text = "\n".join(lines)
    (args.root / "out_baselines" / "baselines_report.md").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
