"""Best-of-2 rows with every quality column, and Drama 3 F1 on the clips its quality row uses. No judge calls.
Same rule as bench/best_of_n.py: judge run 1 picks seed 0 or 1, runs 2 and 3 score the pick.
    python -m bench.best_of_2_table --quality results/table1 --write results/table1/best_of_2
"""
import argparse, json, statistics as st
from pathlib import Path
from bench import superbench as sb
from bench.best_of_n import pick
from bench.local_judge import AUDIO_FIRST, DELTA, JUDGE, load, references
from bench.majority import f1, hit

ap = argparse.ArgumentParser(); ap.add_argument("--quality", type=Path, required=True); ap.add_argument("--write", required=True); ap.add_argument("--models", nargs="+", default=["omnivoice", "cosyvoice", "voxcpm", "voxcpmnv"])
a = ap.parse_args(); J = JUDGE + AUDIO_FIRST
def rows(folder, name, system): return {r["id"]: r for r in sb.read_jsonl(a.quality / folder / name) if r["system"] == system}
lines = ["| Set | Model | Row | Clips | F1 % (runs 2, 3) | WER % | SIM-o | UTMOS | Picks from seed 1 |", "|---" * 9 + "|"]; cells = []
for title, lang, outs, qs in (("SuperBench", "en", ("out", "out_s1"), ("seed0", "seed1")), ("Track 2", "en_t2", ("out_t2", "out_t2_s1"), ("track2_seed0", "track2_seed1"))):
    gt = references(lang)
    for m in a.models:
        s = f"{m}_base"; P = [[load(o, J, f"run{k}", s) for k in (1, 2, 3)] for o in outs]
        ids = sorted(set.intersection(*(set(r) for x in P for r in x)))
        q = [rows(f, "quality.jsonl", s) for f in qs]; u = [{i: r for i, r in rows(f, "mos.jsonl", s).items() if r["metric"] == "utmos"} for f in qs]
        for label, n in (("original, seed 0", 1), ("best-of-2", 2)):
            c = {i: pick([x[0] for x in P], i, n, gt, DELTA) for i in ids}
            miss = sum(i not in q[c[i]] or i not in u[c[i]] for i in ids); assert not miss, (title, m, label, miss)
            v = dict(f1=100 * st.fmean(f1({i: P[c[i]][k][i] for i in ids}, gt, DELTA) for k in (1, 2)),
                     wer=100 * st.fmean(min(q[c[i]][i]["wer"], 1.0) for i in ids), sim=st.fmean(q[c[i]][i]["sim"] for i in ids), utmos=st.fmean(u[c[i]][i]["value"] for i in ids))
            cells.append(dict(set=title, model=m, row=label, clips=len(ids), from_seed1=sum(c.values()), **v))
            lines.append(f"| {title} | {m} | {label} | {len(ids)} | {v['f1']:.2f} | {v['wer']:.2f} | {v['sim']:.4f} | {v['utmos']:.3f} | {sum(c.values())} |")
gt = references("en"); D = [load("out", J, f"run{k}", "drama_base") for k in (1, 2, 3)]
q = rows("seed0", "quality.jsonl", "drama_base"); u = {i: r for i, r in rows("seed0", "mos.jsonl", "drama_base").items() if r["metric"] == "utmos"}
kinds = {r["id"]: set(r["non_verbal_events"]) for r in json.loads(sb.dataset("en").read_text("utf-8"))}
lines += ["", "| Drama 3 clips | Number | F1 % per judge run | Mean F1 % | WER % | SIM-o | UTMOS |", "|---" * 7 + "|"]
for label, keep in (("all", set(D[0])), ("laugh and sigh (as in Table 1)", {i for i in D[0] if kinds[i] <= {"laugh", "laughter", "sigh"}})):
    assert all(keep <= set(p) for p in D) and keep <= set(q) and keep <= set(u), "missing clips"
    x = [100 * f1({i: p[i] for i in keep}, gt, DELTA) for p in D]
    v = dict(f1=st.fmean(x), wer=100 * st.fmean(min(q[i]["wer"], 1.0) for i in keep), sim=st.fmean(q[i]["sim"] for i in keep), utmos=st.fmean(u[i]["value"] for i in keep))
    lines.append(f"| {label} | {len(keep)} | {' '.join(f'{y:.2f}' for y in x)} | {v['f1']:.2f} | {v['wer']:.2f} | {v['sim']:.4f} | {v['utmos']:.3f} |")
    cells.append(dict(set="SuperBench", model="drama", row=label, clips=len(keep), **v))
print("\n".join(lines)); print(sorted({k for i in D[0] for k in kinds[i]}))
Path(a.write + ".md").write_text("\n".join(lines) + "\n"); Path(a.write + ".json").write_text(json.dumps(cells, indent=1))
