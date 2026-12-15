"""Blinded clip set for a listening test of the judge: no guidance, presence guidance and excitation (seed 0), plus the
benchmark's own clip of the item where it ships one.

Listeners answer the judge's question on a subset of its clips (is the tagged sound there, and at its place?), so
their answers can be compared with the judge's majority verdict, stored in the key. The benchmark's clips
(NVV-SuperBench audio/en-tag/<type>/<system>/<id>.wav, made by its authors with the same model) are not judged by
our runs, so their verdict is left empty.

Items are drawn at random within each tag type (fixed seed), from those with a benchmark clip when a type has any,
so the set is not picked by outcome. Clips get random names, and their loudness is matched (RMS to TARGET_DBFS,
peak kept below 0.99) so that level does not give the setting away. Writes, under --dst:

    audio/<clip>.wav   the clips (24 kHz, 16-bit)
    sheet.csv          clip, model, text (with the tag where it belongs): what listeners see, in random order
    key.csv            clip, model, item, type, setting, judge verdict: keep away from listeners
    index.html         the test page for listeners (clip and text only; per-listener order; answers as CSV)

    python -m bench.make_listening --out <eval>/out --dst <eval>/listening
"""
import argparse
import csv
import json
import random
import re
import shutil
from pathlib import Path

import numpy as np
import soundfile as sf

from bench import superbench as sb
from bench.majority import ref_index, runs, hit
from bench.score import DELTA, UNIT

SETTINGS = ["base", "p2", "e2"]
PER_TYPE = {"omnivoice": 1, "cosyvoice": 1}
ORIGINAL = {"cosyvoice": "Cosyvoice2"}  # the benchmark's folder name for the model's clips
TARGET_DBFS = -23.0
# Types left out after sampling (the draw, and so every other clip's item and name, stays as it was): the model
# reads [dissatisfaction-hnn] aloud, and listeners could not reliably judge hiss and clucking.
EXCLUDE = {"hmm", "hiss", "clucking"}


def level(x):
    rms = np.sqrt(np.mean(x ** 2)) or 1e-9
    y = x * 10 ** (TARGET_DBFS / 20) / rms
    peak = np.abs(y).max()
    return y * 0.99 / peak if peak > 0.99 else y


def verdicts(out, system, gt):
    """Judge majority over its runs: 'at place' (target within the collar), 'elsewhere' (present, off it) or
    'absent'; plus the per-run hit and presence counts."""
    rs = runs(out, sb.CONFIG["judge"]["model"], system)
    v = {}
    for i in set.intersection(*(set(r) for r in rs)):
        h = sum(hit(r[i], gt[i], DELTA["en"]) for r in rs)
        pr = sum(bool(r[i].get("present")) for r in rs)
        verdict = "at place" if 2 * h > len(rs) else "elsewhere" if 2 * pr > len(rs) else "absent"
        v[i] = {"judge": verdict, "judge_hit_runs": f"{h}/{len(rs)}", "judge_present_runs": f"{pr}/{len(rs)}"}
    return v


def originals(model):
    """Item id -> the benchmark's own clip of it for this model."""
    if model not in ORIGINAL:
        return {}
    return {p.stem: p for p in (sb.BENCH / "audio" / "en-tag").glob(f"*/{ORIGINAL[model]}/*.wav")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True, help="synthesis output with <model>_<setting>/<id>.wav")
    ap.add_argument("--dst", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    data = json.loads(sb.dataset("en").read_text("utf-8"))
    marked = {r["id"]: r["text_with_mark"] for r in data}
    gt = {r["id"]: ref_index(r["text_with_mark"], UNIT["en"]) for r in data}
    judged = {f"{m}_{s}": verdicts(args.out, f"{m}_{s}", gt) for m in PER_TYPE for s in SETTINGS}
    shutil.rmtree(args.dst / "audio", ignore_errors=True)
    (args.dst / "audio").mkdir(parents=True)
    names = rng.sample(range(10000, 100000), 2000)
    rows = []
    for model, n in PER_TYPE.items():
        orig = originals(model)
        by_type = {}
        for it in sb.items(model, lang="en"):
            if all((args.out / f"{model}_{s}" / f"{it['id']}.wav").exists() and it["id"] in judged[f"{model}_{s}"]
                   for s in SETTINGS):
                by_type.setdefault(it["type"], []).append(it)
        for kind in sorted(by_type):
            pool = [it for it in by_type[kind] if it["id"] in orig] or by_type[kind]
            for it in rng.sample(pool, n):
                text = re.sub(r"<([^<>]+)>", lambda m: f"[{m.group(1)}]", marked[it["id"]])
                clips = {s: args.out / f"{model}_{s}" / f"{it['id']}.wav" for s in SETTINGS}
                if it["id"] in orig:
                    clips["original"] = orig[it["id"]]
                for s, path in clips.items():
                    clip = f"c{names.pop()}"
                    if kind in EXCLUDE:
                        continue
                    x, sr = sf.read(path, dtype="float32", always_2d=True)
                    sf.write(args.dst / "audio" / f"{clip}.wav", level(x.mean(axis=1)), sr, subtype="PCM_16")
                    rows.append({"clip": clip, "model": model, "item": it["id"], "type": kind, "setting": s, "text": text,
                                 **judged.get(f"{model}_{s}", {}).get(it["id"], {})})
    rng.shuffle(rows)
    with open(args.dst / "sheet.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, ["clip", "model", "text"], extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    with open(args.dst / "key.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, ["clip", "model", "item", "type", "setting", "judge", "judge_hit_runs",
                                "judge_present_runs"], extrasaction="ignore")
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: (r["model"], r["item"], r["setting"])))
    page = (Path(__file__).with_name("listening_template.html")).read_text("utf-8")
    clips = json.dumps([{"clip": r["clip"], "text": r["text"]} for r in rows], ensure_ascii=False)
    (args.dst / "index.html").write_text(page.replace("__CLIPS__", clips.replace("</", "<\\/")), "utf-8")
    print(f"{len(rows)} clips, {len({r['item'] for r in rows})} items -> {args.dst}")


if __name__ == "__main__":
    main()
