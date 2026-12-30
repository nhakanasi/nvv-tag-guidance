"""Score clips with a local Qwen3-Omni judge (bench/serve_judge.sh), many clips at once, and compute F1.

Each clip goes through NVV-SuperBench's own predict_nvc.py `process_one`: its answer checks, one re-ask on a badly
formed answer, and position logic are unchanged. Two things differ: the model that answers, and the prompt, which is
read from bench/nvv_prompt.py (only {target_tag}, {allowed} and {ref_text} are filled in). F1 is bench/majority.py's,
the definition behind Table 1. Numbers are comparable only under one judge and one prompt.

    bash bench/serve_judge.sh start && bash bench/serve_judge.sh wait
    python -m bench.local_judge judge --outs out out_s1 out_s2 out_t2 out_t2_s1 --runs 1 2 3
    python -m bench.local_judge table --write results/table1/f1.md
    bash bench/serve_judge.sh stop

Order: predict_nvc.py sends the prompt, then the clip. With this judge that order often puts the tag at the very end of
the sentence, even when its own explanation names the right place. `--audio-first` sends the clip first, prompt text
unchanged; its answers go to <judge>-audiofirst. Read them with `table --judge qwen3-omni-30b-a3b-instruct-audiofirst`.

Folders named *_t2* are scored against Track 2 (data/nvbench_data_en_t2.json), the others against SuperBench.
Predictions: <out>/nvv_pred/<judge>/run<k>/<system>/<system>.json, plus .raw.json (full answers) and .skipped.json.
A finished system is skipped on a rerun; clips that failed are tried again. `--control` asks about a type that was NOT
requested, to measure how often the judge says "present" anyway; it writes to run "control" and never enters F1.
"""
import argparse
import ast
import base64
import functools
import hashlib
import importlib.util
import json
import os
import statistics as st
import sys
import threading
import time
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

from bench import superbench as sb
from bench.majority import f1, hit, ref_index

PREDICT = sb.BENCH / "evaluation" / "objective_evaluation" / "nvv_precision_recall_f1_distance" / "predict_nvc.py"
JUDGE = "qwen3-omni-30b-a3b-instruct"
AUDIO_FIRST = "-audiofirst"  # folder suffix, so that the two orders never mix
OUTS = ["out", "out_s1", "out_s2", "out_t2", "out_t2_s1"]
MODELS = ["omnivoice", "cosyvoice", "chatterbox", "ming", "voxcpm", "voxcpmft", "drama"]  # complete runs; Dia and CosyVoice 3 are partial
NAMES = {"base": "original", "p2": "presence", "e2": "excitation", "p2e2": "both", "base_cfg4": "CFG 4"}
DELTA = sb.CONFIG["judge"]["delta"]
MAX_TOKENS = 1024
LOCAL = threading.local()


class Model:
    """Stand-in for the Gemini model object: sends the prompt and the clip to the local server."""

    def __init__(self, url, name, audio_first=False):
        self.url, self.name, self.audio_first = url.rstrip("/") + "/v1/chat/completions", name, audio_first

    def generate_content(self, contents, generation_config=None, **_):
        if not hasattr(LOCAL, "http"):
            LOCAL.http = requests.Session()
            LOCAL.http.trust_env = False  # never through a proxy
        content = []
        for part in reversed(contents) if self.audio_first else contents:  # predict_nvc.py passes [prompt, clip]
            if isinstance(part, str):
                content.append({"type": "text", "text": part})
            else:
                content.append({"type": "input_audio", "input_audio": {
                    "data": base64.b64encode(part["data"]).decode(), "format": "wav"}})
        cfg = generation_config or {}
        body = {"model": self.name, "messages": [{"role": "user", "content": content}], "max_tokens": MAX_TOKENS,
                "temperature": cfg.get("temperature", 0.0),
                "response_format": {"type": "json_schema", "json_schema": {"name": "verdict",
                                                                           "schema": cfg["response_schema"]}}}
        r = LOCAL.http.post(self.url, json=body, timeout=600)
        if not r.ok:
            raise RuntimeError(f"judge {r.status_code}: {r.text[:300]}")
        choice = r.json()["choices"][0]
        if choice["finish_reason"] != "stop":  # a cut-off answer must not count as "not present"
            raise RuntimeError(f"judge answer not finished ({choice['finish_reason']})")
        return types.SimpleNamespace(text=choice["message"]["content"])


def load_predictor():
    stub = types.ModuleType("google.generativeai")
    stub.GenerativeModel = Model
    google = sys.modules.setdefault("google", types.ModuleType("google"))
    google.generativeai = sys.modules["google.generativeai"] = stub
    spec = importlib.util.spec_from_file_location("predict_nvc", PREDICT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_prompt(path):
    """The prompt is the file's text (its module docstring). str.format would trip over the JSON braces."""
    text = ast.get_docstring(ast.parse(Path(path).read_text(encoding="utf-8")), clean=False).strip()
    for blank in ("{target_tag}", "{allowed}", "{ref_text}"):
        if blank not in text:
            raise SystemExit(f"{path}: {blank} is missing")

    def build(ref_text, target_tag, allowed_tags):
        allowed = ", ".join(f"<{t}>" for t in allowed_tags)
        return text.replace("{target_tag}", target_tag).replace("{allowed}", allowed).replace("{ref_text}", ref_text)
    return build, hashlib.sha1(text.encode()).hexdigest()


def lang_of(out):
    return "en_t2" if "_t2" in Path(out).name else "en"


@functools.lru_cache(maxsize=None)
def wanted(model, lang):
    return frozenset(sb.reported(model, [i["id"] for i in sb.items(model, lang=lang)]))


def other_type(item_id, own, types_):
    """A fixed wrong type for the control question."""
    rest = [t for t in types_ if t != own]
    return rest[int(hashlib.sha1(item_id.encode()).hexdigest(), 16) % len(rest)]


def judge(args):
    pn = load_predictor()
    pn.build_verify_prompt, prompt_sha = load_prompt(args.prompt)
    schema, model = pn.build_response_schema(), Model(args.url, JUDGE, args.audio_first)
    cfg = argparse.Namespace(pos_unit="word", input_mode="bytes", fail_fast=False, temperature=0.0, retry=1,
                             net_retry=2, save_prompts=False, min_sleep=0.0, delete_uploaded=False,
                             model_name=args.judge)
    jobs = []
    for run in ["control"] if args.control else [f"run{k}" for k in args.runs]:
        for out in map(Path, args.outs):
            lang = lang_of(out)
            gt = {r["id"].lower(): r for r in json.loads(sb.dataset(lang).read_text(encoding="utf-8"))}
            allowed = sorted({t for r in gt.values() for t in pn.infer_tags_from_gt_record(r)})
            if args.control:
                for r in gt.values():
                    own = r["non_verbal_events"][0]
                    new = other_type(r["id"], own, allowed)
                    r["text_with_mark"] = sb.MARK_RE.sub(f"<{new}>", r["text_with_mark"])
                    r["non_verbal_events"] = [new]
            for d in sorted(p for p in out.iterdir() if p.name.split("_")[0] in MODELS and p.is_dir()):
                if args.systems and d.name not in args.systems:
                    continue
                keep = wanted(d.name.split("_")[0], lang)
                root = d.resolve()  # once per folder: a lookup per clip takes minutes on a shared disk
                clips = [root / n for n in sorted(os.listdir(root)) if n.endswith(".wav") and n[:-4] in keep]
                clips = clips[:args.limit] if args.limit else clips
                dest = out / "nvv_pred" / args.judge / run / d.name
                old = [json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
                       for f in (dest / f"{d.name}.json", dest / f"{d.name}.raw.json")]
                todo = [p for p in clips if str(p) not in old[0]]
                if todo:
                    jobs.append((run, dest, gt, allowed, old, todo))
    total, t0, done, failed = sum(len(j[5]) for j in jobs), time.time(), 0, 0
    print(f"{total} clips in {len(jobs)} system runs, prompt {prompt_sha[:10]}, {args.workers} at once", flush=True)
    with ThreadPoolExecutor(args.workers) as pool:
        queued = [(j, [pool.submit(pn.process_one, str(p), cfg, lambda: model, schema, j[2], j[3], set(j[3]), None)
                       for p in j[5]]) for j in jobs]
        for (run, dest, _, _, (ok, raw), todo), futures in queued:
            skipped = {}
            for p, fut in zip(todo, futures):
                try:
                    status, key, payload = fut.result()
                except Exception as e:  # noqa: BLE001 - one bad clip must not stop the run; it is reported below
                    status, key, payload = "skip", str(p), {"reason": "crash", "error": repr(e)}
                if status == "ok" and payload[1]["parsed"]:
                    ok[key], raw[key] = payload
                    raw[key]["prompt_sha1"] = prompt_sha
                else:
                    skipped[key] = payload if status != "ok" else {"reason": "answer was not JSON"}
            dest.mkdir(parents=True, exist_ok=True)
            for suffix, data in ((".raw.json", raw), (".skipped.json", skipped), (".json", ok)):
                pn.safe_dump_json(str(dest / f"{dest.name}{suffix}"), data)
            done, failed = done + len(todo), failed + len(skipped)
            rate = done / (time.time() - t0)
            print(f"{time.strftime('%H:%M:%S')} {run} {dest.parents[3].name}/{dest.name}: {len(todo) - len(skipped)} ok, "
                  f"{len(skipped)} failed | {done}/{total}, {rate:.1f} clips/s, {(total - done) / rate / 60:.0f} min left",
                  flush=True)
    print(f"DONE {done} clips, {failed} failed, {(time.time() - t0) / 60:.1f} min", flush=True)
    return 1 if failed else 0


def load(out, judge_name, run, system):
    path = Path(out) / "nvv_pred" / judge_name / run / system / f"{system}.json"
    if not path.exists():
        return {}
    keep = wanted(system.split("_")[0], lang_of(out))
    return {v["id"]: v for v in json.loads(path.read_text(encoding="utf-8")).values() if v["id"] in keep}


@functools.lru_cache(maxsize=None)
def references(lang):
    return {r["id"]: ref_index(r["text_with_mark"], "word") for r in json.loads(sb.dataset(lang).read_text("utf-8"))}


def score(preds, lang):
    """F1 (bench/majority.py) with its parts. As there, a clip whose reference position the predictor could not read
    (a marker spelled unlike its type, `<hissing>` for hiss) uses the position counted from the reference text."""
    refs = references(lang)
    hits = sum(hit(p, refs[i], DELTA) for i, p in preds.items())
    present = sum(bool(p["present"]) for p in preds.values())
    extra = sum(len(p.get("hallucinated_events") or []) for p in preds.values())
    return {"f1": f1(preds, refs, DELTA), "p": hits / max(present + extra, 1), "r": hits / len(preds),
            "present": present / len(preds), "extra": extra / len(preds), "n": len(preds)}


def table(args):
    lines = [f"Judge answers: {args.judge}, prompt bench/nvv_prompt.py. F1 as in bench/majority.py ({DELTA}-word collar), mean "
             "over judge runs, then over seeds.", ""]
    cells = []
    for title, outs, lang in (("NVV-SuperBench", ["out", "out_s1", "out_s2"], "en"),
                              ("Track 2", ["out_t2"], "en_t2"), ("Track 2, seed 1", ["out_t2_s1"], "en_t2")):
        lines += [f"## {title}", "", "| Model | Setting | Seeds | Judge runs | Clips judged | F1 % | F1 per seed | P % | R % "
                  "| Said present % | Extra sounds per clip |", "|---" * 11 + "|"]
        for model in MODELS:
            want = len(wanted(model, lang))
            for name, label in NAMES.items():
                per_seed, runs, clips = [], [], 0
                for out in outs:
                    got = [p for k in (1, 2, 3) if (p := load(out, args.judge, f"run{k}", f"{model}_{name}"))]
                    if got:
                        s = [score(p, lang) for p in got]
                        per_seed.append({k: st.fmean(x[k] for x in s) for k in s[0]})
                        runs.append(len(got))
                        clips += min(len(p) for p in got)
                if not per_seed:
                    continue
                m = {k: st.fmean(x[k] for x in per_seed) for k in per_seed[0]}
                note = "" if clips == want * len(per_seed) else f" of {want * len(per_seed)}"
                lines.append(f"| {model} | {label} | {len(per_seed)} | {min(runs)} | {clips}{note} | {100 * m['f1']:.1f} | "
                             + " ".join(f"{100 * x['f1']:.1f}" for x in per_seed) + f" | {100 * m['p']:.1f} | "
                             f"{100 * m['r']:.1f} | {100 * m['present']:.1f} | {m['extra']:.2f} |")
                cells.append({"set": title, "model": model, "setting": name, "seeds": len(per_seed), "runs": min(runs),
                              "clips": clips, "f1": m["f1"], "f1_per_seed": [x["f1"] for x in per_seed]})
        lines.append("")
    text = "\n".join(lines)
    print(text)
    if args.write:
        Path(args.write).write_text(text, encoding="utf-8")
        Path(args.write).with_suffix(".json").write_text(json.dumps(cells, indent=1), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    j, t = sub.add_parser("judge"), sub.add_parser("table")
    for p in (j, t):
        p.add_argument("--judge", default=JUDGE, help="folder name of the judge's answers")
    j.add_argument("--url", default="http://127.0.0.1:18431")
    j.add_argument("--outs", nargs="+", default=OUTS)
    j.add_argument("--systems", nargs="*", help="only these, for example omnivoice_base (default: all)")
    j.add_argument("--runs", nargs="+", type=int, default=[1])
    j.add_argument("--prompt", default=str(sb.ROOT / "bench" / "nvv_prompt.py"))
    j.add_argument("--workers", type=int, default=256, help="clips in flight")
    j.add_argument("--limit", type=int, default=0, help="first N clips per system, for a test")
    j.add_argument("--control", action="store_true", help="ask about a type that was not requested")
    t.add_argument("--write")
    j.add_argument("--audio-first", action="store_true", help="send the clip before the prompt (see above)")
    args = ap.parse_args()
    if args.cmd == "judge" and args.audio_first:
        args.judge += AUDIO_FIRST
    sys.exit(judge(args) if args.cmd == "judge" else table(args))


if __name__ == "__main__":
    main()
