"""VoxCPM2 on NVV-SuperBench with and without tag-local guidance.

Writes <out>/<model>_<setting>/<id>.wav, <out>/timing.jsonl and <out>/windows.jsonl. Resumes a stopped run. The model is
loaded without torch.compile (tagguide/voxcpm.py), for every setting alike. Checkpoint: VOXCPM_CKPT, or
VOXCPMNV_CKPT for --model voxcpmnv (VoxCPM2 fine-tuned on NVV-tagged speech; its own tags and items).

    python -m bench.run_voxcpm --out out [--settings base p2 e2 p2e2] [--lang en_dev]
    python -m bench.run_voxcpm --out out --settings base --cfg_value 4 --suffix _cfg4
    python -m bench.run_voxcpm --parity 3    # `base` against the unmodified model, same seed
"""
import argparse
import os
import time
from pathlib import Path

from bench import superbench as sb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path)
    ap.add_argument("--model", default="voxcpm", choices=["voxcpm", "voxcpmnv"])
    ap.add_argument("--types", nargs="+", default=None, help="only these benchmark types")
    ap.add_argument("--settings", nargs="+", default=["base", "p2", "e2", "p2e2"], choices=list(sb.SETTINGS))
    ap.add_argument("--heads", nargs="+", default=sb.CONFIG["voxcpm"]["heads"], help="alignment heads as layer.head (chosen on en_dev)")
    ap.add_argument("--dilate", type=int, default=sb.CONFIG["voxcpm"]["dilate"], help="text tokens added on each side of the window")
    ap.add_argument("--cfg_value", type=float, default=None, help="VoxCPM2's own CFG (default 2); needs --suffix")
    ap.add_argument("--suffix", default="", help="appended to the system names")
    ap.add_argument("--per_type", type=int, default=0)
    ap.add_argument("--seed", type=int, default=sb.CONFIG["seed"])
    ap.add_argument("--lang", default="en", choices=sb.LANGS)
    ap.add_argument("--checkpoint", default=None, help="default: <MODEL>_CKPT, else the config's")
    ap.add_argument("--record", type=Path, help="also save every head's attention over the text here (.pt)")
    ap.add_argument("--parity", type=int, default=0, help="only compare `base` with the unmodified model on N items")
    args = ap.parse_args()
    args.checkpoint = args.checkpoint or os.environ.get(f"{args.model.upper()}_CKPT") or \
        sb.CONFIG[args.model]["checkpoint"]
    if not args.parity and args.out is None:
        ap.error("--out is required")
    if args.cfg_value is not None and not args.suffix:
        ap.error("--cfg_value needs --suffix, or the clips would pass for the default scale's")

    import numpy as np
    import soundfile as sf
    import torch
    from voxcpm import VoxCPM

    from bench.run_baseline import seed_all
    from tagguide.voxcpm import Guide, make_job

    heads = [tuple(int(x) for x in h.split(".")) for h in args.heads]
    items = sb.items(args.model, lang=args.lang, types=args.types, per_type=args.per_type)
    if args.parity:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True, warn_only=True)
    vox = VoxCPM.from_pretrained(args.checkpoint, load_denoiser=False, optimize=False)
    build, prompts = vox.tts_model.build_prompt_cache, {}

    def build_once(**kw):  # encode each reference voice once, so that every setting starts from the same prompt
        key = tuple(sorted(kw.items()))
        if key not in prompts:
            prompts[key] = build(**kw)
        return prompts[key]

    vox.tts_model.build_prompt_cache = build_once
    options = {} if args.cfg_value is None else {"cfg_value": args.cfg_value}

    def call(it):
        ref_wav, ref_text = sb.ref_for(it["id"])
        seed_all(args.seed)
        return dict(text=it["text"], prompt_wav_path=str(ref_wav), prompt_text=ref_text,
                    reference_wav_path=str(ref_wav), seed=args.seed, **options)

    chosen = items[::max(1, len(items) // max(args.parity, 1))][:args.parity]
    if chosen:  # as before a run: one clip thrown away (the first clip of a process may differ, reported below)
        first = np.asarray(vox.generate(**call(chosen[0])))
    native = [[np.asarray(vox.generate(**call(it))) for _ in range(3)] for it in chosen]  # before any hook
    if chosen:
        print("first clip of the process == same clip later:", np.array_equal(first, native[0][0]), flush=True)
    guide = Guide(vox.tts_model)

    def synth(it, setting, record=False):
        job = make_job(vox.tts_model, sb.ref_for(it["id"])[1], it, setting, heads, args.dilate)
        job["record"] = record
        return np.asarray(guide.generate(vox, job, **call(it))), job

    if args.parity:
        ok = True
        for it, (a, a2, a3) in zip(chosen, native):
            b, job = synth(it, sb.SETTINGS["base"])
            control = np.array_equal(a, a2) and np.array_equal(a, a3)
            same = np.array_equal(a, b)
            ok &= control and same
            print(f"parity {it['id']} native==native {control} hook==native {same} samples {len(a)} {len(b)} "
                  f"steps {len(job['trace'])}", flush=True)
        if not ok:
            raise SystemExit("PARITY FAIL")
        print("PARITY OK", flush=True)
        return

    args.out.mkdir(parents=True, exist_ok=True)
    done = sb.done_rows(args.out)
    synth(items[0], sb.SETTINGS[args.settings[-1]])  # untimed warm-up
    sr = vox.tts_model.sample_rate
    for k, it in enumerate(items):
        for name in args.settings:
            system = f"{args.model}_{name}{args.suffix}"
            if (system, it["id"]) in done:
                continue
            torch.cuda.synchronize()
            start = time.perf_counter()
            audio, job = synth(it, sb.SETTINGS[name], record=args.record is not None)
            torch.cuda.synchronize()
            gen_s = time.perf_counter() - start
            (args.out / system).mkdir(exist_ok=True)
            sf.write(args.out / system / f"{it['id']}.wav", audio, sr)
            lo, hi = job["window"][0] - args.dilate, job["window"][1] + args.dilate
            steps = [t for t, on in enumerate(job["guided"]) if on]  # patches, 6.25/s
            sb.append_jsonl(args.out / "windows.jsonl", {
                "id": it["id"], "system": system,
                "in_window": round(sum(lo <= p < hi for p in job["trace"]) / max(len(job["trace"]), 1), 4),
                "lo": steps[0] if steps else None, "hi": steps[-1] + 1 if steps else None})
            if args.record:
                args.record.mkdir(parents=True, exist_ok=True)
                torch.save({k2: job[k2] for k2 in ("rows", "target", "tag", "window")},
                           args.record / f"{system}_{it['id']}.pt")
            sb.append_jsonl(args.out / "timing.jsonl", {"id": it["id"], "system": system, "type": it["type"],
                                                       "gen_s": round(gen_s, 3), "out_s": round(len(audio) / sr, 2)})
        print(f"[{args.model} {k + 1}/{len(items)}] {it['id']}", flush=True)


if __name__ == "__main__":
    main()
