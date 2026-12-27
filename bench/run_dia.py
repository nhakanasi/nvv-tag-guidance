"""Dia-1.6B on NVV-SuperBench with and without tag-local guidance.

Writes <out>/dia_<setting>/<id>.wav, <out>/timing.jsonl and <out>/windows.jsonl. Resumes a stopped run. The paths come
from DIA_REPO, DIA_CKPT and DIA_DAC_CKPT (bench/run_baseline.py).

    python -m bench.run_dia --out out [--settings base p2 e2 p2e2] [--reported] [--lang en_dev]
    python -m bench.run_dia --parity 3    # `base` against the unmodified model, same seed
"""
import argparse
import os
import time
from pathlib import Path

from bench import superbench as sb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path)
    ap.add_argument("--settings", nargs="+", default=["base", "p2", "e2", "p2e2"], choices=list(sb.SETTINGS))
    ap.add_argument("--heads", nargs="+", default=sb.CONFIG["dia"]["heads"], help="alignment heads as layer.head (chosen on en_dev)")
    ap.add_argument("--dilate", type=int, default=sb.CONFIG["dia"]["dilate"], help="bytes added on each side of the window")
    ap.add_argument("--closing", default="", help="text after the sentence, e.g. ' [S1]' (give --suffix with it)")
    ap.add_argument("--guidance_scale", type=float, default=None, help="Dia's own CFG (default 3); needs --suffix")
    ap.add_argument("--suffix", default="", help="appended to the system names")
    ap.add_argument("--ref_codes", type=Path, help="the encoded reference voices: written if missing, else reused "
                    "(Dia's reference encoder is not repeatable on the GPU)")
    ap.add_argument("--per_type", type=int, default=0)
    ap.add_argument("--seed", type=int, default=sb.CONFIG["seed"])
    ap.add_argument("--lang", default="en", choices=sb.LANGS)
    ap.add_argument("--reported", action="store_true", help="skip the types left out of the reported results")
    ap.add_argument("--checkpoint", default=os.environ.get("DIA_CKPT") or sb.CONFIG["dia"]["checkpoint"])
    ap.add_argument("--record", type=Path, help="also save every head's attention over the text here (.pt)")
    ap.add_argument("--parity", type=int, default=0, help="only compare `base` with the unmodified model on N items")
    args = ap.parse_args()
    if not args.parity and args.out is None:
        ap.error("--out is required")
    if (args.closing or args.guidance_scale is not None) and not args.suffix:
        ap.error("--closing and --guidance_scale need --suffix, or the clips would pass for native ones")

    import numpy as np
    import soundfile as sf
    import torch

    from bench.run_baseline import Dia, seed_all
    from tagguide.dia import Guide, make_job

    heads = [tuple(int(x) for x in h.split(".")) for h in args.heads]
    items = sb.items("dia", lang=args.lang, per_type=args.per_type)
    if args.reported:
        items = [it for it in items if it["id"] not in sb.excluded_ids("dia")]
    if args.parity:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.benchmark = False
    dia = Dia(args.checkpoint, args.guidance_scale)
    load, codes = dia.model.load_audio, {}
    if args.ref_codes and args.ref_codes.exists():
        codes = {k: v.to(dia.model.device) for k, v in torch.load(args.ref_codes, weights_only=True).items()}

    def load_once(path):
        name = Path(path).stem
        if name not in codes:
            codes[name] = load(path)
        return codes[name]

    dia.model.load_audio = load_once
    if args.ref_codes and not args.ref_codes.exists():
        for name in ("male", "female"):
            load_once(str(sb.REFS / f"{name}.wav"))
        torch.save({k: v.cpu() for k, v in codes.items()}, args.ref_codes)
    step = max(1, len(items) // max(args.parity, 1))
    chosen = items[::step][:args.parity]
    if chosen:  # as before a run: one clip thrown away (the first clip of a process may differ, reported below)
        first = np.asarray(dia(chosen[0], args.seed)[0])
    # before any hook exists; twice, as a control: the test means nothing if the model does not repeat itself
    native = [[np.asarray(dia(it, args.seed)[0]) for _ in range(2)] for it in chosen]
    if chosen:
        print("first clip of the process == same clip later:", np.array_equal(first, native[0][0]), flush=True)
    guide = Guide(dia.model)

    def synth(it, setting, record=False):
        ref_wav, ref_text = sb.ref_for(it["id"])
        job = make_job(ref_text, it, setting, heads, args.dilate, args.closing)
        job["record"] = record
        seed_all(args.seed)
        return np.asarray(guide.generate(job, str(ref_wav), **dia.options)), job

    if args.parity:
        ok = True
        for it, (a, a2) in zip(chosen, native):
            b, job = synth(it, sb.SETTINGS["base"])
            control, same = np.array_equal(a, a2), np.array_equal(a, b)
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
    for k, it in enumerate(items):
        for name in args.settings:
            system = f"dia_{name}{args.suffix}"
            if (system, it["id"]) in done:
                continue
            torch.cuda.synchronize()
            start = time.perf_counter()
            audio, job = synth(it, sb.SETTINGS[name], record=args.record is not None)
            torch.cuda.synchronize()
            gen_s = time.perf_counter() - start
            (args.out / system).mkdir(exist_ok=True)
            sf.write(args.out / system / f"{it['id']}.wav", audio, dia.sample_rate)
            lo, hi = job["window"][0] - args.dilate, job["window"][1] + args.dilate
            steps = [t for t, (_, on) in enumerate(job["trace"]) if on]  # decoding steps, about 86/s
            sb.append_jsonl(args.out / "windows.jsonl", {
                "id": it["id"], "system": system,
                "in_window": round(sum(lo <= p < hi for p, _ in job["trace"]) / max(len(job["trace"]), 1), 4),
                "lo": steps[0] if steps else None, "hi": steps[-1] + 1 if steps else None})
            if args.record:
                args.record.mkdir(parents=True, exist_ok=True)
                torch.save({k2: job[k2] for k2 in ("rows", "text", "target", "tag", "window")},
                           args.record / f"{system}_{it['id']}.pt")
            sb.append_jsonl(args.out / "timing.jsonl", {"id": it["id"], "system": system, "type": it["type"],
                                                       "gen_s": round(gen_s, 3),
                                                       "out_s": round(len(audio) / dia.sample_rate, 2)})
        print(f"[dia {k + 1}/{len(items)}] {it['id']}", flush=True)


if __name__ == "__main__":
    main()
