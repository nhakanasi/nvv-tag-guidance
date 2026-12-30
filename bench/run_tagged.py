"""Chatterbox Turbo and Ming-3.0-tts-0.5B on NVV-SuperBench with and without the tag-local methods.

    python -m bench.run_tagged --model ming --check heads.json        # en_dev only: parity, then the alignment heads
    python -m bench.run_tagged --model ming --heads_file heads.json --out out --settings base p2 e2 p2e2 --shard 0 5
    python -m bench.run_tagged --model ming --heads_file heads.json --out out --settings base --cfg_value 4 --suffix _cfg4

--check compares `base` with the unmodified model (same seed; the audio must match) and picks the five heads whose
attention peak over the text follows time best on the worst dev clip, the rule of bench/voxcpm_heads.py. A run writes
<out>/<model>_<setting>/<id>.wav, <out>/timing.jsonl and <out>/windows.jsonl, and resumes. Checkouts and checkpoints:
CHATTERBOX_REPO, CHATTERBOX_CKPT, MING_REPO, MING_CKPT. Both models clone the fixed reference voice of the item.
"""
import argparse
import json
import sys
import time
from pathlib import Path

from bench import superbench as sb


class Chatterbox:
    """Default sampling. The voice comes from the clip alone: the model takes no transcript."""

    def __init__(self, cfg_value=None):
        assert cfg_value is None, "Chatterbox Turbo has no CFG"
        sys.path.insert(0, str(Path(sb.env_path("CHATTERBOX_REPO")) / "src"))
        from chatterbox import tts_turbo

        from tagguide import chatterbox

        self.lib, self.clean = chatterbox, tts_turbo.punc_norm
        self.tts = tts_turbo.ChatterboxTurboTTS.from_local(sb.env_path("CHATTERBOX_CKPT"), "cuda")
        self.sample_rate, self.voices, self.guide = self.tts.sr, {}, None

    def voice(self, it):
        ref = str(sb.ref_for(it["id"])[0])
        if ref not in self.voices:  # read once, so that every setting starts from the same voice
            self.tts.prepare_conditionals(ref, exaggeration=0.0)
            self.voices[ref] = self.tts.conds
        self.tts.conds = self.voices[ref]

    def native(self, it):
        return self.tts.generate(it["text"])

    def job(self, it, setting, heads, dilate):
        return self.lib.make_job(self.tts.tokenizer, self.clean, it, setting, heads, dilate)

    def guided(self, it, job):
        return self.guide.generate(job)


class Ming:
    """Zero-shot cloning as in its README (clip, transcript, speaker embedding), English. The text goes in raw and whole,
    as in its published benchmarks: its default splits a sentence at punctuation, and the tag's window with it."""

    def __init__(self, cfg_value=None):
        sys.path.insert(0, sb.env_path("MING_REPO"))
        from loguru import logger
        from ming_tts import MingTTS

        from bench.run_baseline import seed_all
        from tagguide import ming

        logger.remove()
        self.lib, self.seed_all, self.voices, self.guide = ming, seed_all, set(), None
        self.tts = MingTTS(sb.env_path("MING_CKPT"), text_normalization=False)
        self.sample_rate, self.options = self.tts.sample_rate, {} if cfg_value is None else {"cfg": cfg_value}

    def call(self, it):
        ref_wav, ref_text = sb.ref_for(it["id"])
        return dict(task="TTS", language_id="English", prompt_wav_path=str(ref_wav), prompt_text=ref_text,
                    use_spk_emb=True, **self.options)

    def voice(self, it):
        ref = str(sb.ref_for(it["id"])[0])
        if ref not in self.voices:  # the prompt encoder samples: one fixed draw per voice, in every process
            self.seed_all(0)
            self.tts.prepare_prompt(ref, True)
            self.voices.add(ref)

    def native(self, it):
        return self.tts.synthesize(text=it["text"], raw_text=True, **self.call(it))

    def job(self, it, setting, heads, dilate):
        return self.lib.make_job(self.tts.model.tokenizer, it, setting, heads, dilate)

    def guided(self, it, job):
        return self.guide.generate(job, **self.call(it))


MODELS = {"chatterbox": Chatterbox, "ming": Ming}


def check(args, model, seed_all):
    import numpy as np
    import torch
    import torch.nn.functional as F

    items = sb.items(args.model, lang="en_dev", per_type=args.per_type or 2)

    def native(it):
        model.voice(it)
        seed_all(args.seed)
        return np.asarray(model.native(it).squeeze().cpu())

    native(items[0])  # the first clip of a process may differ
    chosen = items[:: max(1, len(items) // 4)][:4]
    plain = [(native(it), native(it)) for it in chosen]
    model.guide = model.lib.Guide(model.tts if hasattr(model, "tts") else model)
    ok, clips = True, []
    for it in items:
        job = model.job(it, sb.SETTINGS["base"], [(0, 0)], 1)
        job["record"] = True
        model.voice(it)
        seed_all(args.seed)
        audio = np.asarray(model.guided(it, job).squeeze().cpu())
        clips.append(job["rows"].float())
        if it in chosen:
            a, b = plain[chosen.index(it)]
            same, again = np.array_equal(a, audio), np.array_equal(a, b)
            diff = float(np.abs(a - audio).max()) if a.shape == audio.shape else None
            ok &= same
            print(f"parity {it['id']} {it['tag']} native==native {again} hook==native {same} max difference {diff} "
                  f"seconds {len(audio) / model.sample_rate:.2f}", flush=True)
        print("recorded", it["id"], tuple(clips[-1].shape), "tag", job["tag"], "window", job["window"], flush=True)
    print("PARITY", "OK" if ok else "FAIL")

    def rank(p):  # average ranks
        _, inv, n = np.unique(p, return_inverse=True, return_counts=True)
        return (np.cumsum(n) - (n - 1) / 2)[inv]

    def rho(m):  # m [steps, tokens]
        p = F.avg_pool1d(m[:, None], 3, 1, 1)[:, 0].argmax(-1).numpy()
        return float(np.corrcoef(rank(p), np.arange(len(p)))[0, 1]) if p.std() else 0.0

    _, L, H, _ = clips[0].shape
    R = np.array([[[rho(x[:, i, h]) for h in range(H)] for i in range(L)] for x in clips])
    order = [(int(k // H), int(k % H)) for k in np.argsort(-R.min(0).ravel())]
    print(f"{len(clips)} clips\n| head | mean | worst |\n|---|---|---|")
    for i, h in order[:12]:
        print(f"| {i}.{h} | {R[:, i, h].mean():.3f} | {R[:, i, h].min():.3f} |")
    r = [rho(torch.stack([x[:, i, h] for i, h in order[:5]]).mean(0)) for x in clips]
    heads = [f"{i}.{h}" for i, h in order[:5]]
    print("HEADS", *heads, "mean", round(sum(r) / len(r), 3), "worst", round(min(r), 3))
    args.check.write_text(json.dumps({"heads": heads, "mean": round(sum(r) / len(r), 3), "worst": round(min(r), 3),
                                      "clips": len(clips), "parity": ok}) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--check", type=Path, help="only the dev checks; write the heads here")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--settings", nargs="+", default=["base", "p2", "e2", "p2e2"], choices=list(sb.SETTINGS))
    ap.add_argument("--heads_file", type=Path, help="default: the config's heads")
    ap.add_argument("--dilate", type=int, default=1)
    ap.add_argument("--hold", action="store_true", help="no stopping in the window while text is left after it")
    ap.add_argument("--cfg_value", type=float, default=None, help="Ming's own CFG (default 2); needs --suffix")
    ap.add_argument("--suffix", default="", help="appended to the system names")
    ap.add_argument("--per_type", type=int, default=0)
    ap.add_argument("--seed", type=int, default=sb.CONFIG["seed"])
    ap.add_argument("--lang", default="en", choices=sb.LANGS)
    ap.add_argument("--shard", type=int, nargs=2, metavar=("K", "N"), default=(0, 1))
    args = ap.parse_args()
    if not args.check and args.out is None:
        ap.error("--out is required")
    if args.cfg_value is not None and not args.suffix:
        ap.error("--cfg_value needs --suffix, or the clips would pass for the default scale's")

    items, done = [], set()
    if not args.check:
        items = sb.items(args.model, lang=args.lang, per_type=args.per_type)
        if not args.lang.endswith("_dev"):
            items = [it for it in items if it["id"] not in sb.excluded_ids(args.model)]
        items = items[args.shard[0]::args.shard[1]]
        args.out.mkdir(parents=True, exist_ok=True)
        done = sb.done_rows(args.out)
        names = {s: f"{args.model}_{s}{args.suffix}" for s in args.settings}
        todo = sum((n, it["id"]) not in done for it in items for n in names.values())
        print(f"{todo} clips to do", flush=True)
        if not todo:
            return

    import soundfile as sf
    import torch

    from bench.run_baseline import seed_all

    model = MODELS[args.model](args.cfg_value)
    if args.check:
        return check(args, model, seed_all)
    heads = json.loads(args.heads_file.read_text())["heads"] if args.heads_file else sb.CONFIG[args.model]["heads"]
    heads = [tuple(map(int, h.split("."))) for h in heads]
    model.guide = model.lib.Guide(model.tts)

    def synth(it, name):
        job = model.job(it, sb.SETTINGS[name], heads, args.dilate)
        job["hold"] = args.hold
        model.voice(it)
        seed_all(args.seed)
        return model.guided(it, job).squeeze().float().cpu().numpy(), job

    synth(items[0], args.settings[-1])  # untimed warm-up
    for k, it in enumerate(items):
        for name in args.settings:
            system = names[name]
            if (system, it["id"]) in done:
                continue
            torch.cuda.synchronize()
            start = time.perf_counter()
            audio, job = synth(it, name)
            torch.cuda.synchronize()
            gen_s = time.perf_counter() - start
            (args.out / system).mkdir(exist_ok=True)
            sf.write(args.out / system / f"{it['id']}.wav", audio, model.sample_rate)
            lo, hi = job["window"][0] - args.dilate, job["window"][1] + args.dilate
            steps = [t for t, on in enumerate(job["guided"][:job["steps"]]) if on]
            sb.append_jsonl(args.out / "windows.jsonl", {
                "id": it["id"], "system": system,
                "in_window": round(sum(lo <= p < hi for p in job["trace"]) / max(len(job["trace"]), 1), 4),
                "lo": steps[0] if steps else None, "hi": steps[-1] + 1 if steps else None,
                "steps": job["steps"], "stopped": job["stopped"], "text_left": job["text_left"]})
            sb.append_jsonl(args.out / "timing.jsonl", {"id": it["id"], "system": system, "type": it["type"],
                                                       "gen_s": round(gen_s, 3),
                                                       "out_s": round(len(audio) / model.sample_rate, 2)})
        print(f"[{args.model} {k + 1}/{len(items)}] {it['id']}", flush=True)


if __name__ == "__main__":
    main()
