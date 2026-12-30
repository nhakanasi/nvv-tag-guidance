"""OmniVoice (base) on NVV-SuperBench with and without tag-local guidance.

Writes <out>/omnivoice_<setting>/<id>.wav and one row per clip to <out>/timing.jsonl. Resumes a stopped run.
Every setting of an item gets the same seed and reference voice.

    python -m bench.run_omnivoice --out out [--settings base e2] [--per_type 2] [--lang zh]
"""
import argparse
import os
import time
from pathlib import Path

from bench import superbench as sb

ARGS = [
    (("--steps",), {"type": int, "default": sb.CONFIG["omnivoice"]["steps"]}),
    (("--dilate",), {"type": float, "default": sb.CONFIG["omnivoice"]["dilate_s"]}),
    (("--ckpt",), {"default": None, "help": "OmniVoice checkpoint (default: OMNIVOICE_CKPT, else k2-fsa/OmniVoice)"}),
]


def add_args(ap):
    for flags, kw in ARGS:
        ap.add_argument(*flags, **kw)


def load(args):
    """OmniVoice with the whole-string tokenization patch and a Guide on its own tags."""
    import torch
    from omnivoice.models.omnivoice import OmniVoice

    from tagguide.omnivoice import Guide, patch_tokenization
    from tagguide.tags import TagSet

    patch_tokenization()
    ckpt = args.ckpt or os.environ.get("OMNIVOICE_CKPT", "k2-fsa/OmniVoice")
    model = OmniVoice.from_pretrained(ckpt, device_map="cuda", dtype=torch.float16)
    tags = TagSet({k.strip("[]"): v.strip("[]") for k, v in sb.CONFIG["omnivoice"]["confuser"].items()})
    return model, Guide(model, tags, args.steps, args.dilate)


class Voices:
    """Voice-clone prompts of the reference voices, made once."""

    def __init__(self, model):
        self.model, self.cache = model, {}

    def __call__(self, item_id):
        ref_wav, ref_text = sb.ref_for(item_id)
        if ref_wav not in self.cache:
            self.cache[ref_wav] = self.model.create_voice_clone_prompt(str(ref_wav), ref_text)
        return self.cache[ref_wav]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--settings", nargs="+", default=list(sb.SETTINGS), choices=list(sb.SETTINGS))
    ap.add_argument("--per_type", type=int, default=0, help="first N items of each type (0: all)")
    ap.add_argument("--seed", type=int, default=sb.CONFIG["seed"])
    ap.add_argument("--lang", default="en", choices=sb.LANGS, help="item set (not en: --out separately)")
    ap.add_argument("--suffix", default="", help="appended to system names, e.g. _k4 for a run with --steps 4")
    ap.add_argument("--reported", action="store_true", help="skip the types left out of the reported results")
    ap.add_argument("--guidance_scale", type=float, default=None,
                    help="OmniVoice's own CFG scale (default: the model's, 2); give --suffix with it, e.g. _cfg4")
    ap.add_argument("--max_vram_gb", type=float, default=0, help="cap this process's GPU memory (0: no cap)")
    add_args(ap)
    args = ap.parse_args()
    if args.guidance_scale is not None and not args.suffix:
        ap.error("--guidance_scale needs --suffix, or the clips would pass for the default scale's")
    gen = {} if args.guidance_scale is None else {"guidance_scale": args.guidance_scale}

    import soundfile as sf
    import torch

    if args.max_vram_gb:
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, args.max_vram_gb * 2**30 / total), 0)
    items = sb.items("omnivoice", lang=args.lang, per_type=args.per_type)
    if args.reported:
        items = [it for it in items if it["id"] not in sb.excluded_ids("omnivoice")]
    args.out.mkdir(parents=True, exist_ok=True)
    done = sb.done_rows(args.out)
    model, guide = load(args)
    voices = Voices(model)
    for k, it in enumerate(items):
        prompt = voices(it["id"])
        if k == 0:  # untimed warm-up of every shape
            for name in args.settings:
                guide.setting = sb.SETTINGS[name]
                model.generate(text=it["text"], language=sb.speech_lang(args.lang), voice_clone_prompt=prompt, **gen)
        for name in args.settings:
            system = f"omnivoice_{name}{args.suffix}"
            if (system, it["id"]) in done:
                continue
            (args.out / system).mkdir(exist_ok=True)
            guide.setting, guide.last = sb.SETTINGS[name], None
            torch.manual_seed(args.seed)
            torch.cuda.synchronize()
            start = time.perf_counter()
            audio = model.generate(text=it["text"], language=sb.speech_lang(args.lang), voice_clone_prompt=prompt,
                                   **gen)[0]
            torch.cuda.synchronize()
            gen_s = time.perf_counter() - start
            audio = torch.as_tensor(audio).squeeze().float().cpu().numpy()
            sf.write(args.out / system / f"{it['id']}.wav", audio, model.sampling_rate)
            if guide.last is not None:  # the window, in frames (25/s) of the generated length T
                frames = guide.last["window"].nonzero().squeeze(-1).tolist()
                sb.append_jsonl(args.out / "windows.jsonl", {"id": it["id"], "system": system,
                                                            "lo": frames[0], "hi": frames[-1] + 1,
                                                            "T": len(guide.last["window"])})
            sb.append_jsonl(args.out / "timing.jsonl", {"id": it["id"], "system": system, "type": it["type"],
                                                       "gen_s": round(gen_s, 3),
                                                       "out_s": round(len(audio) / model.sampling_rate, 2)})
        print(f"[omnivoice {k + 1}/{len(items)}] {it['id']}", flush=True)


if __name__ == "__main__":
    main()
