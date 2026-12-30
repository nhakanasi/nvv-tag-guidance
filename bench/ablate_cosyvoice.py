"""Ablations on CosyVoice 2 (appendix table; bench/eval_protocol.md, Section 3): one change at a time, seed 0.

Same code path, seed and voices as run_cosyvoice.py:

  window      p2e2 (ours, both methods; run it with run_cosyvoice.py), p2e2_d0 and p2e2_d2 (margin 0 and 2 text
              tokens), p2e2_layers (the read position from all layers), p2e2_dur (a duration window at the voice
              prompt's speaking rate), p2e2_global (every step)
  presence    p2_sim (the similar tag as the counterfactual), pn2 (the sign flipped, lambda = -2)
  excitation  e2_prev (the bias on the word before the tag, or after it when the tag opens the sentence), en2 (the
              sign flipped, b = -2)

Writes <out>/cosyvoice_<system>/<id>.wav, timing and window rows. Resumes a stopped run.

    python -m bench.ablate_cosyvoice --out out [--systems p2e2_dur pn2 ...]
"""
import argparse
import re
import time
from pathlib import Path

from bench import run_cosyvoice
from bench import superbench as sb
from bench.window.sweep_cosyvoice import duration_gate

# name -> (setting, change)
SYSTEMS = {"p2e2_d0": ("p2e2", ("dilate", 0)), "p2e2_d2": ("p2e2", ("dilate", 2)),
           "p2e2_layers": ("p2e2", ("layers", "all")), "p2e2_dur": ("p2e2", ("gate", "dur")),
           "p2e2_global": ("p2e2", ("gate", "global")), "p2_sim": ("p2_sim", None), "pn2": ("pn2", None),
           "e2_prev": ("e2", ("word", "prev")), "en2": ("en2", None)}
WORD = re.compile(r"\w[\w']*")


def previous_word(hf_tok, text, tag):
    """Target text tokens of the word before the tag (after it when the tag opens the sentence)."""
    s = text.find(tag)
    before = list(WORD.finditer(text, 0, s))
    word = before[-1] if before else WORD.search(text, s + len(tag))
    offsets = hf_tok(text, return_offsets_mapping=True).offset_mapping
    return [i for i, (x, y) in enumerate(offsets) if y > x and y > word.start() and x < word.end()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--systems", nargs="+", default=list(SYSTEMS), choices=list(SYSTEMS))
    ap.add_argument("--per_type", type=int, default=0, help="first N items of each type (0: all)")
    ap.add_argument("--seed", type=int, default=sb.CONFIG["seed"])
    run_cosyvoice.add_args(ap)
    args = ap.parse_args()

    import soundfile as sf
    import torch

    items = sb.items("cosyvoice", per_type=args.per_type)
    done = sb.done_rows(args.out)
    cosy = run_cosyvoice.Cosy(args)
    n_layers = cosy.lm.llm.model.config.num_hidden_layers
    for name in args.systems:
        setting, change = SYSTEMS[name]
        kind, value = change or (None, None)
        system = f"cosyvoice_{name}"
        (args.out / system).mkdir(parents=True, exist_ok=True)
        for k, it in enumerate(items):
            if (system, it["id"]) in done:
                continue
            job = cosy.job(it, sb.SETTINGS[setting])
            if kind == "dilate":
                job["dilate"] = value
            elif kind == "layers":
                job["layers"] = list(range(n_layers))
            elif kind == "gate":
                job["gate"] = duration_gate(it, sf) if value == "dur" else (lambda pos: True)
            elif kind == "word":  # the window is already set from the tag's place; only the excited keys move
                job["tag"] = previous_word(cosy.hf_tok, it["text"], it["tag"])
            torch.manual_seed(args.seed)
            torch.cuda.synchronize()
            start = time.perf_counter()
            audio = cosy.synth(it, job).numpy()
            torch.cuda.synchronize()
            gen_s = time.perf_counter() - start
            sf.write(args.out / system / f"{it['id']}.wav", audio, cosy.sample_rate)
            sb.append_jsonl(args.out / "windows.jsonl",
                            {"id": it["id"], "system": system, "in_window": round(job.get("in_window", 0.0), 4)})
            sb.append_jsonl(args.out / "timing.jsonl", {"id": it["id"], "system": system, "type": it["type"],
                                                       "gen_s": round(gen_s, 3),
                                                       "out_s": round(len(audio) / cosy.sample_rate, 2)})
            print(f"[{name} {k + 1}/{len(items)}] {it['id']}", flush=True)


if __name__ == "__main__":
    main()
