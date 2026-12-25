"""Ablations on OmniVoice (paper Table "Ablations"; bench/eval_protocol.md, Section 3): one change at a time.

Same code path, voices, margin and first 8 steps as run_omnivoice.py; every system runs on the reported types only.

  presence     p2 (ours: the tag removed), p2_sim (the similar tag in its place), p2_rand (another tag of the
               inventory, drawn per item with a fixed seed, neither the target nor its similar tag), p2_empty (an
               empty target text; the voice prompt and its transcript stay), p2_all (all 32 steps)
  excitation   e2 (ours), e2_prev and e2_first (the bias on the word before the tag, on the first word), e2_late
               (steps 9-32), e2_from24 (steps 25-32)
  window       p2e2 (ours, both methods), p2e2_global (every frame), p2e2_lcg (P-LCG's attention mask, read at each
               step from an unbiased pass and used by both methods)
  sensitivity  p1, p4, e1, e4, p2e2_d0, p2e2_d06 (margin 0 and 0.6 s)
  references   base, and base_s1: base with the next seed, the scale of the "Out" column

Seed s goes to its own folder (as the main runs), where base_s1 is seed s + 1. Tokens and windows are saved to
<out>/tokens/omnivoice_<system>.npz for bench.window.locality ("Out"). A system whose clips are already in <out> is
re-synthesized for its tokens only and each clip is checked to be the one on disk. A system with a token file is
skipped, so a stopped run resumes at the system it stopped in.

    python -m bench.ablate_omnivoice --out out_s1 --seed 1 [--systems p2_empty p2e2_global ...]
"""
import argparse
import random
import time
from pathlib import Path

from bench import run_omnivoice
from bench import superbench as sb
from bench.excite.attn_omnivoice import same_audio
from bench.excite.control_omnivoice import word_positions

MAIN = sb.CONFIG["omnivoice"]["dilate_s"]
# name -> (setting, changes); keys of the changes: text (counterfactual), word (excited), contrast / excite (steps
# [start, end)), window (a margin in seconds, "global" or "lcg"), seed (added to --seed)
SYSTEMS = {
    "base": ("base", {}), "base_s1": ("base", {"seed": 1}),
    "p2": ("p2", {}), "p2_sim": ("p2_sim", {}), "p2_rand": ("p2", {"text": "random"}),
    "p2_empty": ("p2", {"text": "empty"}), "p2_all": ("p2", {"contrast": (0, 32)}),
    "e2": ("e2", {}), "e2_prev": ("e2", {"word": "prev"}), "e2_first": ("e2", {"word": "first"}),
    "e2_late": ("e2", {"excite": (8, 32)}), "e2_from24": ("e2", {"excite": (24, 32)}),
    "p2e2": ("p2e2", {}), "p2e2_global": ("p2e2", {"window": "global"}),
    "p1": ("p1", {}), "p4": ("p4", {}), "e1": ("e1", {}), "e4": ("e4", {}),
    "p2e2_d0": ("p2e2", {"window": 0.0}), "p2e2_d06": ("p2e2", {"window": 0.6}),
    "p2e2_lcg": ("p2e2", {"window": "lcg"}),  # last: it leaves its attention probe on the model
}
SENSITIVITY = ["p1", "p4", "e1", "e4", "p2e2_d0", "p2e2_d06"]


def random_tag(item):
    """The random counterfactual's tag: not the target, its similar tag, or one the model has not learned to voice."""
    cfg = sb.CONFIG["omnivoice"]
    drop = {item["tag"], cfg["confuser"][item["tag"]]} | {cfg["tags"][t] for t in cfg["report_exclude"]}
    return random.Random(f"random-tag/{item['id']}").choice(sorted(set(cfg["tags"].values()) - drop))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--systems", nargs="+", default=[s for s in SYSTEMS if s not in SENSITIVITY],
                    choices=list(SYSTEMS))
    ap.add_argument("--per_type", type=int, default=0, help="first N items of each type (0: all)")
    run_omnivoice.add_args(ap)
    args = ap.parse_args()
    args.systems.sort(key=list(SYSTEMS).index)

    import numpy as np
    import soundfile as sf
    import torch

    tok_dir = args.out / "tokens"
    tok_dir.mkdir(parents=True, exist_ok=True)
    todo = [s for s in args.systems if not (tok_dir / f"omnivoice_{s}.npz").exists()]
    if not todo:
        print("nothing to do")
        return
    drop = sb.excluded_ids("omnivoice")
    items = [it for it in sb.items("omnivoice", per_type=args.per_type) if it["id"] not in drop]
    model, guide = run_omnivoice.load(args)
    voices = run_omnivoice.Voices(model)
    duration_window, tag_positions = guide.window, guide.tag_token_positions
    own_steps = guide.step_window, guide.step_excite_window
    state = {}

    def window(task, text):
        """The window the system uses; also records the main one, the reference region for "Out"."""
        kind = state["window"]
        guide.dilate_s = MAIN
        state["main"] = duration_window(task, text)
        if kind == "global":
            return torch.ones_like(state["main"])
        if kind in (None, "lcg"):  # lcg: a placeholder, the steps use the attention mask
            return state["main"]
        guide.dilate_s = kind
        try:
            return duration_window(task, text)
        finally:
            guide.dilate_s = MAIN

    def positions(task, text, cond_len, grouped=False):
        if state["word"] is None:
            return tag_positions(task, text, cond_len, grouped)
        group, _ = word_positions(guide, task, text, cond_len, state["word"])
        return [group] if grouped else group

    guide.window, guide.tag_token_positions = window, positions
    done, lcg = sb.done_rows(args.out), None
    for name in todo:
        setting, change = SYSTEMS[name]
        guide.setting = sb.SETTINGS[setting]
        guide.contrast_steps, guide.excite_steps = change.get("contrast"), change.get("excite")
        state["window"], state["word"] = change.get("window"), change.get("word")
        guide.step_window, guide.step_excite_window = own_steps
        if state["window"] == "lcg":
            if lcg is None:
                from bench.guidance.lcg_omnivoice import LCG

                lcg = LCG(model, guide, torch)

            def excite_window(step, win):
                state["mask"] = lcg.excite_window(step, win)
                return state["mask"]

            guide.step_excite_window = excite_window
            guide.step_window = lambda step, w: state["mask"].view(1, 1, -1, 1).float()
        system, seed = f"omnivoice_{name}", args.seed + change.get("seed", 0)
        (args.out / system).mkdir(exist_ok=True)
        saved, n_disk, n_same = {}, 0, 0
        for k, it in enumerate(items):
            kind = change.get("text")
            guide.counterfactual = None if kind is None else (lambda text: "") if kind == "empty" else \
                (lambda text, new=random_tag(it): guide.tags.span.sub(new, text))
            if lcg:
                lcg.probe.argmax = []
            prompt = voices(it["id"])  # before the seed: building a prompt may draw random numbers
            torch.manual_seed(seed)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            audio = model.generate(text=it["text"], language="en", voice_clone_prompt=prompt)[0]
            torch.cuda.synchronize()
            gen_s = time.perf_counter() - t0
            wav, same = args.out / system / f"{it['id']}.wav", True
            if (system, it["id"]) in done:
                same = bool(same_audio(audio, wav, torch, sf))
                n_disk, n_same = n_disk + 1, n_same + same
            else:
                audio = torch.as_tensor(audio).squeeze().float().cpu().numpy()
                sf.write(wav, audio, model.sampling_rate)
                sb.append_jsonl(args.out / "timing.jsonl", {"id": it["id"], "system": system, "type": it["type"],
                                                           "gen_s": round(gen_s, 3),
                                                           "out_s": round(len(audio) / model.sampling_rate, 2)})
                done.add((system, it["id"]))
            saved[f"{it['id']}/tokens"] = guide.last["tokens"].short().cpu().numpy()
            saved[f"{it['id']}/main"] = state["main"].cpu().numpy()
            saved[f"{it['id']}/used"] = guide.last["window"].cpu().numpy()
            saved[f"{it['id']}/same"] = np.array(same)
        np.savez_compressed(tok_dir / f"{system}.npz", **saved)
        print(f"[seed {args.seed}] {system}: {len(items)} items, {n_same}/{n_disk} clips on disk reproduced", flush=True)


if __name__ == "__main__":
    main()
