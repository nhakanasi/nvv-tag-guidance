"""Where the methods act, OmniVoice: the window's margin, a global window, and the window's source.

Same code path, seed and voice as run_omnivoice.py, and the same first 8 steps; each system changes only the frames
presence guidance (p2, l1 = 2) or excitation (e2, b = 2) act on:

  <m>_d0, <m>_d015, <m>_d06   the duration window with margin delta = 0, 0.15 and 0.6 s (main runs: 0.3 s)
  <m>_global                  every frame
  <m>_lcg                     LCG's attention mask (bench/guidance/lcg_omnivoice.py) in place of the duration window,
                              read at each step from the conditional row's own attention

for m in p2 and e2, plus base, p2 and e2 as in the main runs and base_s1 (seed 1, how much a new seed changes).
Every system saves its audio tokens, the main window (0.3 s) and the window it used to
<out>/tokens/omnivoice_<system>.npz, for bench.window.locality. A system whose clips are already in <out> (base, p2,
e2, p2_global, p2_lcg, base_s1) is re-synthesized for its tokens only, and each clip is checked to be the one on disk.

    python -m bench.window.sweep_omnivoice --out out [--systems e2_d0 e2_global ...]
"""
import argparse
import time
from pathlib import Path

from bench import run_omnivoice
from bench import superbench as sb
from bench.excite.attn_omnivoice import same_audio

MAIN = sb.CONFIG["omnivoice"]["dilate_s"]
# name -> (setting, window: a margin in seconds, "global" or "lcg", seed)
SYSTEMS = {"base": ("base", MAIN, 0), "base_s1": ("base", MAIN, 1), "p2": ("p2", MAIN, 0), "e2": ("e2", MAIN, 0)}
for _m in ("p2", "e2"):
    SYSTEMS.update({f"{_m}_d0": (_m, 0.0, 0), f"{_m}_d015": (_m, 0.15, 0), f"{_m}_d06": (_m, 0.6, 0),
                    f"{_m}_global": (_m, "global", 0), f"{_m}_lcg": (_m, "lcg", 0)})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--systems", nargs="+", default=list(SYSTEMS), choices=list(SYSTEMS))
    ap.add_argument("--per_type", type=int, default=0, help="first N items of each type (0: all)")
    run_omnivoice.add_args(ap)
    args = ap.parse_args()

    import numpy as np
    import soundfile as sf
    import torch

    from bench.guidance.lcg_omnivoice import LCG

    items = sb.items("omnivoice", per_type=args.per_type)
    model, guide = run_omnivoice.load(args)
    voices = run_omnivoice.Voices(model)
    lcg = LCG(model, guide, torch) if any(SYSTEMS[s][1] == "lcg" for s in args.systems) else None
    duration_window = guide.window
    own = guide.step_window, guide.step_excite_window
    state = {}

    def window(task, text):
        """The window the system uses; also records the main one, the reference region for locality."""
        guide.dilate_s = MAIN
        state["main"] = duration_window(task, text)
        kind = state["kind"]
        if kind == "global":
            state["used"] = torch.ones_like(state["main"])
        elif kind == "lcg":
            state["used"] = state["main"]  # placeholder: the steps use LCG's mask (step_window overrides)
        else:
            guide.dilate_s = kind
            state["used"] = duration_window(task, text)
        guide.dilate_s = MAIN
        return state["used"]

    guide.window = window
    (args.out / "tokens").mkdir(parents=True, exist_ok=True)
    done = sb.done_rows(args.out)
    for name in args.systems:
        setting, state["kind"], seed = SYSTEMS[name]
        guide.setting = sb.SETTINGS[setting]
        guide.step_window, guide.step_excite_window = (lcg.window, lcg.excite_window) if state["kind"] == "lcg" \
            else own
        system = f"omnivoice_{name}"
        (args.out / system).mkdir(exist_ok=True)
        saved, n_same = {}, 0
        for k, it in enumerate(items):
            torch.manual_seed(seed)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            audio = model.generate(text=it["text"], language="en", voice_clone_prompt=voices(it["id"]))[0]
            torch.cuda.synchronize()
            gen_s = time.perf_counter() - t0
            wav = args.out / system / f"{it['id']}.wav"
            if (system, it["id"]) in done:
                same = same_audio(audio, wav, torch, sf)
                n_same += same
            else:
                same = True
                audio = torch.as_tensor(audio).squeeze().float().cpu().numpy()
                sf.write(wav, audio, model.sampling_rate)
                sb.append_jsonl(args.out / "timing.jsonl", {"id": it["id"], "system": system, "type": it["type"],
                                                           "gen_s": round(gen_s, 3),
                                                           "out_s": round(len(audio) / model.sampling_rate, 2)})
            saved[f"{it['id']}/tokens"] = guide.last["tokens"].short().cpu().numpy()
            saved[f"{it['id']}/main"] = state["main"].cpu().numpy()
            saved[f"{it['id']}/used"] = state["used"].cpu().numpy()
            saved[f"{it['id']}/same"] = np.array(same)
            print(f"[{name} {k + 1}/{len(items)}] {it['id']} same_audio={same}", flush=True)
        np.savez_compressed(args.out / "tokens" / f"{system}.npz", **saved)
        print(f"{system}: {n_same} clips on disk reproduced", flush=True)


if __name__ == "__main__":
    main()
