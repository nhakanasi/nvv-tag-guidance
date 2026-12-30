"""Other TTS models, unguided, on NVV-SuperBench: rows for the results table, not our method.

Each model synthesizes the items of the types it has a tag for (configs/superbench.yaml: voxcpm, voxcpmft, drama),
cloning the same fixed reference voice per item as OmniVoice and CosyVoice 2 (sb.ref_for), with one seed per clip.
Writes <out>/<model>_base/<id>.wav and <out>/timing.jsonl, and resumes a stopped run, like bench/run_cosyvoice.py,
so bench.score, bench.majority and bench.quality take the folders as they are.

  voxcpm, voxcpmft  VoxCPM2 through the `voxcpm` package (in-process; prompt audio + transcript, and the same clip
                    as the timbre reference: the package's highest-fidelity cloning).
  dia               Dia-1.6B (the nari-labs/dia package, or a checkout at DIA_REPO), in-process: one [S1] turn of the
                    reference transcript followed by the item, the reference clip as audio prompt; Dia's generate
                    returns only the audio after the prompt. Its default sampling (cfg 3, temperature 1.2, top-p 0.95,
                    top-k 45). --guidance_scale overrides the 3 (the stronger-CFG rows).
  drama             Fish Audio Drama 3 through a running fish-speech API server (tools/api_server.py; --server),
                    the reference voice sent inline with each request.
  cosyvoice3        CosyVoice 3, and any model behind an OpenAI-style speech endpoint with --backend speech_api:
                    see bench/backends/.

    python -m bench.run_baseline --model voxcpm --out out [--per_type 2] [--seed 0]
    python -m bench.run_baseline --model dia --out out --reported --guidance_scale 6 --suffix _cfg6
    python -m bench.run_baseline --model drama --out out --server http://127.0.0.1:8080
"""
import argparse
import random
import time
from pathlib import Path

from bench import backends
from bench import superbench as sb

MODELS = ("voxcpm", "voxcpmft", "dia", "drama", "cosyvoice3")


def seed_all(seed):
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class VoxCPM:
    def __init__(self, checkpoint):
        import inspect

        from voxcpm import VoxCPM as Model

        self.model = Model.from_pretrained(checkpoint, load_denoiser=False)
        self.sample_rate = self.model.tts_model.sample_rate
        self.has_seed = "seed" in inspect.signature(self.model.generate).parameters

    def __call__(self, it, seed):
        ref_wav, ref_text = sb.ref_for(it["id"])
        seed_all(seed)
        extra = {"seed": seed} if self.has_seed else {}
        audio = self.model.generate(text=it["text"], prompt_wav_path=str(ref_wav), prompt_text=ref_text,
                                    reference_wav_path=str(ref_wav), **extra)
        return audio, self.sample_rate


class Dia:
    def __init__(self, checkpoint, guidance_scale=None):
        import os
        import sys

        if os.environ.get("DIA_REPO"):  # a nari-labs/dia checkout; else the installed package
            sys.path.insert(0, os.environ["DIA_REPO"])
        from dia.model import DEFAULT_SAMPLE_RATE, Dia as Model

        if os.environ.get("DIA_DAC_CKPT"):  # a local copy of the codec Dia would fetch from GitHub
            import dac

            dac.utils.download = lambda *a, **k: os.environ["DIA_DAC_CKPT"]
        local = Path(checkpoint) / "dia-v1.pth"
        if local.exists():  # a downloaded copy of the repo: from_pretrained wants a single model.safetensors
            self.model = Model.from_local(str(Path(checkpoint) / "config.json"), str(local), compute_dtype="bfloat16")
        else:
            self.model = Model.from_pretrained(checkpoint, compute_dtype="bfloat16")
        self.sample_rate = DEFAULT_SAMPLE_RATE
        self.options = {} if guidance_scale is None else {"cfg_scale": guidance_scale}

    def __call__(self, it, seed):
        ref_wav, ref_text = sb.ref_for(it["id"])
        seed_all(seed)
        audio = self.model.generate(f"[S1] {ref_text} {it['text']}", audio_prompt=str(ref_wav),
                                    **self.options)
        return audio, self.sample_rate


class Drama:
    """Clips from a fish-speech API server serving Drama 3 (WAV bytes, written as they come). The reference voice
    goes inline with every request, msgpack-encoded as fish-speech's tools/api_client.py sends it."""

    def __init__(self, server):
        import requests

        self.http, self.url = requests.Session(), server.rstrip("/")

    def __call__(self, it, seed):
        import ormsgpack

        ref_wav, ref_text = sb.ref_for(it["id"])
        body = {"text": it["text"], "references": [{"audio": ref_wav.read_bytes(), "text": ref_text}],
                "reference_id": None, "format": "wav", "seed": seed, "streaming": False}
        r = self.http.post(f"{self.url}/v1/tts", data=ormsgpack.packb(body),
                           headers={"content-type": "application/msgpack"}, timeout=600)
        if not r.ok:
            raise RuntimeError(f"tts {r.status_code}: {r.text[:300]}")
        return r.content, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=MODELS)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--per_type", type=int, default=0, help="first N items of each type (0: all)")
    ap.add_argument("--seed", type=int, default=sb.CONFIG["seed"])
    ap.add_argument("--checkpoint", default=None, help="default: the model's checkpoint in the config")
    ap.add_argument("--server", default="http://127.0.0.1:8080", help="API server (drama, --backend speech_api)")
    ap.add_argument("--backend", default=None, choices=list(backends.BACKENDS),
                    help="run the model through this file of bench/backends (default: cosyvoice3 for cosyvoice3)")
    ap.add_argument("--served_model", default=None, help="speech_api: the model name the server uses")
    ap.add_argument("--extra", default="{}", help="speech_api: more request fields, as JSON")
    ap.add_argument("--suffix", default="", help="appended to the system name, e.g. _cfg6")
    ap.add_argument("--reported", action="store_true", help="skip the types left out of the reported results")
    ap.add_argument("--guidance_scale", type=float, default=None,
                    help="Dia's own CFG scale (default: the model's, 3); give --suffix with it, e.g. _cfg6")
    args = ap.parse_args()
    if args.guidance_scale is not None and (args.model != "dia" or not args.suffix):
        ap.error("--guidance_scale is for dia and needs --suffix, or the clips would pass for the default scale's")

    import soundfile as sf

    items = sb.items(args.model, per_type=args.per_type)
    if args.reported:
        items = [it for it in items if it["id"] not in sb.excluded_ids(args.model)]
    system = f"{args.model}_base{args.suffix}"
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / system).mkdir(exist_ok=True)
    done = sb.done_rows(args.out)
    checkpoint = args.checkpoint or sb.CONFIG[args.model]["checkpoint"]
    backend = args.backend or ("cosyvoice3" if args.model == "cosyvoice3" else None)
    synth = backends.load(backend, args, checkpoint) if backend else \
        Drama(args.server) if args.model == "drama" else Dia(checkpoint, args.guidance_scale) if args.model == "dia" else \
        VoxCPM(checkpoint)
    synth(items[0], args.seed)  # untimed warm-up
    for k, it in enumerate(items):
        if (system, it["id"]) in done:
            continue
        start = time.perf_counter()
        audio, sr = synth(it, args.seed)
        gen_s = time.perf_counter() - start
        path = args.out / system / f"{it['id']}.wav"
        if sr is None:  # already a WAV file
            path.write_bytes(audio)
            info = sf.info(path)
            out_s = info.frames / info.samplerate
        else:
            sf.write(path, audio, sr)
            out_s = len(audio) / sr
        sb.append_jsonl(args.out / "timing.jsonl", {"id": it["id"], "system": system, "type": it["type"],
                                                   "gen_s": round(gen_s, 3), "out_s": round(out_s, 2)})
        print(f"[{system} {k + 1}/{len(items)}] {it['id']} {it['text']}", flush=True)


if __name__ == "__main__":
    main()
