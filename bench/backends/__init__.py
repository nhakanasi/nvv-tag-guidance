"""Backends of bench/run_baseline.py that live in their own file.

A backend is a callable `backend(item, seed) -> (audio, sample_rate)`, or `(wav_bytes, None)`. To add a model: one
file here with a `load(args, checkpoint)`, one line in BACKENDS, and one block in configs/superbench.yaml.
"""
import importlib

# name: (module, the models it can run; None: any model in the config)
BACKENDS = {
    "cosyvoice3": ("bench.backends.cosyvoice3", ("cosyvoice3",)),
    "speech_api": ("bench.backends.speech_api", None),
}


def load(name, args, checkpoint):
    module, models = BACKENDS[name]
    if models and args.model not in models:
        raise SystemExit(f"backend {name} runs {', '.join(models)}, not {args.model}")
    return importlib.import_module(module).load(args, checkpoint)
