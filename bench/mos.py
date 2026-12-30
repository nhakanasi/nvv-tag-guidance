"""Predicted naturalness per clip, locally: UTMOS22 (strong) and DNSMOS P.835 OVRL.

  utmos   UTMOS22 through omnivoice.eval (the checkpoint at --utmos_ckpt or UTMOS_CKPT)
  dnsmos  the benchmark's own dnsmos_local.py and its sig_bak_ovr.onnx (non-personalized), OVRL after the polynomial fit

Runs in the OmniVoice environment; DNSMOS runs on the CPU. Appends to <out>/mos.jsonl, one row per metric and clip,
and resumes. Prints the mean per system over the reported items.

    python -m bench.mos --out out --systems omnivoice_base omnivoice_p2 [--metrics dnsmos] [--device cpu]
"""
import argparse
import os
import statistics
import sys
from pathlib import Path

from bench import superbench as sb

DNSMOS = sb.BENCH / "evaluation" / "objective_evaluation" / "dnsmos"


def utmos(args):
    import torch
    from omnivoice.eval.models.utmos import UTMOS22Strong
    from omnivoice.eval.utils import load_eval_waveform

    ckpt = args.utmos_ckpt or sb.env_path("UTMOS_CKPT")
    model = UTMOS22Strong()
    model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    model.to(args.device).eval()

    def score(wav):
        with torch.no_grad():
            return model(load_eval_waveform(str(wav), 16000, device=torch.device(args.device)).unsqueeze(0), 16000).item()
    return score


def dnsmos(args):
    sys.path.insert(0, str(DNSMOS))
    from dnsmos_local import SAMPLING_RATE, ComputeScore

    model = ComputeScore(str(DNSMOS / "DNSMOS" / "sig_bak_ovr.onnx"))
    return lambda wav: float(model(str(wav), SAMPLING_RATE, False)["OVRL"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--systems", nargs="+", required=True)
    ap.add_argument("--metrics", nargs="+", default=["utmos", "dnsmos"], choices=["utmos", "dnsmos"])
    ap.add_argument("--device", default="cuda", help="for UTMOS")
    ap.add_argument("--utmos_ckpt", default=os.environ.get("UTMOS_CKPT"))
    args = ap.parse_args()

    log = args.out / "mos.jsonl"
    rows = sb.read_jsonl(log) if log.exists() else []
    values = {(r["metric"], r["system"], r["id"]): r["value"] for r in rows}
    for metric in args.metrics:
        score = None
        for system in args.systems:
            wavs = sorted((args.out / system).glob("*.wav"))
            if not wavs:
                raise SystemExit(f"no clips in {args.out / system}")
            for wav in wavs:
                key = (metric, system, wav.stem)
                if key in values:
                    continue
                score = score or {"utmos": utmos, "dnsmos": dnsmos}[metric](args)
                values[key] = round(score(wav), 4)
                sb.append_jsonl(log, {"metric": metric, "system": system, "id": wav.stem, "value": values[key]})
            ids = sb.reported(system, [w.stem for w in wavs])
            print(f"{metric} {system}: {statistics.fmean(values[metric, system, i] for i in ids):.3f} ({len(ids)} items)",
                  flush=True)


if __name__ == "__main__":
    main()
