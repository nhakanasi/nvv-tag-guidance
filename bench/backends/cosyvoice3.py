"""CosyVoice 3 (Fun-CosyVoice3-0.5B-2512), native only. Needs COSYVOICE_REPO and the model in a local folder
(COSYVOICE3_MODEL_DIR or --checkpoint): given a missing folder, CosyVoice would download from ModelScope."""
import sys
from pathlib import Path

from bench import superbench as sb

SYSTEM = "You are a helpful assistant.<|endofprompt|>"  # CosyVoice 3 wants it before the prompt transcript


class CosyVoice3:
    def __init__(self, model_dir):
        repo = Path(sb.env_path("COSYVOICE_REPO"))
        if not (Path(model_dir) / "cosyvoice3.yaml").exists():
            raise SystemExit(f"no cosyvoice3.yaml in {model_dir}")
        sys.path[:0] = [str(repo), str(repo / "third_party" / "Matcha-TTS")]
        from cosyvoice.cli.cosyvoice import CosyVoice3 as Model

        self.model = Model(str(model_dir), load_trt=False, load_vllm=False, fp16=False)
        self.sample_rate = self.model.sample_rate

    def __call__(self, it, seed):
        import torch

        from bench.run_baseline import seed_all

        ref_wav, ref_text = sb.ref_for(it["id"])
        seed_all(seed)
        chunks = [o["tts_speech"] for o in self.model.inference_zero_shot(
            it["text"], SYSTEM + ref_text, str(ref_wav), stream=False, text_frontend=False)]
        return torch.cat(chunks, dim=1).squeeze(0).cpu().numpy(), self.sample_rate


def load(args, checkpoint):
    return CosyVoice3(args.checkpoint or sb.env_path("COSYVOICE3_MODEL_DIR"))
