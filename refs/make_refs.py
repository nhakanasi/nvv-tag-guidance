"""Two fixed reference voices per language (female.wav, male.wav + transcripts) for the voice-cloning systems.

NVV-SuperBench gives no reference audio. OmniVoice and CosyVoice 2 clone a voice, so every item is prompted with
one of these two clips (superbench.ref_for: female for odd item ids, male for even). They come from OmniVoice's
voice-design mode, contain no NVV, and were made once with seed 0: English as female/male, Chinese as
zh_female/zh_male. The committed clips are the ones used for the results; rerunning this script may not reproduce
them bit for bit on other hardware.

    python refs/make_refs.py [--lang en|zh]
"""
import argparse
import os
from pathlib import Path

import soundfile as sf
import torch
from omnivoice.models.omnivoice import OmniVoice

HERE = Path(__file__).resolve().parent
TEXT = {
    "en": "The weather report said it would rain this afternoon, so I brought an umbrella with me to work.",
    "zh": "天气预报说今天下午会下雨，所以我上班的时候带了一把伞。",
    "vi": "Dự báo thời tiết nói chiều nay trời sẽ mưa, nên tôi mang theo một chiếc ô khi đi làm.",
}
# OmniVoice's voice design takes accents for English only; other languages' voices are designed by gender alone.
VOICES = {
    "en": {"female": "female, american accent", "male": "male, american accent"},
    "zh": {"female": "female", "male": "male"},
    "vi": {"female": "female", "male": "male"},
}

ap = argparse.ArgumentParser()
ap.add_argument("--lang", default="en", choices=list(TEXT))
args = ap.parse_args()
prefix = "" if args.lang == "en" else f"{args.lang}_"

model = OmniVoice.from_pretrained(os.environ.get("OMNIVOICE_CKPT", "k2-fsa/OmniVoice"), device_map="cuda",
                                  dtype=torch.float16)
for name, instruct in VOICES[args.lang].items():
    torch.manual_seed(0)
    audio = model.generate(text=TEXT[args.lang], language=args.lang, instruct=instruct)[0]
    sf.write(HERE / f"{prefix}{name}.wav", audio.squeeze(), model.sampling_rate)
    (HERE / f"{prefix}{name}.txt").write_text(TEXT[args.lang] + "\n", encoding="utf-8")
    print(prefix + name, audio.shape[-1] / model.sampling_rate, "s")
