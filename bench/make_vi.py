"""A Vietnamese test set in NVV-SuperBench's schema, with a random tag at a random place.

NVV-SuperBench has English and Chinese only. To see whether the methods carry over to another language with every
hyperparameter fixed from English, we take Vietnamese sentences (ViVoice transcripts, their own NVV tags removed),
keep those of 8-30 words, and insert one of OmniVoice's five tag types, drawn uniformly, at a word boundary drawn
uniformly inside the sentence (never first or last, so the tag has a word on each side). Seeded, so reproducible.

    python -m bench.make_vi --source <vivoice_para.jsonl> [--n 60] [--seed 0]

Writes data/nvbench_data_vi.json (ids vi_1 ... vi_n).
"""
import argparse
import json
import random
import re
from pathlib import Path

from bench import superbench as sb

TAG = re.compile(r"\s*\[[^\[\]]+\]\s*")
TYPES = list(sb.CONFIG["omnivoice"]["tags"])  # laugh, sigh, ah, oh, hmm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, required=True, help="jsonl with a Vietnamese 'text' per line")
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    pool = []
    for line in args.source.read_text(encoding="utf-8").splitlines():
        text = " ".join(TAG.sub(" ", json.loads(line)["text"]).split())
        if 8 <= len(text.split()) <= 30 and "[" not in text and "<" not in text:
            pool.append(text)
    rng = random.Random(args.seed)
    rows = []
    for k, text in enumerate(rng.sample(sorted(set(pool)), args.n), 1):
        words = text.split()
        kind, at = rng.choice(TYPES), rng.randint(1, len(words) - 1)
        rows.append({"id": f"vi_{k}", "text": text, "non_verbal_events": [kind],
                     "text_with_mark": " ".join(words[:at] + [f"<{kind}>"] + words[at:])})
    out = sb.ROOT / "data" / "nvbench_data_vi.json"
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    print(len(rows), "items ->", out)


if __name__ == "__main__":
    main()
