"""An English dev set for choosing hyperparameters, disjoint from every reported item.

The reported results use the NVV-SuperBench items whose type a model's tags cover (configs/superbench.yaml). The
benchmark also has sentences written for neighbouring sounds that no model maps, such as chuckle or exhale. We take
those, write each one's marker as the closest covered type (chuckle -> laugh), and choose hyperparameters on them
with local scores only (bench/dev_flexsed.py, bench/quality.py), so the test items and the judge play no part.
Ids stay the benchmark's (en_<n>), so items keep their reference voice; none is a reported item.

    python -m bench.make_dev [--per_type 50]

Writes data/nvbench_data_en_dev.json; run it with --lang en_dev.
"""
import argparse
import json

from bench import superbench as sb

# dev type -> the covered type whose tag it is written as
NEAREST = {
    "chuckle": "laugh", "giggle": "laugh",   # both models: [laughter]
    "exhale": "sigh",                        # both models: [sigh]
    "gasp": "ah", "groan": "hmm",            # OmniVoice: [surprise-ah], [dissatisfaction-hnn]
    "inhale": "breath", "panting": "quick_breath", "clears_throat": "cough",
    "sss": "hiss", "tsk": "clucking",        # CosyVoice 2
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per_type", type=int, default=50, help="first N items of each dev type")
    args = ap.parse_args()

    test = {kind for model in ("omnivoice", "cosyvoice") for kind in sb.CONFIG[model]["tags"]}
    assert not test & NEAREST.keys(), "a dev type is a reported type"
    rows, seen = [], {}
    for r in json.loads(sb.dataset("en").read_text(encoding="utf-8")):
        kind = r["non_verbal_events"][0]
        if kind not in NEAREST or seen.get(kind, 0) >= args.per_type:
            continue
        seen[kind] = seen.get(kind, 0) + 1
        rows.append({**r, "non_verbal_events": [NEAREST[kind]], "dev_type": kind,
                     "text_with_mark": r["text_with_mark"].replace(f"<{kind}>", f"<{NEAREST[kind]}>")})
    out = sb.dataset("en_dev")
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    print(len(rows), "items", seen, "->", out)


if __name__ == "__main__":
    main()
