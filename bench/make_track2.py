"""NVVSpeech Challenge Track-2 test set (English, one tag per sentence) as the item set `en_t2`, and its overlap.

Writes data/nvbench_data_en_t2.json in NVV-SuperBench's schema (gated data: keep it local, it is git-ignored) and one
row per sentence with the NVV-SuperBench items that have the same words, and whether tag and position match as well.
Words: lowercase, punctuation dropped. Position: number of words before the tag. Tags are compared by name, with the
challenge's spelling mapped to the benchmark's (SAME); the benchmark's finer types (chuckle, exhale, ...) do not match.

    python -m bench.make_track2 --test_set test_set.jsonl --overlap results/table1/track2_overlap.jsonl
"""
import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from bench import superbench as sb

TAG = re.compile(r"\[[^\]]+\]|<[^<>]+>")
SAME = {"burp": ["burps"], "hum": ["humming", "hum"], "throat clearing": ["clears_throat"], "cry": ["crying"]}


def words(text):
    return re.sub(r"[^a-z0-9' ]", " ", TAG.sub(" ", text).lower()).split()


def position(text):
    return len(words(text[:TAG.search(text).start()]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test_set", type=Path, required=True)
    ap.add_argument("--overlap", type=Path, required=True)
    args = ap.parse_args()
    bench, dev = defaultdict(list), defaultdict(list)
    for r in json.loads(sb.dataset("en").read_text(encoding="utf-8")):
        bench[" ".join(words(r["text_with_mark"]))].append(r)
    for r in json.loads(sb.dataset("en_dev").read_text(encoding="utf-8")):
        dev[" ".join(words(r["text_with_mark"]))].append(r["id"])
    items, rows, several = [], [], []
    for r in sb.read_jsonl(args.test_set):
        if not r["id"].startswith("en_"):
            continue
        tags = TAG.findall(r["text"])
        if len(tags) != 1:
            several.append(r["id"])
            continue
        tag = tags[0][1:-1]
        names = SAME.get(tag, [tag])
        key = " ".join(words(r["text"]))
        match = [{"id": x["id"], "type": x["non_verbal_events"][0], "same_tag": x["non_verbal_events"][0] in names,
                  "same_position": position(x["text_with_mark"]) == position(r["text"])} for x in bench[key]]
        rows.append({"id": r["id"], "tag": tag, "same_words": bool(match),
                     "same_words_tag_position": any(m["same_tag"] and m["same_position"] for m in match),
                     "superbench": match, "dev_same_words": dev[key]})
        items.append({"id": r["id"], "text": sb.tidy(TAG.sub(" ", r["text"])), "non_verbal_events": [names[0]],
                      "text_with_mark": TAG.sub(f"<{names[0]}>", r["text"])})
    sb.dataset("en_t2").write_text(json.dumps(items, ensure_ascii=False, indent=1), encoding="utf-8")
    args.overlap.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    full = [r for r in rows if r["same_words_tag_position"]]
    print(f"{len(rows)} single-tag English sentences ({len(several)} with several tags left out: {several})")
    print(f"same words: {sum(r['same_words'] for r in rows)}; same words, tag and position: {len(full)}")
    print("per tag:", dict(sorted(Counter(r["tag"] for r in full).items())))
    print("same words as a dev sentence:", sum(bool(r["dev_same_words"]) for r in rows))


if __name__ == "__main__":
    main()
