"""Shared pieces for running NVV-SuperBench (tag-based, English) with tag-local guidance.

NVV-SuperBench (arXiv 2604.16211, https://github.com/lmxue/NVV-SuperBench) writes each target NVV as an inline
`<type>` marker in `text_with_mark`. A system is only scored on the types its own tag inventory covers (the
benchmark's coverage), so every system maps benchmark types to its native tags (configs/superbench.yaml).

Paths and keys come from the environment or from <repo>/.env (loaded here, without overriding the environment):
NVV_SUPERBENCH (benchmark checkout, default third_party/NVV-SuperBench), OMNIVOICE_CKPT, COSYVOICE_REPO,
COSYVOICE_MODEL_DIR, QWEN_API_KEY, QWEN_BASE_URL.
"""
import functools
import json
import os
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
REFS = ROOT / "refs"


def load_dotenv(path=ROOT / ".env"):
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            key, sep, value = line.partition("=")
            if sep and not key.strip().startswith("#"):
                os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


load_dotenv()
BENCH = Path(os.environ.get("NVV_SUPERBENCH", ROOT / "third_party" / "NVV-SuperBench"))
CONFIG = yaml.safe_load((ROOT / "configs" / "superbench.yaml").read_text(encoding="utf-8"))
SETTINGS = {name: tuple(v) for name, v in CONFIG["settings"].items()}
MARK_RE = re.compile(r"<[^<>]+>")
MARK_RE_SPACED = re.compile(r"\s*<[^<>]+>\s*")


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def append_jsonl(path, row):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def done_rows(out):
    """(system, id) pairs already synthesized, from <out>/timing.jsonl, so a stopped run resumes."""
    log = Path(out) / "timing.jsonl"
    return {(r["system"], r["id"]) for r in read_jsonl(log)} if log.exists() else set()


def tidy(text):
    """Collapse the spaces a removed or replaced marker leaves, and spaces before punctuation."""
    text = re.sub(r"\s+", " ", text).strip()
    return re.sub(r"\s+([,.!?;:])", r"\1", text)


LANGS = ["en", "zh", "vi", "en_dev", "en_t2"]  # item sets; en_dev, en_t2: English, bench/make_dev.py, make_track2.py


def speech_lang(lang):
    """The language an item set is spoken in (en_dev is English)."""
    return lang.split("_")[0]


def dataset(lang):
    """Items in NVV-SuperBench's schema: the benchmark's English and Chinese sets, or our own set
    (data/nvbench_data_<lang>.json: Vietnamese from bench/make_vi.py, the English dev set from bench/make_dev.py)."""
    path = BENCH / "dataset" / f"nvbench_data_{lang}.json"
    return path if lang in ("en", "zh") else ROOT / "data" / f"nvbench_data_{lang}.json"


def items(system, lang="en", types=None, per_type=0):
    """Benchmark items whose type the system covers, with the system's native tag in `text`.

    Returns dicts: id, type, tag, text (native tag), notag (tag removed), confuser (tag replaced by its confuser).
    """
    tagmap, confuser = CONFIG[system]["tags"], CONFIG[system].get("confuser", {})  # baselines have no confuser
    rows = json.loads(dataset(lang).read_text(encoding="utf-8"))
    out, seen = [], {}
    for r in rows:
        kind = r["non_verbal_events"][0]
        if kind not in tagmap or (types and kind not in types):
            continue
        if per_type and seen.get(kind, 0) >= per_type:
            continue
        seen[kind] = seen.get(kind, 0) + 1
        tag = tagmap[kind]
        twm = r["text_with_mark"]
        if lang == "zh":  # Chinese has no spaces between words: drop the marker with the spaces around it
            twm = MARK_RE_SPACED.sub(lambda m: m.group(0).strip(), twm)
            sep = ""
        else:
            sep = " "
        out.append({
            "id": r["id"], "type": kind, "tag": tag,
            "text": tidy(MARK_RE.sub(f"{sep}{tag}{sep}", twm)),
            "notag": tidy(MARK_RE.sub(sep, twm)),
            "confuser": tidy(MARK_RE.sub(f"{sep}{confuser[tag]}{sep}", twm)) if tag in confuser else None,
        })
    return out


@functools.lru_cache(maxsize=None)
def excluded_ids(model):
    """Ids of the types a model's reported results leave out (CONFIG[model]["report_exclude"]), in the test sets
    (the dev set, which only checks the settings, is kept whole)."""
    drop = set(CONFIG[model].get("report_exclude", []))
    ids = set()
    for lang in ("en", "vi", "zh", "en_t2"):
        try:
            rows = json.loads(dataset(lang).read_text(encoding="utf-8"))
        except FileNotFoundError:
            continue
        ids |= {r["id"] for r in rows if r["non_verbal_events"][0] in drop}
    return frozenset(ids)


def reported(system, ids):
    """`ids` without the items the system's model leaves out of its reported results."""
    drop = excluded_ids(system.split("_")[0])
    return [i for i in ids if i not in drop]


def ref_for(item_id):
    """Fixed reference voice per item: female for odd ids, male for even, in the item's language
    (refs/make_refs.py; Chinese voices are zh_female / zh_male)."""
    lang, n = item_id.split("_")[0], int(item_id.split("_")[-1])
    name = ("" if lang == "en" else f"{lang}_") + ("female" if n % 2 else "male")
    return REFS / f"{name}.wav", (REFS / f"{name}.txt").read_text(encoding="utf-8").strip()


def env_path(name, default=None):
    value = os.environ.get(name, default)
    if value is None:
        raise SystemExit(f"{name} not set (environment or .env)")
    return value
