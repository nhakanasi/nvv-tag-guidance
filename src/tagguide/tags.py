"""Inline non-verbal tags in a TTS text: find them, remove them, swap them for their confuser."""
import re


class TagSet:
    """The bracketed tags a model knows, e.g. `[laughter]`, and the tag each one is swapped for in the type
    contrast. `confuser` maps tag names written without brackets: {"laughter": "sigh", ...}."""

    def __init__(self, confuser):
        names = "|".join(re.escape(t) for t in sorted(confuser, key=len, reverse=True))
        self.with_space = re.compile(rf"\s*\[({names})\]")  # a tag and the space before it
        self.span = re.compile(rf"\[({names})\]")
        self.confuser = dict(confuser)

    def has_tag(self, text):
        return self.with_space.search(text) is not None

    def count(self, text):
        return len(self.with_space.findall(text))

    def remove(self, text):
        """The text with every tag (and the space before it) removed: the presence contrast's input."""
        return self.with_space.sub("", text)

    def swap(self, text):
        """The text with every tag replaced by its confuser: the type contrast's input."""
        return self.with_space.sub(lambda m: m.group(0).replace(m.group(1), self.confuser[m.group(1)]), text)


CJK = re.compile(r"[㐀-鿿豈-﫿]")


def cjk_words(text):
    """(start, end) of the words in Chinese text (jieba), punctuation left out."""
    import jieba

    jieba.setLogLevel(60)
    return [(a, b) for w, a, b in jieba.tokenize(text) if any(c.isalnum() for c in w)]


def word_span(text, start, end):
    """Character span from the start of the word before [start, end) to the end of the word after it.
    Words are space-separated, or jieba-segmented when the text around the span is Chinese."""
    before = text[:start].rstrip()
    rest = text[end:]
    nxt = rest.lstrip()
    lead = len(rest) - len(nxt)
    if CJK.search(before[-8:] + nxt[:8]):
        words = cjk_words(before)
        a = words[-1][0] if words else 0
        words = cjk_words(nxt)
        return a, end + lead + (words[0][1] if words else len(nxt))
    a = before.rfind(" ") + 1 if " " in before else 0
    b = end + lead + (nxt.find(" ") if " " in nxt else len(nxt))
    return a, b
