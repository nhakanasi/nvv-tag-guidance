"""Dia (encoder-decoder over UTF-8 bytes, autoregressive over 9 delayed DAC codebooks) with the tag-local methods.

Every step runs an unconditional and a conditional row. Dia uses its CFG logits, cond + s * (cond - uncond), only to
choose the top-k candidates, and samples among them from the conditional logits. While the window is open:

    presence (contrast.py)   + l1 * (c - c_notag) on the log-probabilities, added both to the logits that choose the
                             candidates and to the ones sampled; c_notag comes from a second row pair on the text
                             with the tag removed, fed the same sampled codes
    excitation (excite.py)   + b on the cross-attention scores of the conditional row to the tag's bytes, in every
                             decoder layer and head

The window comes from the model: the conditional row's cross-attention over the target text (mean over the alignment
heads, before the bias; averaged over all heads no layer of Dia follows the text) peaks at a byte; the window is open at the next step while that byte lies within
the word before the tag to the word after it, widened by `dilate` bytes. Only the inputs to Dia's own decoding step
change; its loop, sampler, delay pattern and stopping rule are untouched, and with (0, 0, 0) the output is Dia's.

    guide = Guide(model)                       # model: dia.model.Dia
    job = make_job(ref_text, item, setting=(2, 0, 2), heads=[(layer, head), ...], dilate=1)
    audio = guide.generate(job, audio_prompt=ref_wav)
"""
import torch
import torch.nn.functional as F

from . import contrast
from .tags import word_span

SPEAKER = "[S1] "


def n_bytes(text):
    """Length of `text` in Dia's encoder tokens: UTF-8 bytes, a speaker tag counting as one."""
    return len(text.encode("utf-8").replace(b"[S1]", b"\x01").replace(b"[S2]", b"\x02"))


def make_job(ref_text, it, setting, heads, dilate=1, closing=""):
    """Inputs of Guide.generate for one item (keys text, notag, tag). Positions are bytes of the whole prompt.
    closing: put after the text, outside the target (Dia's README suggests a speaker tag there)."""
    l1, l2, bias = setting
    if l2:
        raise ValueError("Dia has no confuser tags: the type contrast is not defined")
    head = f"{SPEAKER}{ref_text} "
    text = it["text"]
    s = text.find(it["tag"])
    assert s >= 0, f"tag {it['tag']} not in {text!r}"
    a, b = word_span(text, s, s + len(it["tag"]))

    def at(i):
        return n_bytes(head + text[:i])

    return {"setting": (l1, 0, bias), "text": head + text + closing,
            "notag": f"{head}{it['notag']}{closing}",
            "target": (n_bytes(head), n_bytes(head + text)), "tag": (at(s), at(s + len(it["tag"]))),
            "window": (at(a), at(b)), "heads": [tuple(h) for h in heads], "dilate": dilate}


class Guide:
    """Hooks on a loaded Dia model. They act only inside `generate`."""

    def __init__(self, model):
        self.model, self.job = model, None
        self.step = model._decoder_step
        self.mass = {}
        for i, layer in enumerate(model.model.decoder.layers):
            layer.cross_attention.register_forward_pre_hook(self._cross(i), with_kwargs=True)

    def _cross(self, i):
        def hook(module, args, kwargs):
            job = self.job
            if job is None or kwargs["Xq"].shape[1] != 1:  # not ours, or the prefill of the reference
                return None
            if i in self.read_layers:
                q = module.q_proj(kwargs["Xq"][1:2])[0, 0].float()  # [H, D], conditional row
                lo, hi = job["target"]
                k = kwargs["cache"].k[1, :, lo:hi].float()  # [H, N, D]
                self.mass[i] = torch.einsum("hd,hnd->hn", q, k).softmax(-1)  # [H, N]
            if not (self.in_win and job["setting"][2]):
                return None
            allow = kwargs["attn_mask"]
            mask = torch.zeros(allow.shape, dtype=kwargs["Xq"].dtype, device=allow.device)
            mask.masked_fill_(~allow, torch.finfo(mask.dtype).min)
            mask[1, :, :, job["tag"][0]:job["tag"][1]] += job["setting"][2]
            return args, {**kwargs, "attn_mask": mask}

        return hook

    def _decoder_step(self, tokens, state, cfg_scale, temperature, top_p, top_k, current_idx):
        """Dia's _decoder_step for row pair 0, with the presence term added to what its decode_step returns."""
        decoder, l1 = self.model.model.decoder, self.job["setting"][0]
        inner = decoder.decode_step

        def decode_step(*_):
            logits = inner(tokens, state, current_idx)
            pair = logits[:2]
            if l1 and self.in_win:
                c, n = logits[1:2].log_softmax(-1), logits[3:4].log_softmax(-1)
                # both rows get the same term: cond - uncond is unchanged, so the CFG logits that choose the
                # candidates and the conditional logits sampled from each gain exactly l1 * (c - c_notag)
                pair = contrast.apply(pair, c, [n], self.job["setting"], 1.0)
            return pair

        decoder.decode_step = decode_step
        try:
            pred = self.step(tokens[:2], state, cfg_scale, temperature, top_p, top_k, current_idx)
        finally:
            del decoder.decode_step
        job = self.job
        pos = self.read_position()
        self.trace.append((pos, self.in_win))
        lo, hi = job["window"][0] - job["dilate"], job["window"][1] + job["dilate"]
        self.in_win = any(job["setting"]) and lo <= pos < hi
        return pred.repeat(tokens.shape[0] // 2, 1)  # Dia writes into it

    def read_position(self):
        m = torch.stack([self.mass[i][h] for i, h in self.job["heads"]]).mean(0)
        if self.job.get("record"):
            self.rows.append(torch.stack([self.mass[i] for i in self.read_layers]).half().cpu())
        return self.job["target"][0] + int(F.avg_pool1d(m.view(1, 1, -1), 3, 1, 1).argmax())

    @torch.inference_mode()
    def generate(self, job, audio_prompt, **options):
        """Audio (1-D array). Afterwards job["trace"] has, per step, the read position and whether it was guided;
        with job["record"], job["rows"] has every head's attention over the target ([steps, layers, heads, bytes])."""
        self.job, self.in_win, self.trace, self.rows = job, False, [], []
        self.read_layers = list(range(len(self.model.model.decoder.layers))) if job.get("record") else \
            sorted({i for i, _ in job["heads"]})
        presence = bool(job["setting"][0])
        text = [job["text"], job["notag"]] if presence else job["text"]
        prompt = [audio_prompt] * 2 if presence else audio_prompt
        output = self.model._generate_output
        self.model._decoder_step = self._decoder_step
        # both row pairs hold the same codes: decode them once
        self.model._generate_output = lambda codes, lengths: output(codes[:1], lengths[:1])
        try:
            audio = self.model.generate(text, audio_prompt=prompt, **options)
        finally:
            del self.model._decoder_step, self.model._generate_output
            self.job = None
        job["trace"] = self.trace
        if job.get("record"):
            job["rows"] = torch.stack(self.rows)
        return audio[0] if presence else audio
