"""Chatterbox Turbo (autoregressive GPT-2 over speech tokens, then a two-step mean-flow decoder) with the tag-local
methods, as for CosyVoice 2 (cosyvoice.py). It has no CFG and takes no transcript of the reference voice.

    guidance (contrast.py)    + l1 * (c - c_notag) on the logits, c the log-probabilities, before the model's own
                              temperature, top-k, top-p and repetition penalty
    excitation (excite.py)    + b on the attention score from the current speech token to the tag's text tokens

The window comes from the model: the attention over the target text (mean over the alignment heads, without the bias)
peaks at a token, and the window is open for the next step while that token lies within the word before the tag to the
word after it, widened by `dilate` tokens. With (0, 0, 0) the output is the model's own.
"""
import types

import torch
import torch.nn.functional as F

from . import contrast, excite
from .tags import word_span


class Reader:
    """Attention function for the GPT-2's layers; see cosyvoice.Reader. .mass gets one [heads, text tokens] per layer."""

    NAME = "tagguide_gpt2"

    def __init__(self, gpt):
        from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, AttentionMaskInterface
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS, AttentionInterface

        name = gpt.config._attn_implementation
        self.inner = ALL_ATTENTION_FUNCTIONS[name]
        self.on, self.excite, self.keys, self.tag, self.bias, self.mass = False, False, None, None, 0.0, []
        AttentionInterface.register(self.NAME, self)
        AttentionMaskInterface.register(self.NAME, ALL_MASK_ATTENTION_FUNCTIONS[name])
        gpt.config._attn_implementation = self.NAME

    def __call__(self, module, query, key, value, attention_mask, **kwargs):
        if not self.on or query.shape[2] != 1:
            return self.inner(module, query, key, value, attention_mask, **kwargs)
        s = (query.float() @ key[:, :, self.keys].float().transpose(-1, -2))[0, :, 0] / query.shape[-1] ** 0.5
        self.mass.append(s.softmax(-1))
        if self.excite:
            attention_mask = excite.bias_row(attention_mask, key.shape[2], self.tag, self.bias, query.dtype,
                                             query.device)
        return self.inner(module, query, key, value, attention_mask, **kwargs)


def make_job(tok, clean, it, setting, heads, dilate=1):
    """clean: the model's punctuation clean-up, which it applies to every text."""
    if setting[1]:
        raise ValueError("the type contrast is not implemented for Chatterbox")
    text, tag = clean(it["text"]), it["tag"]
    enc = tok(text, return_offsets_mapping=True)
    s = text.find(tag)
    assert s >= 0, f"tag {tag} not in {text!r}"
    a, b = word_span(text, s, s + len(tag))

    def span(lo, hi):
        i = [i for i, (x, y) in enumerate(enc.offset_mapping) if y > x and y > lo and x < hi]
        return i[0], i[-1] + 1

    return {"setting": tuple(setting), "text": text, "ids": list(enc.input_ids),
            "notag": list(tok(clean(it["notag"])).input_ids), "tag": span(s, s + len(tag)), "window": span(a, b),
            "heads": [tuple(h) for h in heads], "dilate": dilate}


class Guide:
    def __init__(self, tts):
        self.tts, self.t3 = tts, tts.t3
        self.reader = Reader(tts.t3.tfmr)

    def generate(self, job):
        """tts.generate(job text) under `job`, with the voice in tts.conds. Sets job["trace"] (read position after each
        step), job["guided"] (whether each speech token was drawn in the window), job["rows"] with job["record"]."""
        self.t3.inference_turbo = self._loop(job)
        try:
            return self.tts.generate(job["text"])
        finally:
            del self.t3.inference_turbo

    def _loop(self, job):
        reader = self.reader

        @torch.inference_mode()
        def inference_turbo(t3, t3_cond, text_tokens, temperature=0.8, top_k=1000, top_p=0.95, repetition_penalty=1.2,
                            max_gen_len=1000):
            from transformers.generation import logits_process as lp

            procs = lp.LogitsProcessorList()  # the model's own, in its order
            if temperature > 0 and temperature != 1.0:
                procs.append(lp.TemperatureLogitsWarper(temperature))
            if top_k > 0:
                procs.append(lp.TopKLogitsWarper(top_k))
            if top_p < 1.0:
                procs.append(lp.TopPLogitsWarper(top_p))
            if repetition_penalty != 1.0:
                procs.append(lp.RepetitionPenaltyLogitsProcessor(repetition_penalty))
            assert text_tokens[0].tolist() == job["ids"], "the model tokenized another text"
            dev, stop, (l1, _, bias) = text_tokens.device, t3.hp.stop_speech_token, job["setting"]
            start = t3.hp.start_speech_token * torch.ones_like(text_tokens[:, :1])
            texts = [text_tokens] + ([torch.tensor([job["notag"]], device=dev)] if l1 else [])
            inputs = []
            for t in texts:
                x, offset = t3.prepare_input_embeds(t3_cond=t3_cond, text_tokens=t, speech_tokens=start, cfg_weight=0.0)
                inputs.append(x)
            n = len(job["ids"])
            reader.keys = torch.arange(offset, offset + n, device=dev)
            reader.tag, reader.bias = torch.arange(*job["tag"], device=dev) + offset, bias
            lo, hi = job["window"][0] - job["dilate"], job["window"][1] + job["dilate"]
            caches, out, at_tag = [None] * len(texts), [], False
            trace, guided, rows = [], [], []
            for i in range(max_gen_len + 1):
                logits = []
                for r, x in enumerate(inputs):
                    reader.on, reader.mass = r == 0 and i > 0, []
                    reader.excite = reader.on and bool(bias) and at_tag
                    y = t3.tfmr(inputs_embeds=x, past_key_values=caches[r], use_cache=True)
                    caches[r] = y.past_key_values
                    logits.append(t3.speech_head(y[0][:, -1:])[:, -1, :])
                    if reader.on:
                        mass = reader.mass
                reader.on = reader.excite = False
                scores = logits[0]
                if at_tag and l1:
                    c = [x.log_softmax(-1) for x in logits]
                    scores = contrast.apply(scores, c[0], c[1:], job["setting"])
                if job.get("hold") and at_tag and (l1 or bias) and hi < n:
                    scores = scores.clone()
                    scores[:, stop] = -float("inf")
                scores = procs(torch.cat(out, dim=1) if out else start, scores)
                if i and torch.all(scores == -float("inf")):
                    break
                nxt = torch.multinomial(F.softmax(scores, dim=-1), num_samples=1)
                out.append(nxt)
                guided.append(at_tag and bool(l1 or bias))
                if i:  # the prefill has no single-query attention
                    m = torch.stack([mass[a][b] for a, b in job["heads"]]).mean(0)
                    pos = int(F.avg_pool1d(m.view(1, 1, -1), 3, 1, 1).argmax())
                    trace.append(pos)
                    at_tag = lo <= pos < hi
                    if job.get("record"):
                        rows.append(torch.stack(mass).half().cpu())
                if i and int(nxt) == stop:  # as the model: not checked on the first token
                    break
                inputs = [t3.speech_emb(nxt)] * len(texts)
            tokens = torch.cat(out, dim=1)
            job["stopped"] = int(tokens[0, -1]) == stop
            if job["stopped"]:
                tokens = tokens[:, :-1]
            job["trace"], job["guided"], job["steps"] = trace, guided, tokens.shape[1]
            job["text_left"] = hi < n
            if rows:
                job["rows"] = torch.stack(rows)
            return tokens

        return types.MethodType(inference_turbo, self.t3)
