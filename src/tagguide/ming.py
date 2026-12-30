"""Ming-3.0-tts-0.5B (autoregressive Qwen2 LM over continuous audio latents, each drawn by a flow-matching head with
its own CFG) with the tag-local methods, as for VoxCPM2 (voxcpm.py):

    presence (contrast.py)   + l1 * (v_c - v_notag) on the head's velocity at every solver step, on top of its CFG;
                             v_notag from a second LM stream on the text without the tag, fed the same latents
    excitation (excite.py)   + b on the attention scores of the current latent to the tag's text tokens, in every layer
                             and head of the LM

The window comes from the LM's attention over the target text, as there: presence uses the position read by the very
pass that conditions the latent (80 ms), excitation the previous one. The stop decision and the sampler are the
model's, and with (0, 0, 0) the output is the model's own. For transformers 4.46, which the model pins.
"""
import types

import torch
import torch.nn.functional as F

from . import excite
from .tags import word_span


def make_job(tok, it, setting, heads, dilate=1):
    if setting[1]:
        raise ValueError("the type contrast is not implemented for Ming")
    text, tag = it["text"].strip(), it["tag"]
    enc = tok(text, return_offsets_mapping=True, add_special_tokens=False)
    assert list(enc.input_ids) == tok.encode(text, add_special_tokens=False)
    s = text.find(tag)
    assert s >= 0, f"tag {tag} not in {text!r}"
    a, b = word_span(text, s, s + len(tag))

    def span(lo, hi):
        i = [i for i, (x, y) in enumerate(enc.offset_mapping) if y > x and y > lo and x < hi]
        return i[0], i[-1] + 1

    return {"setting": tuple(setting), "text": text, "ids": list(enc.input_ids), "notag": it["notag"].strip(),
            "tag": span(s, s + len(tag)), "window": span(a, b), "heads": [tuple(h) for h in heads], "dilate": dilate}


class Guide:
    """Guided inference on a MingTTS. It acts only inside `generate`."""

    def __init__(self, tts):
        from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

        self.tts, self.model, self.rope = tts, tts.model, apply_rotary_pos_emb
        self.job, self.reading, self.exciting, self.mass = None, False, False, {}
        self.layers = self.model.model.model.layers
        for i, layer in enumerate(self.layers):
            layer.self_attn.forward = self._attention(i, layer.self_attn, layer.self_attn.forward)

    def _attention(self, i, attn, original):
        guide = self

        def forward(hidden_states, attention_mask=None, position_ids=None, past_key_value=None, **kw):
            if guide.reading:
                assert hidden_states.shape[1] == 1
                n_past = past_key_value.key_cache[i].shape[2]
                if i in guide.read_layers:  # the text's keys are in the cache since the prefill
                    q = attn.q_proj(hidden_states).view(1, 1, attn.num_heads, attn.head_dim).transpose(1, 2)
                    cos, sin = kw["position_embeddings"]
                    q, _ = guide.rope(q, q, cos, sin)
                    k = past_key_value.key_cache[i][:, :, guide.offset:guide.offset + len(guide.job["ids"])]
                    k = k.repeat_interleave(attn.num_heads // attn.num_key_value_heads, dim=1)
                    s = (q.float() @ k.float().transpose(-1, -2))[0, :, 0] / attn.head_dim ** 0.5
                    guide.mass[i] = s.softmax(-1)
                if guide.exciting:
                    tag = torch.arange(*guide.job["tag"], device=hidden_states.device) + guide.offset
                    attention_mask = excite.bias_row(attention_mask, n_past + 1, tag, guide.job["setting"][2],
                                                     past_key_value.key_cache[i].dtype, hidden_states.device)
            return original(hidden_states=hidden_states, attention_mask=attention_mask, position_ids=position_ids,
                            past_key_value=past_key_value, **kw)

        return forward

    def _lm(self, x, mask, pos, cache):
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            return self.model.model(attention_mask=mask, position_ids=pos, inputs_embeds=x, audio_mask=None,
                                    image_mask=None, output_hidden_states=True, return_dict=True, use_cache=True,
                                    past_key_values=cache)

    def _with_notag(self, z_notag, l1):
        """DiT.forward_with_cfg with the presence term: the sampler's pred + (pred - null) * cfg gains l1 * (pred - n)."""

        def forward_with_cfg(dit, x, t, c, latent_history, patch_size):
            t = t.repeat(3) if t.ndim == 0 else t
            out = dit.forward(torch.cat([x] * 3), t, torch.cat([c, torch.zeros_like(c), z_notag]),
                              torch.cat([latent_history] * 3))[:, -patch_size:, :]
            pred, null, notag = out.chunk(3)
            d = l1 * (pred - notag)
            return torch.cat([pred + d, null + d])

        return types.MethodType(forward_with_cfg, self.model.flowloss.cfm.model)

    def _sample(self, model, prompt, text, spk_emb=None, instruction=None, prompt_waveform=None, prompt_text=None,
                max_decode_steps=1000, cfg=2.0, sigma=0.25, temperature=0, use_zero_spk_emb=False, prompt_latent=None):
        """Replaces the model's `sample` (its dense branch, one utterance)."""
        from modeling_bailingmm import MAX_CACHE_LEN

        job, dit = self.job, model.flowloss.cfm.model
        l1, _, bias = job["setting"]
        assert text == job["text"] and prompt_latent is not None and prompt_text is not None
        states = []
        for t in [text] + ([job["notag"]] if l1 else []):
            ids, x = model.prepare_input_embed(prompt=prompt, text=t, spk_emb=spk_emb, instruction=instruction,
                                               prompt_latent=prompt_latent, prompt_text=prompt_text,
                                               use_zero_spk_emb=use_zero_spk_emb)
            mask = torch.ones(ids.shape).to(ids.device)
            states.append({"x": x, "mask": mask, "pos": (mask.cumsum(-1) - 1).masked_fill_(mask == 0, 1), "past": None})
            if not self.offset:
                row, n = ids[0].tolist(), len(job["ids"])
                self.offset = [i for i in range(len(row) - n + 1) if row[i:i + n] == job["ids"]][-1]
        budget = (MAX_CACHE_LEN - max(s["x"].shape[1] for s in states)) // model.patch_size
        lo, hi = job["window"][0] - job["dilate"], job["window"][1] + job["dilate"]
        at_tag, left = False, hi < len(job["ids"])
        for step in range(min(max_decode_steps, budget)):
            hidden = []
            for r, s in enumerate(states):
                self.reading = r == 0 and step > 0
                self.exciting = self.reading and bool(bias) and at_tag
                try:
                    y = self._lm(s["x"], s["mask"], s["pos"], s["past"])
                finally:
                    self.reading = self.exciting = False
                s["past"] = y.past_key_values
                hidden.append(y.hidden_states[-1][:, -1:, :])
            z = hidden[0]
            excited = at_tag and bool(bias)
            if step:
                at_tag = lo <= self._read() < hi
            if step == 0:
                h = model.history_patch_size
                history = torch.zeros(1, h, model.latent_dim, device=z.device, dtype=z.dtype)
                past = prompt_latent.to(z.dtype)
                first = h - past.size(1)
                if first < 0:
                    history[:] = past[:, -first:, :]
                else:
                    history[:, first:, :] = past
            presence = bool(l1) and at_tag
            self.guided.append(presence or excited)
            if presence:
                dit.forward_with_cfg = self._with_notag(hidden[1], l1)
            try:
                latent = model.flowloss.sample(z, history, cfg, model.patch_size, sigma=sigma, temperature=temperature)
            finally:
                if presence:
                    del dit.forward_with_cfg
            stop = bool(model.stop_head(z)[0][0].softmax(dim=-1)[1] > 0.5 and step > 3)
            if job.get("hold") and at_tag and (l1 or bias) and left:
                stop = False
            yield latent, stop
            if stop:
                break
            x = model.linear_proj_audio(latent)
            for s in states:
                s["x"], s["pos"], s["mask"] = x, s["pos"][:, -1:] + 1, torch.ones(1, 1).to(x.device)
            history[:, :-model.patch_size, :] = history[:, model.patch_size:, :].clone()
            history[:, -model.patch_size:, :] = latent[:]
        job["stopped"], job["text_left"] = stop, left

    def _read(self):
        m = torch.stack([self.mass[i][h] for i, h in self.job["heads"]]).mean(0)
        if self.job.get("record"):
            self.rows.append(torch.stack([self.mass[i] for i in self.read_layers]).half().cpu())
        pos = int(F.avg_pool1d(m.view(1, 1, -1), 3, 1, 1).argmax())
        self.trace.append(pos)
        return pos

    def generate(self, job, **kwargs):
        """tts.synthesize(text=job text, **kwargs) under `job`; the text must go to the model raw and whole. Sets the
        same keys of `job` as chatterbox.Guide.generate."""
        self.job, self.mass, self.offset, self.trace, self.guided, self.rows = job, {}, 0, [], [], []
        self.read_layers = range(len(self.layers)) if job.get("record") else sorted({i for i, _ in job["heads"]})
        self.model.sample = lambda **kw: self._sample(self.model, **kw)
        try:
            audio = self.tts.synthesize(text=job["text"], raw_text=True, **kwargs)
        finally:
            del self.model.sample
            self.job = None
        job["trace"], job["guided"], job["steps"] = self.trace, self.guided, len(self.guided)
        if self.rows:
            job["rows"] = torch.stack(self.rows)
        return audio
