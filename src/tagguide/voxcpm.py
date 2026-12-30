"""VoxCPM2 (autoregressive MiniCPM LM over continuous audio patches, each drawn by a diffusion head) with the
tag-local methods.

At every step the LM's hidden state conditions a flow-matching head, whose own CFG drops that whole condition. While
the window is open:

    presence (contrast.py)   + l1 * (v_c - v_notag) on the head's velocity at every solver step, on top of its CFG;
                             v_notag is the head's prediction from a second LM stream on the text with the tag
                             removed, fed the same generated patches (same noise, same previous patch)
    excitation (excite.py)   + b on the attention scores of the current patch to the tag's text tokens, in every layer
                             and head of the text-semantic LM (`base_lm`)

The window comes from the model: the LM's attention from the current patch over the target text (mean over the
alignment heads, before the bias) peaks at a token, and the window is open while that token lies within the word
before the tag to the word after it, widened by `dilate` tokens. A patch lasts 160 ms, so presence uses the position
read by the very pass that conditions the patch; excitation, which acts inside that pass, uses the previous one.
The stop decision, the sampler and the retry rule are VoxCPM2's own, and with (0, 0, 0) the output is VoxCPM2's.

Use a model loaded with optimize=False: torch.compile'd steps cannot be hooked, and change the numerics.
"""
import types

import torch
import torch.nn.functional as F

from . import excite
from .tags import word_span


def make_job(model, prompt_text, it, setting, heads, dilate=1):
    """Inputs of Guide.generate for one item (keys text, notag, tag). Positions are tokens of prompt_text + text."""
    l1, l2, bias = setting
    if l2:
        raise ValueError("the type contrast is not implemented for VoxCPM2")
    tok, text = model.text_tokenizer, prompt_text + it["text"]
    ids = list(tok(text))
    hf = getattr(tok, "tokenizer", tok)
    enc = hf(text, return_offsets_mapping=True, add_special_tokens=False)
    shift = len(ids) - len(enc.input_ids)  # special tokens VoxCPM2's wrapper may put in front
    assert shift >= 0 and ids[shift:] == list(enc.input_ids), "HF tokenizer and VoxCPM2's wrapper disagree"
    s = text.find(it["tag"], len(prompt_text))
    assert s >= 0, f"tag {it['tag']} not in {text!r}"
    a, b = word_span(it["text"], s - len(prompt_text), s - len(prompt_text) + len(it["tag"]))

    def span(lo, hi):
        i = [i + shift for i, (x, y) in enumerate(enc.offset_mapping) if y > x and y > lo and x < hi]
        return i[0], i[-1] + 1

    return {"setting": (l1, 0, bias), "ids": ids, "notag": list(tok(prompt_text + it["notag"])),
            "target": span(len(prompt_text), len(text)), "tag": span(s, s + len(it["tag"])),
            "window": span(a + len(prompt_text), b + len(prompt_text)), "heads": [tuple(h) for h in heads],
            "dilate": dilate}


class Guide:
    """Guided inference on a VoxCPM2Model (`VoxCPM.tts_model`). It acts only inside `generate`."""

    def __init__(self, tts):
        self.tts, self.lm, self.res = tts, tts.base_lm, tts.residual_lm
        self.job, self.reading, self.exciting, self.mass = None, False, False, {}
        dtype = next(self.lm.parameters()).dtype
        self.caches = [(self.lm.kv_cache, self.res.kv_cache)]
        for m in (self.lm, self.res):  # a second pair of caches, for the no-tag stream
            m.setup_cache(1, tts.config.max_length, tts.device, dtype)
        self.caches.append((self.lm.kv_cache, self.res.kv_cache))
        self._use(0)
        from voxcpm.modules.minicpm4.model import apply_rotary_pos_emb

        self.rope = apply_rotary_pos_emb
        self.steps = [layer.self_attn.forward_step for layer in self.lm.layers]
        for i, layer in enumerate(self.lm.layers):
            layer.self_attn.forward_step = types.MethodType(self._attention(i), layer.self_attn)

    def _use(self, r):
        self.lm.kv_cache, self.res.kv_cache = self.caches[r]

    def _attention(self, i):
        guide, original = self, self.steps[i]

        def forward_step(attn, hidden_states, position_emb, position_id, kv_cache):
            if not guide.reading or not (guide.exciting or i in guide.read_layers):
                return original(hidden_states, position_emb, position_id, kv_cache)
            q = attn.q_proj(hidden_states).view(1, 1, attn.num_heads, attn.head_dim).transpose(1, 2)
            k = attn.k_proj(hidden_states).view(1, 1, attn.num_key_value_heads, attn.head_dim).transpose(1, 2)
            if position_emb is not None:
                q, k = guide.rope(q, k, *position_emb)
            keys = kv_cache[0]
            if i in guide.read_layers:  # the text's keys are in the cache since the prefill
                lo, hi = guide.offset + guide.job["target"][0], guide.offset + guide.job["target"][1]
                kt = keys[:1, :, lo:hi].repeat_interleave(attn.num_heads // attn.num_key_value_heads, dim=1)
                s = (q.float() @ kt.float().transpose(-1, -2))[0, :, 0] / attn.head_dim ** 0.5
                guide.mass[i] = s.softmax(-1)  # [H, N]
            if not guide.exciting:
                return original(hidden_states, position_emb, position_id, kv_cache)
            v = attn.v_proj(hidden_states).view(1, 1, attn.num_key_value_heads, attn.head_dim).transpose(1, 2)
            keys[:, :, position_id, :] = k
            kv_cache[1][:, :, position_id, :] = v
            n = keys.shape[2]
            allow = (torch.arange(n, device=keys.device) <= position_id).view(1, 1, 1, -1)
            tag = torch.arange(*guide.job["tag"], device=keys.device) + guide.offset
            mask = excite.bias_row(allow, n, tag, guide.job["setting"][2], q.dtype, keys.device)
            out = F.scaled_dot_product_attention(q.contiguous(), keys.contiguous(), kv_cache[1].contiguous(),
                                                 attn_mask=mask, enable_gqa=True)
            return attn.o_proj(out.transpose(1, 2).reshape(1, attn.num_heads * attn.head_dim))

        return forward_step

    def _read(self):
        """Whether the position just read lies at the tag."""
        job = self.job
        m = torch.stack([self.mass[i][h] for i, h in job["heads"]]).mean(0)
        if job.get("record"):
            self.rows.append(torch.stack([self.mass[i] for i in self.read_layers]).half().cpu())
        pos = job["target"][0] + int(F.avg_pool1d(m.view(1, 1, -1), 3, 1, 1).argmax())
        self.trace.append(pos)
        return job["window"][0] - job["dilate"] <= pos < job["window"][1] + job["dilate"]

    def _notag_inputs(self, text, text_mask, feat, feat_mask):
        """The assembled prompt with the text tokens of the no-tag text in place of the text's."""
        ids, new = self.job["ids"], self.job["notag"]
        a, b = self.offset, self.offset + len(ids)
        t = torch.tensor([new], dtype=text.dtype, device=text.device)
        one = torch.ones((1, len(new)), dtype=text_mask.dtype, device=text.device)
        zero = torch.zeros((1, len(new), *feat.shape[2:]), dtype=feat.dtype, device=feat.device)
        return (torch.cat([text[:, :a], t, text[:, b:]], 1), torch.cat([text_mask[:, :a], one, text_mask[:, b:]], 1),
                torch.cat([feat[:, :a], zero, feat[:, b:]], 1),
                torch.cat([feat_mask[:, :a], torch.zeros_like(one, dtype=feat_mask.dtype), feat_mask[:, b:]], 1))

    def _prefill(self, r, text, text_mask, feat, feat_mask):
        """VoxCPM2Model._inference up to its loop, on stream r's caches: (lm_hidden, residual_hidden)."""
        m = self.tts
        self._use(r)
        emb = m.enc_to_lm_proj(getattr(m, "_feat_encoder_raw", m.feat_encoder)(feat))
        scale = m.config.lm_config.scale_emb if m.config.lm_config.use_mup else 1.0
        x = text_mask.unsqueeze(-1) * (self.lm.embed_tokens(text) * scale) + feat_mask.unsqueeze(-1) * emb
        out, kv = self.lm(inputs_embeds=x, is_causal=True)
        self.lm.kv_cache.fill_caches(kv)
        out = m.fsq_layer(out) * feat_mask.unsqueeze(-1) + out * text_mask.unsqueeze(-1)
        y, kv = self.res(inputs_embeds=m.fusion_concat_proj(torch.cat((out, feat_mask.unsqueeze(-1) * emb), dim=-1)),
                         is_causal=True)
        self.res.kv_cache.fill_caches(kv)
        return out[:, -1, :], y[:, -1, :]

    def _step(self, r, embed):
        m = self.tts
        self._use(r)
        h = self.lm.forward_step(embed, torch.tensor([self.lm.kv_cache.step()], device=embed.device)).clone()
        h = m.fsq_layer(h)
        y = self.res.forward_step(m.fusion_concat_proj(torch.cat((h, embed), dim=-1)),
                                  torch.tensor([self.res.kv_cache.step()], device=embed.device)).clone()
        return h, y

    def _mu(self, h, y):
        return torch.cat((self.tts.lm_to_dit_proj(h), self.tts.res_to_dit_proj(y)), dim=-1)

    def _solve(self, mu_notag, l1):
        """UnifiedCFM.solve_euler with the presence term added to the velocity."""

        def solve_euler(cfm, x, t_span, mu, cond, cfg_value=1.0, use_cfg_zero_star=True):
            t, dt = t_span[0], t_span[0] - t_span[1]
            zero_steps = max(1, int(len(t_span) * 0.04))
            for step in range(1, len(t_span)):
                if use_cfg_zero_star and step <= zero_steps:
                    v = torch.zeros_like(x)
                else:
                    ts = t.expand(3).to(x.dtype)
                    c, u, n = cfm.estimator(x.expand(3, -1, -1), torch.cat([mu, torch.zeros_like(mu), mu_notag]), ts,
                                            cond.expand(3, -1, -1), torch.zeros_like(ts)).split(1)
                    s = cfm.optimized_scale(c.reshape(1, -1), u.reshape(1, -1)).view(1, 1, 1) \
                        if use_cfg_zero_star else 1.0
                    v = u * s + cfg_value * (c - u * s) + l1 * (c - n)
                x = x - dt * v
                t = t - dt
                if step < len(t_span) - 1:
                    dt = t - t_span[step + 1]
            return x

        return types.MethodType(solve_euler, self.tts.feat_decoder)

    @torch.inference_mode()
    def _inference(self, text, text_mask, feat, feat_mask, min_len=2, max_len=2000, inference_timesteps=10,
                   cfg_value=2.0, streaming=False, streaming_prefix_len=4):
        """Replaces VoxCPM2Model._inference (one utterance, not streaming)."""
        assert text.shape[0] == 1 and not streaming
        m, job = self.tts, self.job
        l1, _, bias = job["setting"]
        row, ids = text[0].tolist(), job["ids"]
        # the last match: the reference prefix comes first and holds no text
        starts = [i for i in range(len(row) - len(ids) + 1) if row[i:i + len(ids)] == ids]
        assert starts, "the text tokens are not in the assembled prompt"
        self.offset, self.trace, self.rows, self.guided = starts[-1], [], [], []
        states = [self._prefill(0, text, text_mask, feat, feat_mask)]
        if l1:
            states.append(self._prefill(1, *self._notag_inputs(text, text_mask, feat, feat_mask)))
        cond, out, context_len = feat[:, -1, ...], [], 0
        if feat_mask[0, -1].item() == 1:
            audio = feat_mask.squeeze(0).nonzero(as_tuple=True)[0]
            context_len = min(streaming_prefix_len - 1, len(audio))
            out = list(feat[:, audio[-context_len:], :, :].split(1, dim=1))
        at_tag = False  # the prefill has no single-query attention to read
        for i in range(max_len):
            guided = bool(l1) and at_tag
            self.guided.append(at_tag and bool(l1 or bias))
            if guided:
                m.feat_decoder.solve_euler = self._solve(self._mu(*states[1]), l1)
            try:
                pred = m.feat_decoder(mu=self._mu(*states[0]), patch_size=m.patch_size,
                                      cond=cond.transpose(1, 2).contiguous(), n_timesteps=inference_timesteps,
                                      cfg_value=cfg_value).transpose(1, 2)
            finally:
                if guided:
                    del m.feat_decoder.solve_euler
            embed = m.enc_to_lm_proj(m.feat_encoder(pred.unsqueeze(1)))[:, 0, :]
            out.append(pred.unsqueeze(1))
            cond = pred
            stop = m.stop_head(m.stop_actn(m.stop_proj(states[0][0]))).argmax(dim=-1)[0].item()
            if i > min_len and stop == 1:
                break
            self.reading, self.exciting = True, bool(bias) and at_tag
            try:
                states[0] = self._step(0, embed)
            finally:
                self.reading = self.exciting = False
            if l1:
                states[1] = self._step(1, embed)
            at_tag = self._read()
        self._use(0)
        seq = torch.cat(out, dim=1)  # [1, T, P, D]
        yield seq.flatten(1, 2).transpose(1, 2), seq[:, context_len:].squeeze(0).cpu(), context_len

    def generate(self, voxcpm, job, **kwargs):
        """voxcpm.generate(**kwargs) under `job`. Afterwards job["trace"] has the read position after every step,
        job["guided"] whether each patch was drawn with a guided state, job["rows"] (with job["record"]) every head's
        attention over the target text ([steps, layers, heads, tokens])."""
        self.job, self.mass = job, {}
        self.read_layers = list(range(len(self.lm.layers))) if job.get("record") else \
            sorted({i for i, _ in job["heads"]})
        self.tts._inference = self._inference
        try:
            audio = voxcpm.generate(**kwargs)
        finally:
            del self.tts._inference
            self.job = None
            self._use(0)
        job["trace"], job["guided"] = self.trace, self.guided
        if job.get("record"):
            job["rows"] = torch.stack(self.rows)
        return audio
