# Audit: restructuring around CosyVoice 2, Chatterbox Turbo and VoxCPM2-NVV

Date: 2026-12-30. Branch nhatth2 at `02160ee` (luongnt29 merged). Nothing in the manuscript was changed.

> **Scope decisions made after this audit (2026-12-30)**
>
> - Best-of-N (every N) is out of the manuscript and the experimental scope, appendix included.
> - Drama 3 and CosyVoice 3 are out of the planned comparisons.
> - CFG scaling stays as a supplementary appendix control where applicable (only VoxCPM2-NVV among the primary models).
> - Table 1 has four configurations per model and no baseline rows.
> - No new ablations until Table 3 is designed.
>
> Read the recommendations below about the best-of-N rows, the trained reference systems and Table 3 runs in that
> light. The full scope is in the revision box of `bench/eval_protocol.md`.

**Scope.** The new primary scope is localized inference-time control of NVV realization in autoregressive TTS, over
discrete and continuous speech representations. The three primary models are CosyVoice 2, Chatterbox Turbo and
VoxCPM2-NVV. OmniVoice, Ming and the original VoxCPM2 become supplementary.

**What was read.**
- Repo code: `src/tagguide/{cosyvoice,chatterbox,voxcpm,contrast,excite,tags}.py`, the runners, `configs/superbench.yaml`
  and `bench/{server_table,local_judge}.py`.
- Upstream code, at the pinned versions, read only:
  - Chatterbox at `cc812d3`, the commit pinned in `bench/setup_tagged.sh`;
  - `voxcpm==2.0.3`, the version in `BASELINES.md`.
- CosyVoice upstream was not re-read for this audit. Its facts below come from the repo's integration and the
  appendix written in earlier sessions.
- Evidence: every file under `results/` on nhatth2, plus `origin/main:results/README.md`.
- Paper: `paper/sections/{abstract,introduction,background,method,experiment_setup,appendix}.tex`.

**Labels used below.**
- **[code]**: verified in the repo's code. **[upstream]**: verified in the pinned upstream code.
- **[artifact]**: a committed result file holds it.
- **[claimed]**: stated only in the paper, a config comment or a commit message, with no artifact found.
- **[hypothesis]**: not established.

---

## 0. Key findings

1. **None of the primary models' current numbers has a committed artifact.**
   - Table 1's rows under the new verifier (local Qwen3-Omni-30B, audio before the prompt) come from
     `results/table1/*.md`, which `bench/server_table.py` and `bench/local_judge.py` write on the run machine. No
     branch holds those files, the per-item predictions, or the `windows`/`in_window` logs.
   - No branch holds any attention or contrast trace for Chatterbox or VoxCPM2-NVV either.
   - The only diagnostics for a primary model are CosyVoice 2's. They were judged by the old verifier
     (Qwen3.8-Omni-Flash, old protocol).
2. **The Section 2 diagnosis is OmniVoice-specific and does not carry over.**
   - The OmniVoice evidence is prediction confidence, attention trajectories at fixed frames, and an AUC that rises
     over steps.
   - The one attention-versus-outcome analysis on a primary model is negative: on CosyVoice 2, tag attention does
     not separate hits from misses (AUC 0.496; per layer 0.445–0.581) **[artifact, old verifier labels]**.
   - The "attention divergence" motivation is therefore unsupported on every primary model, and contradicted on one.
3. **The formulation in Sections 2–3 is written for discrete tokens and log-probabilities.**
   - VoxCPM2-NVV needs a velocity-space version.
   - The likelihood-ratio reading (Eq. presence-ratio) does not apply as written; it needs a hedged score-based
     reading.
   - The schedule also differs by intervention on VoxCPM2: presence uses the current read position r_t and
     excitation the previous one, r_{t−1}. The paper's Eq. window-cosy uses r_{t−1} for both.
4. **Native CFG matters for only one of the three primary models.**
   - Chatterbox Turbo has no CFG.
   - CosyVoice 2's CFG sits in the flow matcher, which does not see the text.
   - VoxCPM2's CFG drops the entire LM condition, and presence is added on top of its CFG-Zero* combination.
4b. **The stronger-CFG baseline applies only to VoxCPM2-NVV, and that row is missing from Table 1.**
5. **The per-head contrastive identity (Section 3.4) holds exactly only at the excited step, within one layer.**
   - In these decoder-only AR models, the excited pass writes its keys and values into the cache, so excitation
     also reaches later steps.
   - Excited lower layers also change the queries of higher layers in the same pass.
   - "Computed before the bias" is therefore true per layer only. The read position is not independent of
     excitation.
6. **Several stated numbers lack artifacts.**
   - CosyVoice 2's read-position check claims 27 sentences, ρ 0.98–1.00 against 0.39. The committed file has 4
     items: ρ 0.99–1.00 against 0.08–0.45.
   - VoxCPM2-NVV's head transfer (ρ 0.953/0.901) is in the paper only.
   - Chatterbox's head ρ (0.997/0.988) is in a config comment only.
   - The lazy-stream equivalence (≤4e-4 on 48 items) is in the paper only.
7. **The verifier is a validity threat for all three models.**
   - Luong's TODO says the CosyVoice 2 gains "almost vanish" in the benchmark's own prompt order.
   - No order-robustness or control (false-presence) numbers exist for the primary models. `local_judge.py`
     supports both measurements: `--audio-first` and `--control`.

---

## 1. Architectural and mathematical formulation

### 1.1 CosyVoice 2

| Aspect | Finding | Ref |
|---|---|---|
| Representation, generation | Qwen2 LM (24 layers, GQA) over discrete speech tokens, one per step. Sequence: `[sos, prompt text + target text, task_id, prompt speech tokens, generated tokens]`. Tokens go to a flow matcher, then a vocoder. | [code] `cosyvoice.py:102-108` |
| Sampling | CosyVoice's own `sampling_ids` (repetition-aware top-k/top-p, `sampling=25`) on the guided log-probs; EOS is blocked below `min_len`. | [code] `cosyvoice.py:148` |
| Quantity presence modifies | `c = log_softmax(llm_decoder(h))`, then ℓ = c + λ(c − c̄) (+ λ₂(c − c′) for the type contrast), renormalized with `log_softmax` before sampling. ℓ₀ = c. | [code] `cosyvoice.py:141,145-147`, `contrast.py:18-28` |
| Native CFG | In the flow matcher, which sees speech tokens but not the text. The LM has no unconditional pass, so presence does not interact with CFG. | [code docstring] `cosyvoice.py:3-4`; appendix `sec:impl-cosy` |
| Excitation | Custom attention function registered for all Qwen2 layers, so all 24 layers × all heads. Single-query steps only (no prefill), tagged stream only (`r == 0`), only while in the window. Bias on the tag's BPE tokens via the additive mask. | [code] `cosyvoice.py:36-55,137-138`; `excite.py:27-36` |
| Tag positions | BPE tokens overlapping the tag's character span. Whether `[laughter]` and the like are single special tokens is not verified here. | [code] `cosyvoice.py:71-84` |
| Read position | Per layer: softmax over the target-text keys of the pre-bias scores, averaged over heads. Then averaged over layers 11 and 16, smoothed with a 3-box filter, argmax. | [code] `cosyvoice.py:49-51,87-90` |
| Window, schedule | h_t = 1[j_s − δ ≤ r_{t−1} < j_e + δ], δ = 1 token, from the word before the tag to the word after it. Off at step 1. Both interventions act at every in-window step. | [code] `cosyvoice.py:117,152-154`; `tags.py:41-55`; config `cosyvoice.dilate` |
| Branch histories | Every stream is fed the same sampled token (`inputs = [nxt] * len(streams)`), with separate KV caches. The x̄ stream's prompt differs only in the target text. Its speech positions shift by −\|tag tokens\| (RoPE from the cache length); this is part of evaluating p(y_t \| x̄, y_<t), not a bug. | [code] `cosyvoice.py:106-110,122,159-160` |
| Lazy x̄ stream | Optional (`--lazy`): x̄ runs only in the window and catches up the missed tokens as one chunk. The paper's equivalence claim (≤4e-4, 48 items) has no artifact. Which new-verifier runs used `--lazy` is not recorded. | [code] `cosyvoice.py:119-134`; `run_cosyvoice.py:81`; [claimed] appendix |
| Diagnostics hooks | `job["gate"]` for alternative windows; `job["tokens"]`/`job["guided"]` for locality; `in_window`. | [code] `cosyvoice.py:150-163` |

### 1.2 Chatterbox Turbo (no paper text yet)

| Aspect | Finding | Ref |
|---|---|---|
| Representation, generation | T3 = GPT-2 medium (24 layers, 16 heads, d = 1024), text vocabulary 50 276, speech vocabulary 6 563. `input_pos_emb = None`, so positions come only from GPT-2's learned absolute embeddings. Sequence: `[cond (speaker embedding + up to 375 prompt speech tokens), text, start-speech, generated tokens]`. Decoder: S3Gen mean-flow, 2 steps. | [upstream] `tts_turbo.py:153-161,313-316`; `t3/t3.py:102-130`; `llama_configs.py` GPT2_medium |
| Native CFG | **None.** `inference_turbo` passes `cfg_weight=0.0`, and `generate` warns that cfg_weight, min_p and exaggeration are ignored. ℓ₀ = native logits. | [upstream] `t3.py:410-415`; `tts_turbo.py:290-291` |
| Sampling | Temperature 0.8, then top-k 1000, top-p 0.95 and repetition penalty 1.2, in that order. The repo copies the order exactly. | [upstream] `t3.py:398-406`; [code] `chatterbox.py:89-97` |
| Quantity presence modifies | `scores = z + λ(log_softmax z − log_softmax z̄)` on the raw logits z, **before** temperature and filters. The tempered distribution therefore carries λ/T = 2.5 relative to the native tempered one. | [code] `chatterbox.py:123-126,130` |
| Excitation | Reader registered for all GPT-2 layers, so 24 × 16 heads. Tagged stream only, steps i > 0, while `at_tag`. | [code] `chatterbox.py:26-45,115-116` |
| Read position | Five heads (layer.head) 5.14, 4.6, 8.4, 5.12, 13.1. Per-head softmax over the text keys (pre-bias), mean, 3-box smoothing, argmax. Chosen by `run_tagged --check` as the five whose peak tracks time best on the worst dev clip. The config comment gives ρ 0.997 mean, 0.988 worst on 12 clips; no artifact. | [code] `chatterbox.py:40-41,137-138`; `run_tagged.py:7-8,128-146`; config `chatterbox.heads` |
| Window, schedule | Same r_{t−1} rule as CosyVoice 2, δ = 1. A `--hold` option suppresses EOS in the window while text remains. It is **not** used in the full runs, but it is an extra intervention if ever used. | [code] `chatterbox.py:127-129,136-140`; `run_tagged.py:157`; `run_tagged.sh` (`full`) |
| Branch histories | Both streams are fed `speech_emb(nxt)`, with separate caches. **x̄ runs at every step (not lazy).** Positions shift with the tag length. | [code] `chatterbox.py:101-105,145` |
| Not implemented | The type contrast (λ₂) raises `ValueError`, so similar-tag and type ablations are unavailable as coded. | [code] `chatterbox.py:50-51` |
| Parity | `--check` compares the hook at (0, 0, 0) with the unmodified model and must print "PARITY OK". No output is committed. | [code] `run_tagged.py:94-125`, `run_tagged.sh` |
| Tags, categories | `[laugh]`, `[cough]`, `[sigh]`, `[sniff]`; the dev types are excluded. The 19 added tokens (50 276 − 50 257) suggest the tags are single tokens **[hypothesis; verify]**. The paper's subsets table has no Chatterbox row, and its item counts are undocumented. | config `chatterbox.tags`, `report_exclude` |
| Bibliography | No Chatterbox entry in `refs.bib`. | `paper/refs.bib` |

### 1.3 VoxCPM2-NVV

| Aspect | Finding | Ref |
|---|---|---|
| Representation, generation | `base_lm` (MiniCPM4, the "text-semantic LM") runs over text tokens and audio-feature embeddings, with an FSQ layer at audio positions. `residual_lm` runs over the fusion of the LM output and the feature embedding. A local flow-matching model (UnifiedCFM with the LocDiT estimator) draws **one patch of 4 latent frames** per step, conditioned on mu = [lm_to_dit(h), res_to_dit(y)] and on the previous patch. Euler solver, 10 steps, sway-sampled t-span, initial noise z ~ N(0, I). A stop head reads the LM hidden state. The repo docstring gives 160 ms per patch (not verified). | [upstream] `model/voxcpm2.py:118,1060-1101`; `modules/locdit/unified_cfm.py:57-71,84-136`; [code] `voxcpm.py:15` |
| Native CFG | The unconditional branch zeroes **all of mu** (both LM projections) but keeps x, t and the previous patch: it sees neither text nor LM state. CFG-Zero*: zero velocity on the first max(1, ⌊0.04·11⌋) = 1 step; then v = s*·u + γ(c − s*·u), with s* a per-sample projection scale and γ = 2. | [upstream] `unified_cfm.py:96-127`; `voxcpm2.py` `_inference(cfg_value=2.0)` |
| Quantity presence modifies | While the window is open, `solve_euler` is replaced. One estimator call on a batch of 3 at the **same** x, t and previous patch gives c = v(x; mu_x), u = v(x; 0) and n = v(x; mu_x̄). Then **v = s*u + γ(c − s*u) + λ(c − n)**. The contrast uses conditional velocities only, is added on top of the CFG-combined velocity, is not rescaled by s*, and is off at the zero-init step. A single shared trajectory means shared noise. | [code] `voxcpm.py:156-178,202-212` |
| Where x̄ enters | A second pair of KV caches for `base_lm` and `residual_lm`. It is prefilled with the no-tag text and zero feature slots at those positions, and stepped with the same patch embedding each step. So the latent-patch histories are identical. Positions shift with the tag length. | [code] `voxcpm.py:62-66,118-127,192-194,224-225` |
| Stop | Read from the **tagged** stream's LM state only, so x̄ never affects stopping. Excitation does, because it changes that state. | [code] `voxcpm.py:216-218` |
| Excitation | `forward_step` is replaced in **every layer of `base_lm` only**: all heads; not `residual_lm`, not LocDiT. Tagged stream, single-query steps, while `at_tag`. K and V are written to the cache, then SDPA runs with the additive bias on the tag keys. | [code] `voxcpm.py:70-72,80-104,219-223` |
| Read position | Heads 15.12, 23.3, 18.4, 18.10, 18.1 of `base_lm`, the defaults for both checkpoints. Pre-bias softmax over the target-text keys, mean, 3-box smoothing, argmax. Selected on the **original** model (10 clips, ρ 0.977/0.937, config comment). The transfer to NVV (0.953/0.901) is in the paper only. | [code] `voxcpm.py:88-92,108-116`; `run_voxcpm.py:25-26`; config `voxcpm.heads` (`voxcpmft` has no `heads`/`dilate`) |
| Schedule | Patch t is drawn from the state produced by pass t. **Presence on patch t uses the read of pass t itself (r_t). Excitation inside pass t uses the read of pass t−1.** CosyVoice 2 and Chatterbox use r_{t−1} for both. | [code] `voxcpm.py:15-16,200-226` |
| Tags | Trained tokens `[笑声]`, `[叹气]` and so on. Commit `3879b36` says Table 1 used these, and that `voxcpmnv_*` clips (English names) are invalid. Tokenized length not verified. | config `voxcpmft.tags`; `git show 3879b36` |
| Not implemented | Type contrast (`ValueError`). | [code] `voxcpm.py:33-34` |

### 1.4 What each equation in Sections 2–3 needs

| Item (label) | Verdict | Recommendation |
|---|---|---|
| Eq. `eq:logprob` + codebook footnote | Valid for CosyVoice 2 and Chatterbox (𝒪_t = {t}). Invalid for VoxCPM2. The footnote is OmniVoice-only. | **Generalize.** Write the model's prediction at step t as f_θ(x, s_t), where s_t is the generated history: log-probabilities over 𝒱 (discrete) or the velocity field v_θ(z, τ; x, s_t) of the local flow model (continuous). Define the output unit (token or patch). Drop the footnote. |
| "ℓ₀ is c or its CFG form" (§2.1) | Valid, but under-specified. | State per model: CosyVoice 2 ℓ₀ = c (its CFG is downstream and text-blind); Chatterbox ℓ₀ = c (no CFG); VoxCPM2 v₀ = the CFG-Zero* velocity, whose unconditional branch drops the whole LM condition. |
| Masked paradigm paragraph (§2.1), `eq:align`, `eq:window`, `eq:mask-masked` (§3.1) | Not applicable to the primary models. | **Move to the appendix** (supplementary masked variant). |
| `eq:confidence` (§2.2) | OmniVoice-only, tied to confidence-based unmasking. | **Appendix**, or remove. |
| `eq:tag-share` β^(t) (§2.3) | Attention at fixed output positions over steps is masked-only. | **Appendix.** An AR analogue is needed if attention is used diagnostically: β_t = Σ_{j∈𝒯} â_j^(t) at in-window steps. |
| `eq:read-pos` | Valid, but the text says "all heads of two selected layers". | **Generalize** to a set ℋ of (layer, head) alignment heads chosen on dev sentences: all heads of layers 11 and 16 for CosyVoice 2, five heads each for Chatterbox and VoxCPM2. State that it is computed in the tagged pass from pre-bias scores **per layer**. |
| `eq:window-cosy` | Valid for excitation on all three models and for presence on CosyVoice 2 and Chatterbox. **Not what VoxCPM2 does for presence** (it uses r_t). | Either generalize to "the latest read position available before the intervention acts" (r_{t−1} for excitation; for presence, r_t where it acts after the pass), or rerun VoxCPM2 with r_{t−1}. Keep δ in text tokens, and note that t indexes tokens or patches. |
| `eq:presence` | Valid for discrete models. | Add the continuous form: v = v₀ + λh(v_θ(z_τ, τ; x, s_t) − v_θ(z_τ, τ; x̄, s_t)) at every solver step, at a shared z_τ, τ and previous patch, with v₀ the native CFG velocity. Say where in the sampling chain the contrast enters (Chatterbox: before temperature). λ is not comparable across models without that. |
| `eq:presence-ratio` (likelihood ratio) | Valid for discrete models (an unnormalized product form). **Does not apply as written to velocities.** | Hedged interpretation: for a Gaussian probability path the velocity is affine in the score, v = a(τ)z + b(τ)∇log p_τ(z \| ·). The contrast therefore equals b(τ)·∇log[p_τ(z\|x)/p_τ(z\|x̄)], so guidance follows the score of the tilted noisy marginal at each τ. This holds only approximately, as for CFG, and CFG-Zero*'s data-dependent s* breaks the exact correspondence for v₀. |
| OmniVoice confidence paragraph in §3.2 (0.059 → 0.098, 63%) | OmniVoice-only. | **Appendix.** |
| Cost paragraph (§3.2) | "Additional batch element" is masked-only. | For all three models x̄ is a second cached stream fed the same outputs. VoxCPM2 adds one estimator batch element per solver step in the window. Lazy evaluation exists only on CosyVoice 2. |
| `eq:excite`, `eq:excite-mass` | Valid per head and per query at the excited step. Normalization is over all accessible keys (prompt, text, generated speech); GQA does not change the per-head softmax. | Keep. Correct "across all transformer layers and heads" for VoxCPM2: `base_lm` only. |
| §3.3 claim "read position estimated before applying the bias, preventing the intervention from directly influencing its own alignment estimate" | True per layer only. Lower excited layers change the queries of higher read layers in the same pass, and the excited history is in the cache from then on. | Restate precisely: the scores read are pre-bias in each layer, but the estimate is not independent of excitation. |
| `eq:head-decomp`, `eq:relation`, `eq:perturbation`, `eq:interp` | Algebraically valid per head with q, k, v fixed at the excited step. | Keep as a per-head identity. Add that downstream layers and cached K/V (persistence in AR) are outside it. Do not imply equivalence to presence guidance at the output. |
| Empirical sentences inside §3.4 (no net gain where the read position never reaches the tag; presence adds "hmm" on CosyVoice 2) | Based on old-verifier runs (`\iffalse` text; `guidance_evidence.md`). | Recompute under the new verifier for all three models, or remove. |
| `eq:combined` | Valid for discrete models. | Continuous form: v = s*u + γ(c̃ − s*u) + λh(c̃ − n), where excitation changes only mu_x (so c̃), u has mu = 0, and n comes from the unexcited x̄ stream. |
| Algorithm 1 | Mixes masked and AR branches (S, K, 𝒲). | **Rewrite AR-only** with discrete and continuous branches: set h; tagged pass with bias B → state, read position; x̄ pass on the same history if λh > 0; discrete: ℓ = ℓ₀ + λh(c̃ − c̄), then the native sampler; continuous: native ODE with v₀ + λh(v_c̃ − v_c̄); stop by the native rule on the tagged stream; feed the output to all streams. Make the VoxCPM2 order explicit (the state that conditions output t versus the pass that consumes it). |

---

## 2. Scientific motivation and diagnostic evidence

| Question | CosyVoice 2 | Chatterbox Turbo | VoxCPM2-NVV | OmniVoice (suppl.) |
|---|---|---|---|---|
| Q1. Removal versus substitution | **Pilot [artifact]:** `results/confusion.md:48-74` covers **8 items** (one per type, all old-verifier misses). The KL of the prediction under tag removal exceeds the KL under the closest other tag on all 8: breath 0.040/0.007, laugh 0.060/0.040, cough 0.347/0.039, clucking 0.622/0.201, quick breath 0.016/0.005, hiss 0.267/0.111, sigh 0.020/0.012, lip smack 0.049/0.014. Writer: `bench/guidance/confusion_cosyvoice.py`. | none | none (KL undefined; a velocity- or mu-space divergence is needed) | [artifact] removal is 3–6× the closest substitution (`confusion.md` OmniVoice; 99 items) |
| Q2. Temporal locality | **Pilot [artifact]:** same 8 items, KL from tag removal by read-position distance (`confusion.md:76-86`): in the window 0.154; 1–4 tokens after 0.032 (20%); 5–8 after 0.021 (14%); further 0.009 (6%); before the window 0.006–0.007 (4–5%). Asymmetric, with a tail after the window. The window is on for 26–28% of steps (`excite_evidence.md:60-67`). Output-level locality (the Out metric): none. | none | none | [artifact] 1/3 within 1 s after, 1/5 before, 5–8% beyond 2 s |
| Q3. Attention, realized versus missed | **Negative [artifact, old verifier]:** tag attention for hits versus misses, AUC 0.496 (medians 0.0073 vs 0.0072); per layer 0.445–0.581. Under excitation, natural attention rises on only 22/61 fixed items (`attn/attn_report.md:45-83`). | none | none | [artifact/claimed] AUC 0.61 → 0.78 over steps, 120 hits vs 12 misses |
| Q4. Coverage or conditioning strength versus effectiveness | **[artifact]** Never on the tag's tokens: hits 43/213 (20%), misses 55/187 (29%); every item enters the window (`lcg_mask.md:24-31`). **[claimed, old verifier]** On the 302 items that reach the tag, presence fixes 55 and breaks 26 (p = .0017); on the 98 that never do, 13 and 19 (p = .38) (`result.tex` `\iffalse`). Attention mass α and contrast magnitude against fixes: not computed. | none | none | [artifact] presence KL hit 0.350 vs miss 0.199 (p = .064; 9 misses) |
| Q5. Consistency across models | Only outcome-level: Table 1 (new verifier, no artifact), F1 on NVV-SuperBench for native / presence / excitation / both: CosyVoice 2 0.382 / 0.424 / 0.441 / 0.478; Chatterbox 0.697 / 0.801 / 0.750 / 0.809; VoxCPM2-NVV 0.620 / 0.709 / 0.673 / 0.737. Which method is stronger varies by model: excitation leads on CosyVoice 2, presence on the other two. No comparable diagnostic exists across models. | | | |

**Verified versus hypothesis.**
- Verified on a primary model, at pilot scale:
  - removal changes CosyVoice 2's local predictions more than substitution does (8 items);
  - that influence is concentrated in and just after the window (8 items).
- Verified negative: tag attention does not predict realization on CosyVoice 2 (old-verifier labels).
- Hypotheses on all three models:
  - the counterfactual sensitivity and locality hold at scale and on Chatterbox and VoxCPM2;
  - coverage and contrast strength predict which items the methods fix;
  - the methods "amplify an existing signal".

**Diagnostics needed, and what can be reused.**

| # | Diagnostic | Models | Reuse | New work |
|---|---|---|---|---|
| D1 | Counterfactual sensitivity: on native trajectories, divergence of the prediction under x̄ (removed), x′ (similar tag), a random tag, and empty text, per step. Discrete: KL. Continuous: ‖v(z, τ; x) − v(z, τ; x′)‖ at matched z, τ and previous patch, or ‖mu_x − mu_x′‖. | all 3 | CosyVoice 2's writer exists (`bench/guidance/confusion_cosyvoice.py`). | Extend it to all items. Add rescoring hooks for Chatterbox and VoxCPM2 (extra streams already exist for x̄). One native pass plus 3–4 rescoring streams per item. |
| D2 | Locality: D1 divergence against distance from the window; the Out metric on existing clips. | all 3 | Out can be computed on CPU from existing guided and native clips with the same seed, on the run machine. | none beyond D1 |
| D3 | Attention share β_t at in-window steps, realized versus missed, per head set. | all 3 | `results/attn/cosyvoice_base.pt`, relabelled with new-verifier outcomes (CPU only). | Chatterbox and VoxCPM2: `--record` exists for VoxCPM2 (`run_voxcpm.py:33`). Chatterbox records only under `--check` (`chatterbox.py:141`), so `run_tagged` needs a small flag. |
| D4 | Predictors of fix and break: coverage (steps with r_t ∈ 𝒯, in-window share), α, contrast magnitude, in a per-model logistic regression. | all 3 | `in_window` per clip is already written (`run_tagged.py:220`, `run_voxcpm.py:121`) on the run machine. | Join with the judge predictions. |
| D5 | Verifier robustness: F1 in both prompt orders, and the control false-presence rate. | all 3 | Existing clips (`local_judge.py --audio-first`, `--control`). | Judge runs only. |
| D6 | Recovery and regression: per-item transitions native → method (fixed / broken / kept / still) by outcome class (hit / off / other / none); added unrequested NVVs; run-on clips; WER near versus away from the tag. | all 3 | Judge predictions; `bench/outcomes.py`; `server_table.run_ons`. | CPU only, once the predictions are committed. |

---

## 3. Manuscript restructuring, Sections 1–4

Key: **K** keep · **R** revise · **A** move to the appendix · **X** remove from the primary narrative.

| Location | Content | Action | Note |
|---|---|---|---|
| Abstract | Masked-model drift diagnosis, "two models", "early in decoding", "any TTS model that decodes speech tokens" | R | Rewrite after the diagnostics: AR, discrete and continuous. |
| §1 ¶1 | Role of NVVs, tags, failures | K | Update the model citations (Dia, OmniVoice → the models used). Add a Chatterbox bib entry. |
| §1 ¶2 | Data versus decoding; guidance and steering | K | |
| §1 ¶3 | OmniVoice diagnosis (confidence, trajectories) | X → R | Replace with AR diagnostics (D1–D4), hedged. |
| §1 ¶4 | Methods; "masked: initial steps; AR: around the tag" | R | Drop masked; add velocity-space presence. |
| §1 ¶5, contributions | Two-model results; masked dynamics; masked + AR framework; SuperBench only | R | Three models, two benchmarks, subjective test; contribution 1 becomes AR diagnostics. |
| §2.1 | Problem formulation, `eq:logprob`, masked/AR paragraph, footnote | R | See 1.4. AR only, generalized prediction, output unit. |
| §2.2 setup | OmniVoice 132 / CosyVoice 400 diagnostic setup | R | Primary models; new verifier labels. |
| §2.2 Fig. `fig:frame` | OmniVoice frame distributions | A | |
| §2.2 "Tag presence and identity" | Removal versus substitution (OmniVoice numbers) and locality | R | Keep the logic; replace the evidence with D1/D2 on three models (currently a CosyVoice 2 pilot only). |
| §2.2 "Prediction confidence", `eq:confidence` | OmniVoice | A | |
| §2.3 masked paragraph, `eq:tag-share`, AUC 0.61→0.78, `fig:neglect` | OmniVoice | A | `fig:neglect` is also cited in §5.4 and appendix "Schedule". |
| §2.3 AR paragraph, `eq:read-pos`, "98 of 400 never reach the tag" | CosyVoice 2 | R | Generalize the heads (or move to §3.1 as method machinery). Recompute coverage for all three. If attention is kept as motivation, report the CosyVoice 2 null (AUC 0.496). |
| §2.4 | Implications | R | Rewrite from D1–D4 outcomes; do not assume them. |
| §3 intro | Masked and AR framework | R | AR, discrete and continuous. |
| §3.1 masked paragraph, `eq:align`/`eq:window`/`eq:mask-masked` | OmniVoice | A | |
| §3.1 AR paragraph, `eq:window-cosy` | | R | Per-intervention timing (VoxCPM2), output unit. |
| `fig:overview` | Masked-only (has a TODO) | R | Redraw for AR with discrete and continuous heads (Figure 2). |
| §3.2 `eq:presence`, `eq:presence-ratio` | | R | Add the continuous form and the hedged score reading; CFG composition; sampling-chain position. |
| §3.2 confidence paragraph | OmniVoice | A | |
| §3.2 cost paragraph | | R | |
| §3.3 `eq:excite`, `eq:excite-mass` | | K/R | Scope per model; the motivation sentence cites masked divergence, so revise it; pre-bias claim. |
| §3.4 | Contrastive interpretation, Eqs. `relation`, `perturbation`, `interp` | K/R | Per-step, per-head qualification. Recompute or soften the CosyVoice 2 empirical links. |
| §3.5 `eq:combined`, Alg. `alg:decode` | | R | Continuous form; AR-only algorithm. |
| §4.1 | Models (OmniVoice, CosyVoice 2, VoxCPM2 ×2), subsets, hmm footnote, Track-2 TODO | R | Three primary models; Chatterbox description and categories; the hmm footnote goes to the appendix with OmniVoice; supplementary models listed. |
| §4.2 | Verifier, metrics, Out, UTMOS caveat, subjective on OmniVoice and CosyVoice 2 | R | Verifier order and control; subjective models change; correct the GPU name. |
| §4.3 Baselines | CFG ×2 (OmniVoice, VoxCPM2 ×2), best-of-N, Drama 3 / CosyVoice 3 | R | CFG ×2 applies only to VoxCPM2-NVV, and its row is missing. Decide on the trained references (CosyVoice 3 was removed from Table 1 but is still named in §4.3 and the licences). |
| §4.3 Implementation | OmniVoice S, γ, δ, K; AR δ | R | Three models' heads, δ, streams, velocity. |
| §4.3 Evaluation protocol | Ablations "on OmniVoice"; seeds and judge runs | R | Ablations move to primary models; state seeds and judge runs per model as coded (`run_tagged.sh`: SuperBench seeds 0–2, Track-2 seed 0, Track-2 seed 1 native for best-of-2). Describe the dev gate (`server_table.py gate`) if settings were selected with it. |

**Cross-references that break when the OmniVoice material moves:**
- `sec:window` and its masked equations (`eq:align`, `eq:window`, `eq:mask-masked`);
- `eq:confidence`, `eq:tag-share` (used in appendix "Schedule"), `fig:frame`, `fig:neglect` (§5.4 and appendix);
- `sec:attn-dynamics` and `sec:tag-influence` (cited from §3.1–3.3);
- `sec:impl-omni`, `tab:ablation` (OmniVoice), `tab:per-cat`;
- `sec:gains`, cited from §3.4.

---

## 4. Experimental organization

| Element | Supported now? | Missing data or inconsistency |
|---|---|---|
| **Table 1** (native / presence / excitation / both × 3 models × 2 sets) | Numbers are in the manuscript for all 24 cells of F1, WER, SIM-o and UTMOS. | No artifacts committed. Track 2 is single-seed. The Track-2 / SuperBench overlap is not removed. Chatterbox categories and counts are not in the paper. Chatterbox has no RTF; VoxCPM2's RTF needs a repeat; the GPU name is wrong. No significance tests computed. Verifier-order robustness is missing for all three (D5). Baseline rows: VoxCPM2-NVV best-of-2 empty, CFG ×2 missing. Best-of-2 exists for CosyVoice 2 and Chatterbox. |
| **Table 2** (subjective) | No. | Protocol written for OmniVoice and CosyVoice 2 (`eval_protocol.md` §4, appendix E). It must move to primary models. The largest UTMOS drops are Chatterbox (4.04 → 3.47 with both methods) and VoxCPM2-NVV. |
| **Table 3** (counterfactual, attention target, localization) | Not for the primary models under the new verifier. Old-verifier CosyVoice 2 runs exist: t3, p2t3e2 and window sweeps d0/d2/dur/global (`origin/main:results/README.md`). | Code gaps: the similar-tag counterfactual uses λ₂, implemented only for CosyVoice 2. On Chatterbox and VoxCPM2 a swapped-text x̄ needs `job["notag"]` set to the swapped text (small change). Random-tag and empty-text x̄ exist only in `ablate_omnivoice.py`. Attention-target overrides (previous or first word) exist only for OmniVoice (`control_omnivoice.py`). Window overrides (`job["gate"]`) exist only for CosyVoice 2 (`sweep_cosyvoice.py`). Suggest running Table 3 on one discrete and one continuous model (e.g. CosyVoice 2 + VoxCPM2-NVV), not all three. |
| **Figure 1** (motivation, diagnostics) | No. | Needs D1–D3. The current `fig_frame` and `fig_neglect` are OmniVoice and go to the appendix. |
| **Figure 2** (framework) | No. | `figures/overview.tex` is masked-only; redraw for AR. |
| **Figure 3** (recovery, regression) | Not yet. | D6: CPU only once the per-item predictions are committed. |
| **Algorithm 1** | Can be written now. | AR-only rewrite (see 1.4). |

**Implementation inconsistencies to resolve or disclose.**
1. **Presence timing:** r_t on VoxCPM2 versus r_{t−1} on CosyVoice 2 and Chatterbox (`voxcpm.py:15-16,202`; `cosyvoice.py:152-154`; `chatterbox.py:136-140`).
2. **Excitation scope:** all layers and heads on CosyVoice 2 and Chatterbox; `base_lm` only on VoxCPM2.
3. **x̄ cost:** lazy only on CosyVoice 2; Chatterbox and VoxCPM2 run x̄ at every step. This affects RTF comparisons.
4. **Type contrast:** CosyVoice 2 only, so `t3`, `p2t3e2` and `p2_sim` are not available on the other two.
5. **λ scale:**
   - Chatterbox adds the contrast before temperature 0.8 (effective λ/T);
   - CosyVoice 2's sampler has no temperature;
   - VoxCPM2 adds it in velocity space next to CFG-Zero*.
   - λ = 2 therefore means different things per model. State it, or tune λ on dev per model.
6. **Read-position selection:**
   - CosyVoice 2: all heads of 2 layers; artifact has 4 items, paper claims 27.
   - Chatterbox and VoxCPM2: 5 heads chosen by worst-case ρ.
   - VoxCPM2-NVV reuses the original model's heads.
7. **Judge config is stale:** `configs/superbench.yaml:166-167` still names qwen3.8-omni-flash, while Table 1 uses the local Qwen3-Omni-30B with audio first.
8. **Chatterbox `--hold`** (EOS suppression) exists. It is unused in Table 1 and must stay so, or be reported.
9. **Stop decision:**
   - excitation can change it on all three models (EOS logit, or VoxCPM2's stop head on the excited state);
   - presence can on the discrete models (EOS is in the contrasted distribution), but not on VoxCPM2.
   - This matters for the run-on analysis in Figure 3.

---

## 5. Proposed revised outline

1. **Introduction:** problem; data versus decoding; summary of the AR diagnostics (from D1–D4, hedged); the two
   methods; contributions.
2. **Background and diagnostics**
   - 2.1 Problem formulation: AR; output unit is a token or a patch; prediction is log-probabilities or a velocity;
     x̄, 𝒯, ℓ₀/v₀ and the CFG cases.
   - 2.2 How the model reads the text: alignment heads, read position, coverage and never-reach rates on all three
     models.
   - 2.3 Counterfactual sensitivity and locality (D1, D2) → Figure 1a–b.
   - 2.4 Conditioning signals and outcomes (D3, D4) → Figure 1c. Report null or mixed results as found.
3. **Method**
   - 3.1 Localization and scheduling: read-position window, δ, timing per intervention.
   - 3.2 Presence guidance: discrete and continuous forms, interpretation, CFG composition, cost.
   - 3.3 Attention excitation: bias, odds, scope per model.
   - 3.4 Contrastive interpretation: per-head identity and its limits.
   - 3.5 Unified rule → Algorithm 1 (AR, discrete and continuous) and Figure 2.
4. **Experimental setup:**
   - models (3 primary; OmniVoice, Ming and VoxCPM2 supplementary) and benchmarks;
   - verifier and its robustness checks; metrics;
   - baselines: best-of-N for all, CFG ×2 for VoxCPM2-NVV, Drama 3 as a trained reference;
   - implementation; protocol and statistics; subjective test.
5. **Results:** 5.1 Table 1 · 5.2 Table 2 · 5.3 Table 3 · 5.4 Failure recovery and regressions (Figure 3) · 5.5 Cost.
6. **Related work.**
7. **Conclusion and limitations.**
8. **Appendix:**
   - A: per-model implementation, from section 1 of this audit;
   - B: the masked-decoding variant and the OmniVoice analyses (`fig:frame`, `fig:neglect`, confidence), with the
     OmniVoice, Ming and VoxCPM2 results;
   - C: evaluation details (verifier, prompt order, control false positives, licences);
   - D: hyperparameters and head selection;
   - E: further ablations;
   - F: subjective protocol.

## 6. Order of work

| Priority | Item | Who |
|---|---|---|
| P0 | Commit the evidence for the three models: `results/table1/*`, per-item predictions for both orders, `windows`/`in_window`, the parity and head-selection outputs, timing. | intern |
| P0 | D5: verifier order robustness and control rate for the three models. | intern (judge only) |
| P1 | D1–D4 diagnostics (CosyVoice 2 first: its writers exist), then Chatterbox and VoxCPM2 hooks. | intern + code |
| P1 | Table 3 code gaps (swapped and random x̄, attention-target override, window override) on two models, then the runs. | code + intern |
| P2 | VoxCPM2-NVV best-of-2 and CFG ×2; Chatterbox and VoxCPM2 RTF; Track-2 overlap removal. | intern |
| P2 | Move the subjective test to the primary models. | protocol update + intern |
| Writing | Generalize the Section 2–3 math (1.4), rewrite Algorithm 1, the outline above. Narrative only after D1–D6. | writing pass |
