# Evaluation protocol (draft for agreement)

Status: **agreed** (2026-12-25), **revised 2026-12-30** (see the box below, which overrides the rest of this doc
wherever they disagree). Items marked **[decide]** need a decision; items marked **[check]** are facts to verify before running.

> **Revision 2026-12-30: experimental scope**
>
> - **Framing:** single-trajectory inference-time interventions. No external verifier is used during synthesis.
> - **Primary models:** CosyVoice 2, Chatterbox Turbo, VoxCPM2-NVV. OmniVoice, Ming and the original VoxCPM2 are
>   supplementary. Primary scope: localized inference-time control of NVV realization in autoregressive TTS, over
>   discrete and continuous representations.
> - **Table 1:** the three models × {native, presence, excitation, presence + excitation}, on both test sets. Columns:
>   F1, WER, SIM-o, UTMOS, RTF. No baseline rows.
> - **Table 2:** subjective evaluation on all three models: 240 tag-accuracy clips in 4 versions, 180 CMOS pairs in 3
>   versions. Section 4 below stays the protocol, scaled from two models to three.
> - **Table 3:** ablations; design and models under discussion. **Launch no new ablations.**
> - **Appendix:**
>   - CFG scaling, as a supplementary control where the model's CFG sees the text (of the primary models, only
>     VoxCPM2-NVV);
>   - additional checkpoints (OmniVoice, Ming, VoxCPM2);
>   - sensitivity analyses, per-category results, detailed evaluation protocols.
> - **Removed from the manuscript and the experimental scope, appendix included:**
>   - best-of-N, every N, including best-of-2;
>   - Fish Audio Drama 3 and CosyVoice 3.
> - **Kept internally:** existing results and code for all of these are preserved (`bench/best_of_n.py`,
>   `bench/best_of_2_table.py`, `bench/backends/cosyvoice3.py`, the Drama 3 path in `bench/run_baseline.py`, and their
>   outputs). No further best-of-N runs.
> - **Superseded below:** everything in §2.4 and §3 about best-of-N and the reference systems; native seeds 3–7
>   (they existed only for best-of-N); the OmniVoice-only ablation table; the four-model list in §2.2.
> - Status by item and the diagnostics plan: `bench/manuscript_audit.md`.

Contents:
0. Why the current experiments are weak
1. Closest prior work (affects positioning and baselines)
2. Objective evaluation: test sets, models, configurations, baselines, evaluators, statistics
3. Tables and run matrix
4. Subjective evaluation (full listening-test protocol)
5. Code work needed
6. Facts to verify before running
7. Decisions to agree on
8. Order of work

---

## 0. Why the current experiments are weak

- **OmniVoice is at its ceiling.** It misses only 12 of 132 tags without guidance, so each method gains about 9
  items. A different seed alone moves base from 136 to 142 of 150 (first judge run), which is as large as the gain.
- **CosyVoice 2's presence gain is not significant by item** (p = .19). Only excitation's is (p = .021).
- **The combined row is p2t3e2** (λ=2, plus a similar-tag contrast with λ′=3, plus b=2). That is not the unified rule
  of Section 3.5, and no clean λ=2, b=2 run exists.
- **Baselines are thin.** The only baselines are native decoding and resampling: no trained NVV
  system.
- **One evaluator, weakly validated.** F1 comes from a single LALM judge. On the 30-clip listening test it agrees
  with the listeners' majority on only 20 clips (κ 0.31). That test had 10 utterances, and its listener count is
  not recorded.
- **The paper's 3-seed and 3-judge-run numbers are not in `results/`.** Only judge run 1 and base seed 1 are there.
- **Only one test set**, and only two models.

---

## 1. Closest related work

- **TCG** ("Where More Than Which: Distilling Tag-Contrastive Guidance for Non-Verbal Vocalizations", Hu, …, Chng;
  arXiv 2611.35660, 26 Nov 2026; a preprint, not peer-reviewed). **Ignored in the paper:** not cited, no baseline, no runs,
  no comparison (the supervisor's decision). It stays here only as background (some Track-2 facts below come from it).
  Since it is not cited, the paper should avoid claiming to be the first to use tag-contrastive guidance.
  - Context, for us: global tag-contrastive guidance on VoxCPM2's velocity (tag deleted or swapped for a fallback),
    then distilled into the model.
  - Our similar-tag contrast (`t3`, `p2t3e2`) was already in the repo on 2026-11-17 (a17db17), before TCG was posted.
- **P-LCG**: Phrase-Localized Language-Contrastive Guidance (`lee2026plcg`, already cited). A training-free localized
  contrast with an attention-derived mask, for accent control. Our window table already uses its mask on OmniVoice.

---

## 2. Objective evaluation

### 2.1 Test sets (two)

**A. NVV-SuperBench, English tag-based** (current).
- One tag per sentence. Each model is scored on the types its tags cover:
  - OmniVoice: 4 types, 132 items;
  - CosyVoice 2: 8 types, 400 items;
  - VoxCPM2-NVV: 6 types, 300 items (breath, laugh, cough, hiss, sigh, lipsmack);
  - Dia: laugh, sigh, cough (150 items), plus any of sniff, burp, hum, sneeze the benchmark has **[check]**.
- **Dia and the dev set.** Dia's other tags (chuckle, exhale, gasp, groan, inhale, clears throat) are exactly the
  types our dev set is built from (`bench/make_dev.py` asserts dev ∩ reported = ∅). **[decide]** Either leave those
  types out of Dia's items (recommended, keeps the dev set clean), or remake the dev set without them.

**B. NVVSpeech Challenge 2026, Track-2 English test set** (new; also used by TCG).
- **Source:** HF dataset `NVVSpeech-Challenge/NVVSpeech-Challenge-Track2-Test-Set`. Gated: you need an institutional
  email and a stated research purpose. License CC-BY-NC-4.0. Challenge paper: arXiv 2610.16076.
- **Content:** 800 English text prompts (plus 800 Chinese), as `test_set.jsonl` with `{"id", "text"}`.
  - Bracketed lowercase tags, e.g. `[laugh]`, `[throat clearing]`.
  - **One or more tags per sentence.**
  - **No reference audio**: we use our two fixed voices, as on SuperBench.
- **Classes (16):** breath, sniff, laugh, cry, cough, throat clearing, sneeze, sigh, gasp, snore, yawn, hum, moan,
  hiss, lipsmack, burp. Per-class counts are not stated (TCG says about 100 tags per class) **[check]**.
- **Coverage per model:**
  - OmniVoice: laugh and sigh only;
  - CosyVoice 2: breath, laugh, cough, sigh, hiss, lipsmack;
  - Dia: about 9 (laugh, sigh, gasp, cough, throat clearing, sniff, sneeze, hum, burp);
  - VoxCPM2-NVV: up to all 16.
- **Risk 1, overlap.** The HF card names NVV-SuperBench as its source. Check sentence overlap with SuperBench
  before calling it independent; drop overlapping sentences if there are any **[check]**.
- **Risk 2, several tags.** Our code assumes one tag per sentence. **[decide]** Either (a) use the single-tag
  sentences only (TCG reports 1,366 single-tag sentences over both languages), or (b) implement one window per tag
  (the union of the masks; excitation biases each tag's tokens inside its own window). Recommended: (a) for the
  main table, (b) only if time allows.
- **Dropped: NV-Bench** (arXiv 2603.15352, TCG's other external set). Its paper gives no download link, and its demo
  page (nvbench.github.io) returns 404.

### 2.2 Models (four)
| model | paradigm | output | text conditioning | native CFG on text | our methods apply as |
|---|---|---|---|---|---|
| OmniVoice | masked generative, 32 steps | discrete multi-codebook | in-sequence | yes (γ=2) | as in Section 3 |
| CosyVoice 2 (0.5B) | autoregressive LM + flow matcher | discrete | in-sequence | no (CFG is in the flow matcher, which sees no text) | as in Section 3 |
| Dia-1.6B | autoregressive, encoder–decoder | discrete DAC codes (delay pattern) | cross-attention | yes **[check]** | as in Section 3 (log-prob contrast); excitation on cross-attention |
| VoxCPM2-NVV (Track-2 baseline) | autoregressive over 160 ms patches + local diffusion | continuous | in-sequence LM | yes (w=2) | presence on the **velocity**, as TCG does; excitation on the LM's attention to text |

- **VoxCPM2 version.** Use the challenge's Track-2 baseline (VoxCPM2 fine-tuned on NVV data; gated on HF) rather than
  base `openbmb/VoxCPM2`. It is the challenge's own NVV model and covers the Track-2 classes, while base VoxCPM2 has
  only laugh and sigh tags among our types.
- **Consequence for Section 3.** With VoxCPM2, the score c is "the model's prediction (log-prob for discrete
  tokens, velocity for continuous ones)". The method section must say so when we write.
- **Payoff.** Three output types (masked discrete, AR discrete, AR continuous), which makes the "general methods"
  framing credible.
- **Priority.** Dia first (it fits the formulation as written), VoxCPM2 second.

### 2.3 Our configurations
- **native:** each model's released inference settings.
- **presence:** λ=2.
- **excitation:** b=2.
- **presence + excitation:** λ=2, b=2, clean, i.e. the rule of Section 3.5 with no similar-tag term. This replaces
  p2t3e2 in the main table. p2t3e2 moves to the guidance ablation.
- λ, b, K and δ stay fixed in advance (set in the Vietnamese pilot, confirmed on the dev set). New models use the
  same λ and b. K and δ are set per model by the same rule as now (K: early steps, where applicable; δ: one text
  token for AR models) **[decide]** for Dia and VoxCPM2.

### 2.4 Baselines that do not use our methods

**Training-free, on the same model** (inside each model's block of the objective table):
- **stronger CFG:** 2× each model's default scale in Table 1, 1.5× in the appendix (OmniVoice, Dia, VoxCPM2;
  CosyVoice 2's CFG sees no text, so not applicable);
- **best-of-N:** per utterance, the best of native seeds 0…N−1.
  - **Selector: the verifier.** One judge run picks a seed it judges a hit (seed 0 if both or neither); two further
    runs score the pick, so selection and scoring never share a run. It is stronger than any selector usable at
    synthesis time, which keeps the comparison conservative.
  - Table 1 shows **N=2**. It is the smallest N, and it already doubles the cost, more than either method adds.
  - The appendix shows N ∈ {2, 4, 8}. This answers "why 2, not 4 or 8".
  - SuperBench only for N > 2; Track-2 gets N=2 (needs native seed 1 there);
- **P-LCG's localized contrast:** already run on OmniVoice (window table); optional for the others.

**Trained NVV systems, run as released, without our methods** (bottom block of the objective table, or a small
separate table):
- VoxCPM2-NVV native (already a row in its own block);
- Fish Audio Drama 3 (covers all 16 Track-2 classes; already supported by `bench/run_baseline.py`);
- CosyVoice 3 (in TCG's comparison) **[check]** availability and tags.
- Each is scored only on the types it covers. We compare it with our guided models **on the shared items only**,
  so the comparison is like for like.
- These rows answer the reviewer question "how does a training-free method compare with a model trained for NVVs?"

### 2.5 Evaluators and metrics

**Tag realization: one judge, validated by people.**
1. **Primary: the NVV-SuperBench judge protocol.** The benchmark's own prompt, format checks and scoring script,
   unchanged (`bench/qwen_judge.py` runs its `predict_nvc.py`), with Qwen3.8-Omni-Flash (Alibaba Model Studio API)
   answering in place of Gemini 2.5 Pro.
   - Known weaknesses: a hosted model (it can change, so pin the version and record the dates); it is told the
     target tag and the text (so it could be primed); it was the only evaluator.
   - It is run 3 times. An item is realized if at least 2 runs agree.
2. **No second evaluator** (supervisor's decision). The challenge's Track-1 recognizer was considered and dropped to
   keep the setup simple. The judge is validated by the listening test (judge–human κ and the priming check by
   configuration, Section 4.6).
3. **FlexSED is dropped** (supervisor's decision): not a selector, not a judge check. The Chinese appendix (scored
   only by FlexSED) and the examples figure (which plots FlexSED) are gone. One mention stays in the dev-set
   paragraph, because that is how λ and b were checked.

**Metrics reported:**
- **P, R, F1** (the 2-word collar F1 is the headline metric), plus the **hit / off / other / none** split per item
  and **NTD** (normalized position error, from the same benchmark script).
  - Not reported: Coverage and CA-F1. They are constant across configurations within a model.
  - Why F1 alone is not enough: P is what shows presence guidance adding unrequested sounds (the "hmm" on CosyVoice
    2), and the split separates "misplaced" from "absent".
- **WER:** Whisper large-v3 against the untagged text (benchmark normalization, capped at 100% per clip).
  - **[check]** whether guided clips get WER partly because Whisper writes NVVs out as words ("haha", "s-s-s"). Count
    such words in the Whisper transcripts near the tag (a short script).
- **SIM-o:** WavLM-large ECAPA-TDNN against the reference voice.
- **UTMOS22**, plus **DNSMOS P.835 OVRL** (new; the quality metric this line of work reports, e.g. NV-Bench).
  UTMOS is trained on plain speech and penalizes NVVs, so claims about naturalness rest on the listening test's
  CMOS.
- **Out:** change outside the window (ablation tables).
- **RTF:** on one RTX 5070 Ti, with the same machine and session for all rows of a model.

### 2.6 Seeds, judge runs, statistics
- **Main rows** (native, presence, excitation, presence + excitation; SuperBench): seeds 0, 1, 2 × 3 judge runs.
- **All other rows of the objective table** (baselines, reference systems, the Track-2 block): seed 0 × 3 judge runs.
- **Ablation rows:** seed 0 × 1 judge run.
- **Reported:**
  - F1 as the mean over judge runs (and over seeds for the main rows) ± s.d.;
  - an item-bootstrap 95% CI on ΔF1 against native;
  - per item, the hit rate over the seed × run draws, compared with native by a paired Wilcoxon test;
  - fixed/broken counts with an exact sign test (as now).
- Hyperparameter sweeps are reported as **sensitivity**, never used to select values.

---

## 3. Tables and run matrix

Status key: **E** = already run (judge run 1 in `results/nvv_pred/`, unless noted); **P** = in the paper but its
outputs are not in `results/`; **N** = new.

### Table 1: objective results (one table, full width)
In the paper: one block per model (rows below). Columns: SuperBench F1, WER, SIM-o, UTMOS | Track-2 F1, WER, SIM-o,
UTMOS | RTF. No appendix result tables (supervisor's decision, 2026-12-25): P, R, NTD, DNSMOS, CFG ×1.5 and the
shared laugh/sigh comparison are not tabulated. Best-of-N for N ∈ {4, 8}, the trained systems against our models on
laugh and sigh, and the per-utterance outcomes are given in the text where needed. Still compute them all.

**SuperBench, per model.**

| row | OmniVoice | CosyVoice 2 | Dia | VoxCPM2-NVV |
|---|---|---|---|---|
| native s0 | E | E | N | P (unguided run, removed from the paper; not in `results/`) |
| native s1–s2 | E (s1) / N (s2) | N | N | N |
| presence s0–s2 | E s0 / N | E s0 / N | N | N |
| excitation s0–s2 | E s0 / N | E s0 / N | N | N |
| presence + excitation s0–s2 (clean) | N | N | N | N |
| CFG ×2 (Table 1), ×1.5 (appendix) | N | n/a | N | N |
| best-of-2 / 4 / 8 (needs native s3–s7) | N (s3–s7) | N (s3–s7) | N (s3–s7) | N (s3–s7) |

**Track-2 English, seed 0, per model:** native, presence, excitation, presence + excitation: all **N**.

**Reference systems** (shared items only; both test sets): Drama 3 **N** (supported by
`run_baseline.py`), CosyVoice 3 **N**.

Judge: 3 runs on every row.

### Table 2: subjective results
Rows: model × {native, presence, excitation, presence + excitation}. Columns: human tag accuracy, present, unrequested,
CMOS vs native (± CI). Footnote: listeners, ratings per clip, Fleiss' κ, judge–human κ. Protocol: Section 4.

### Table 3: ablations (one table, OmniVoice only; SuperBench; seeds 0–2; 1 judge run each)
Supervisor's decision (2026-12-25): one single-column table, OmniVoice only. Columns: F1, WER, SIM-o, Out. Three
seeds, because OmniVoice is at its ceiling (12 misses of 132), so one seed cannot separate the variants. Its runs
take minutes.

| group | rows (first row = ours) |
|---|---|
| presence guidance | ours (λ=2, x̄ = no tag) · x̄ = similar tag · x̄ = random tag · x̄ = empty text (local CFG) · all 32 steps |
| attention excitation | ours (b=2, tag, steps 1–8) · bias on the previous word · bias on the first word · steps 9–32 · steps 25–32 |
| window (presence + excitation together) | ours (δ=0.3 s) · global · attention mask (P-LCG) |

**Sensitivity, not tabulated:** λ ∈ {1, 4}, b ∈ {1, 4}, δ ∈ {0, 0.6 s} on OmniVoice (one sentence in Section 5.3 and
in Appendix "Hyperparameters and sensitivity").

**Appendix ablation table on CosyVoice 2** (seed 0, 1 judge run; F1, WER, SIM-o), about 11 runs:
- native (exists);
- window, both methods together: ours (layers 11 and 16, δ = 1) · read position from all layers · duration window ·
  δ = 0 · δ = 2 · global;
- presence: ours (λ = 2) · x̄ = similar tag · **λ = −2** (sign flip);
- excitation: ours (b = 2) · bias on the previous word · **b = −2** (sign flip).
The sign flips should push F1 below native, which is direct evidence for the mechanism.

**Appendix per-category table:** F1 per category on SuperBench for native, presence, excitation and presence +
excitation (no new runs).

Appendix layout (2026-12-25): A Implementation details (per-model paragraphs moved from Section 4) · B Evaluation
details (subsets, verifier and scoring, best-of-N, RTF, licenses, compute) · C Hyperparameters and sensitivity ·
D Additional results (per-category, CosyVoice 2 ablations, the speed-up paragraph) · E Subjective evaluation. The
examples figure is gone; examples go on the project page.

Existing OmniVoice seed-0 runs (E): p2, p2_all, e2, e2_prev, e2_first, e2_late (9–32), e2_from24 (25–32). New: the
counterfactual rows, the window rows on the combined method, the sweeps, and seeds 1–2 of everything.

**[check]** The window-table runs (δ sweep, global, sources, both models) and the 3-seed / 3-run outputs are reported
in the paper but are not in `results/`. Find them, or rerun.

### Rough size
Excluding the window-table reruns:
- Table 1 SuperBench: about 13 OmniVoice, 12 CosyVoice 2, 17 Dia and 17 VoxCPM2 runs;
- Track-2: about 20;
- reference systems: about 6;
- ablations: about 13 OmniVoice rows × 3 seeds, 6 sweep runs, and 1 CosyVoice 2 run.

OmniVoice runs take minutes (RTF 0.15); a CosyVoice 2 run is roughly 45–60 min (RTF ~1). Dia's and VoxCPM2's RTF on
the 5070 Ti are not measured yet; VoxCPM2 unguided was 1.15.

---

## 4. Subjective evaluation

The test measures two things:
- **Part A, human tag accuracy.** Is the requested sound present at its place? This is the human counterpart of F1,
  and the same answers validate the judge (judge–human κ).
- **Part B, CMOS.** How natural is each method's clip compared with native decoding of the same item?

**Not collected:**
- **SMOS:** SIM-o moves by at most 0.02 between configurations, so listener time is better spent on A and B.
- **The absolute 1–5 MOS of the first test:** its ratings were low and tracked whether the listener heard the sound
  (2.49 when heard, 1.65 when not), so it mixed naturalness with accuracy. CMOS separates the two.

### 4.1 What goes into the set
- **Models:** OmniVoice and CosyVoice 2 only (supervisor's decision, 2026-12-25).
- **Configurations:** native, presence, excitation, presence + excitation, all **seed 0**, the same clips as Table 1.
- **Test set:** SuperBench English items only. **[decide]** whether to add Track-2 items.
- **Sampling:** 20 items per model, spread as evenly as possible over the types listeners can judge.
  - Drawn at random within each type with a fixed seed, **not by outcome**. Write the seed here.
  - The same items serve every configuration.
  - An item enters only if all four configurations were synthesized and judged 3 times.
- **Types left out:**
  - already out: `hmm` (the model reads it as a word), `hiss` and `clucking` (listeners could not judge them in the
    first test);
  - candidates after the pilot: `lipsmack`, and `breath` vs `quick_breath`;
  - rule: drop a type if pilot agreement on Q1 is poor (Fleiss' κ < 0.4) or more than 30% of answers are "not sure".
- **Size:**
  - Part A: 2 models × 20 items × 4 configurations = **160 clips**;
  - Part B: 2 × 20 × 3 comparisons (each method vs native) = **120 pairs**.
- **Audio** (prepared by the builder, never by hand):
  - loudness matched to RMS −23 dBFS, peak < 0.99 (as `bench/make_listening.py` does now);
  - resampled to 24 kHz 16-bit mono (Dia and VoxCPM2 do not output 24 kHz);
  - no trimming or other editing;
  - random clip names; the key is kept apart from the pages.

### 4.2 Design: who hears what
- **Part A, Latin square.** Each listener hears each sentence once, so they judge clips rather than compare them.
  - 4 versions; in version v, item k gets configuration (k + v) mod 4.
  - Each version: 40 clips, 10 per configuration.
  - **5 listeners per version** (odd, so no ties) → 20 listeners.
  - Random order per listener.
- **Part B, balanced the same way.**
  - 3 versions; in version v, item k gets comparison (k + v) mod 3: native vs presence, vs excitation, or vs
    presence + excitation.
  - Each version: 40 pairs.
  - Native is A in half the pairs, B in the other half, at random. The sign is flipped at analysis so that
    positive means the method is more natural.
  - At least 6 listeners per version (with 20 listeners: 7, 7, 6).
- **Session:**
  - Part A: about 3 min practice + 40 × ~20 s ≈ 15 min.
  - Part B: 40 × ~25–30 s ≈ 20 min.
  - A first, then B, with a break between, so that A's "look for the sound" doesn't prime B.

### 4.3 Practice, attention checks, pilot
- **Practice page** (before Part A, not scored): one clear example per type in the version, plus one clip with no
  sound. The clips come from outside the test items, were checked by ear, and were judged a hit in all 3 runs. The
  page shows the right answer after each one.
- **Attention checks** (not reported as results):
  - Part A, 4 per version: 2 clips with an unmistakable sound at its place, and 2 synthesized from the text
    without the tag (checked by ear to contain no NVV) but shown with a tag. The right answer for those is "not
    there".
  - Part B, 3 per version: a clip paired with itself (expected rating 0).
- **Exclusion rules, fixed now:**
  - failing 2 or more of the 4 Part A checks drops the listener from Part A;
  - rating 2 or more of the 3 identical pairs at |rating| ≥ 2 drops them from Part B.
  - Recruit 24 to keep 20, and report the exclusions.
- **Pilot:** 3 listeners, about 40 Part A clips covering every type, and 20 Part B pairs.
  - Use it to decide the dropped types, check timing, and fix wording.
  - Pilot answers are not used, and pilot listeners don't take the main test.

### 4.4 Listeners and sessions
- **Who:** native or fluent English speakers, with self-reported normal hearing, wearing headphones in a quiet
  room. Nobody on the project.
- **Recruitment:** **[decide]** college students (as in the first test) or a paid crowdsourcing panel (needs budget).
  Follow the institution's consent and payment rules.
- **Roster:** anonymous ID, native/fluent, headphones, date, Part A version, Part B version, excluded (and why).
  - Personal details stay off the repo; answer files carry anonymous IDs only.
  - **Record the listener count** (it is missing for the first test).
- **Delivery:** each version is a self-contained `index.html` + `audio/`, as now. It works offline and saves
  answers in the browser.
  - The listener enters their ID, finishes, clicks "Download answers", and sends back `answers_<id>.csv`.
  - Replay is unlimited, and going back is allowed.

### 4.5 Questions (exact wording)

**Part A.** The sentence is shown with the tag highlighted, e.g. "… charges straight at the glass door.
**[laughter]** He didn't even slow down." Instructions (as in `bench/listening_template.html`):
> Each clip is a sentence spoken by a speech model. The text shows a sound in brackets, such as [laughter], at the
> place where the speaker was asked to make it. Judge each clip on its own. Use headphones in a quiet room. Play a
> clip as often as you like.

- **Q1 (required). Is the bracketed sound there?** at its place (next to the bracket, give or take a word or two) /
  elsewhere in the clip / not there / not sure.
- **Q2 (required; was optional). Do you hear any other non-verbal sound the text does not ask for?** yes / no.
- The current page's optional 1–5 naturalness question is removed.

**Part B.** The sentence is shown **without** the tag, so the rating is about naturalness, not about whether the
requested sound is there. **[decide]** keep this, or show the tagged text.
> Both clips say the same sentence in the same voice. Either clip may contain a non-verbal sound, such as a laugh or
> a sigh. **Compared with A, how natural does B sound?** Judge the whole clip, including any such sound.

Scale: −3 much worse · −2 worse · −1 slightly worse · 0 about the same · +1 slightly better · +2 better · +3 much
better.

### 4.6 Scoring
**Part A**, per clip, over the listeners kept:
- **hit** if more than half chose "at its place" ("not sure" counts as not a hit; a tie after exclusions counts as
  not a hit);
- **present** if more than half chose "at its place" or "elsewhere";
- **unrequested** if more than half answered yes to Q2.

Reported per model × configuration: **human tag accuracy** (the share of hits), the present rate and the unrequested
rate.

Tests:
- per model, method vs native: an exact sign test on the items fixed and broken (the same test as the objective
  protocol);
- pooled: a mixed-effects logistic regression,
  `at_place ~ configuration * model + (1 | listener) + (1 | item)`;
- 95% CIs by bootstrap over items.

Listener agreement: Fleiss' κ on Q1 (three categories; "not sure" left out), per model and per type.

**Part B:**
- **CMOS** per model × method = the mean sign-normalized rating, with a 95% CI from a bootstrap over both items and
  listeners.
- Test: Wilcoxon signed-rank on per-item means against 0.
- Identical-pair checks are left out of everything.
- Optional: CMOS split by whether the method's clip was a human hit in Part A.

**Judge validation** (from Part A, no extra listening):
- Judge verdict = hit in ≥ 2 of 3 runs (already in `key.csv`); human verdict = as above.
- Report Cohen's κ, raw agreement and the 2 × 2 confusion matrix, per model and overall.
- **Priming check:** the rate of judge-hit / human-miss clips per configuration. A judge lenient on guided clips
  would show a higher rate for them than for native.

### 4.7 Reporting
- **Table 2** as in Section 3.
- **Appendix:**
  - instructions verbatim and a screenshot of each page;
  - roster counts;
  - exclusions;
  - per-type agreement;
  - the judge–human confusion matrix;
  - attention-check pass rates.

---

## 5. Code work needed

1. **Clean presence + excitation:** add a `p2e2: [2, 0, 2]` setting to `configs/superbench.yaml` (config only).
2. **Baselines on our models:**
   - CFG scale override (OmniVoice `gen_config.guidance_scale`, Dia, VoxCPM2);
   - a best-of-N selector over existing seeds (judge run 1 selects, runs 2–3 score), as a script.
3. **Dia hooks** (`src/tagguide/dia.py`):
   - a second encoder pass and decoder stream for x̄;
   - an attention bias on the tag's encoder positions in cross-attention;
   - a read position from cross-attention (layer choice checked on dev sentences, as for CosyVoice 2);
   - interaction with Dia's native CFG.
4. **VoxCPM2 hooks** (`src/tagguide/voxcpm.py`):
   - presence guidance on the diffusion head's velocity, combined with its CFG;
   - an attention bias in the LM;
   - a read position from LM attention.
5. **Track-2 loader:** read `test_set.jsonl`, map its tags to each model's native tags, find single-tag sentences,
   and check overlap with SuperBench. Optional: multi-tag windows.
7. **DNSMOS** in `bench/quality.py`.
8. **Listening tooling** (Section 4):
   - extend `bench/make_listening.py`: models and settings from the CLI, `--per_model`, Latin-square versions,
     24 kHz, practice and checks, Q3 removed, Q2 required;
   - new `bench/make_cmos.py` + `bench/cmos_template.html`;
   - new `bench/listening_report.py`, which writes `results/listening.md` and a LaTeX table.
   - Folder layout: `<eval>/listening/{A_v1..A_v4, B_v1..B_v3}/` for listeners, `<eval>/listening/keys/` (never sent),
     `results/listening/raw/` (anonymous answers).
9. **Everything into `results/`:** all judge runs, all seeds, and the window-table outputs.

---

## 6. Facts to verify before running
- Track-2: overlap with SuperBench; per-class counts; how many English sentences have a single tag; the tag mapping
  for each model.
- Dia: that its CFG conditions on text; its tag list against the SuperBench and Track-2 types; its RTF.
- VoxCPM2-NVV: gated access granted; its tag list; where its CFG and attention to text sit in the code.
- Drama 3 and CosyVoice 3: weights or API available; licenses; tag lists.
- Judge: pin the Qwen model version; log dates.
- From earlier TODOs:
  - the `OMNIVOICE_CKPT` override was unset for every English run;
  - the OmniVoice window range (16–124 in the appendix vs 16–68 in the probe);
  - the first test's listener count;
  - whether CosyVoice 2's flow-matcher CFG sees no text.

## 7. Decisions to agree on
1. Track-2: single-tag subset only, or implement multi-tag windows.
2. Second evaluator: dropped (decided).
3. Baselines (decided): one stronger-CFG row (×2) and one best-of-N row (N=2, verifier selector) in Table 1, with the
   others in the appendix; plus the reference systems Drama 3 and CosyVoice 3. Tag repetition was dropped.
4. Dia: leave dev-set types out of its items, or remake the dev set.
5. K and δ for Dia and VoxCPM2.
6. Listening test: students or a paid panel; 20 items per model; plain or tagged text in Part B; Track-2 items in
   or out.
7. Scope if time runs short: Dia before VoxCPM2; Track-2 on all models before the reference systems.

## 8. Order of work (intern)
1. **Today:** request access to the Track-2 test set and the Track-2 baseline (VoxCPM2-NVV),
   all gated. Find the missing outputs (judge runs 2–3, seeds 1–2, window-table runs) and put them in `results/`.
2. OmniVoice and CosyVoice 2: clean p2e2 (seeds 0–2), seeds 1–2 for native/presence/excitation, native seeds 3–7, all
   judged 3 times.
3. CFG ×1.5/×2 on OmniVoice; best-of-N selection on OmniVoice and CosyVoice 2 (a script over the native seeds).
4. Dia hooks, then its runs; then VoxCPM2 hooks and runs. Native runs first.
5. Track-2 runs on all models; the reference systems.
6. Ablation rows (Table 3, OmniVoice) and the one CosyVoice 2 duration-window run.
7. DNSMOS scoring over everything.
8. Listening test: tooling → pilot → freeze this doc → main run → report.

Done (2026-12-25): placeholder Tables 1–4 and the appendix tables are in the paper (Section 5, Appendices C–F), and
Section 4 matches this protocol. Next: the runs, then writing with the numbers filled in.
