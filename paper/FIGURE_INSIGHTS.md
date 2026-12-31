# What the two diagnostic figures show

Working notes for Sections 2.2 and 2.3. All numbers are for CosyVoice 2 on the English tag subset of NVV-SuperBench (400 clips, 8 tags, 50 clips each). Chatterbox Turbo and VoxCPM2-NVV have not been measured.

## The argument in short

1. A tag pushes the model toward the right kind of sound, but too weakly. **Presence guidance** strengthens that push.
2. The model's attention passes over the tag and moves on to the next words. **Attention excitation** keeps it there longer.
3. Both matter for whether the sound is heard. In one model that also accounts for tag type, more NVV tokens at the tag and a longer stay at the tag each go with a higher chance of success (odds ×1.9 and ×1.8 per standard deviation, 400 native clips).

## Terms

- **NVV token:** an audio token more than three times as frequent in recorded laughs, coughs and sighs (VocalSound) as in CosyVoice 2's own speech away from any tag. A *speech token* is less than a third as frequent; the rest are *shared*.
- **At the tag:** in Figure 1(a), steps where the model reads the tag itself. In Figure 1(b), steps where it reads within two text tokens of it.
- **Heard:** the verifier (Qwen3.8-Omni-Flash) finds the sound at its intended place.

NVV tokens separate vocal sounds from speech, not one sound from another. On held-out recordings they make up 58% of laughs, 63% of coughs, 72% of sighs and 5% of speech. Do not call them "laughter tokens".

## Figure 1: the tag's push is too weak

File: `figures/fig_presence.{svg,pdf}`. Both panels use the same clips: laughter, cough and sigh (150), the sounds NVV tokens are defined from.

**(a) Predicted NVV tokens along the text** (mean probability, 95% bootstrap interval)

| | No tag | Native | With guidance |
|---|---|---|---|
| At the tag | 11% [9, 12] | 16% [14, 19] | 31% [28, 35] |
| Three or more text tokens away | 5–7% | 5–7% | 5–7% |

- **Local:** the three curves differ only within about one text token of the tag.
- **Weak:** the tag adds about 6 points natively.
- **Amplified in the same place:** guidance adds a further 15 points.

**(b) How often the NVV is heard, by the share of NVV tokens spoken around the tag** (native clips)

| Share of NVV tokens | under 5% | 5–10% | 10–20% | 20% and over |
|---|---|---|---|---|
| NVV heard | 40% | 48% | 60% | 80% |
| Clips | 40 | 33 | 52 | 25 |

- **When the model speaks few NVV tokens, the sound is usually missing.** The odds of hearing it rise 2.3 times per 10 points (logistic regression, z = 3.8).

Panel (b) is unguided speech only, so it diagnoses the model before the method. In guided speech the same trend is weaker (56%, 61%, 58%, 71% over the same bins; z = 1.6), so do not claim that tokens added by guidance raise success at the same rate.

### Does guidance produce more NVV audio?

Yes, but most of the audible gain is laughter. Same sentences, native against guided (one evaluation run):

| | NVV tokens at the tag (mean) | NVV heard | Fixed / broken |
|---|---|---|---|
| All 8 tags (400) | 3.3 → 4.9 (p < 0.001) | 213 → 236 (p = 0.04) | 68 / 45 |
| Laughter (50) | 6.4 → 11.9 (p < 0.001) | 32 → 47 (p = 0.001) | 17 / 2 |
| The other 7 tags (350) | 2.9 → 3.9 (p < 0.001) | 181 → 189 (p = 0.47) | 51 / 43 |

Tokens: Wilcoxon signed-rank test. Heard: sign test. NVV tokens rise in 222 clips and fall in 117.

A sentence the data supports: *Guidance increases the NVV tokens spoken at the tag (3.3 to 4.9 on average) and the share of NVVs heard (53% to 59%), with the largest effect on laughter (64% to 94%).* Add that the other tags do not improve significantly on their own. This is a result of the method, so it belongs in the results section.

**What it motivates:** amplify the difference between the predictions with and without the tag.

**Supporting evidence for acting only near the tag** (all 400 clips): removing the tag changes 20% of the next-token probability at the tag, and 5–6% six text tokens away. This holds for all 8 tags.

## Figure 3: attention drifts past the tag

File: `figures/fig_attention_layers.{svg,pdf}` (one example clip, `en_1412`; layers counted from 1)

- **Only some layers follow the text.** Layers 10, 12, 13 and 17 track the reading position almost perfectly (median correlation with time 0.96–0.99 over 50 laughter clips). Layers 1–8 barely do (about 0.1), and some late layers (21–23) follow it more faintly. DELTA-TTS (arXiv 2607.04140, Figure 3) shows the same pattern in CosyVoice 3.
- **Native:** in layer 12, attention crosses `[laughter]` weakly and has moved on to "sorry," by about 2 s.
- **With excitation:** it stays on the tag until about 3 s, then continues with the sentence.

Over the 50 laughter clips:

| | Native | With excitation |
|---|---|---|
| Audio tokens spent within one text token of the tag (median) | 32.5 | 43 |
| Tag's share of the attention on the sentence, mean over layers (48 clips) | 10% | 36% |
| Laugh heard | 32 of 50 | 47 of 50 |

- The clips where excitation lengthens the stay are mostly the ones that gain NVV tokens (rank correlation of the changes 0.67). NVV tokens rise in 37 clips and fall in 13.

**What it motivates:** add a constant bias to the attention on the tag while the model reads near it.

## What not to claim

- **Laughter drives most of the gain.** Over all 8 tags, NVVs heard rise from 213 to 236 of 400 (53% to 59%), with guidance and with excitation alike. Laughter alone accounts for 15 of those 23 clips. No other tag changes significantly:

  | Heard, of 50 | laughter | lipsmack | quick breath | hissing | sigh | breath | clucking | cough |
  |---|---|---|---|---|---|---|---|---|
  | Native | 32 | 24 | 25 | 31 | 26 | 32 | 18 | 25 |
  | Guidance | 47 | 30 | 29 | 33 | 27 | 32 | 18 | 20 |
  | Excitation | 47 | 31 | 26 | 33 | 25 | 34 | 15 | 25 |

- **Guidance raises the predicted NVV tokens for coughs, but not the spoken ones.** At the tag, predicted NVV tokens go from 19% to 37%, yet the guided speech contains about as many as before (median 7 to 6, share 16% to 18%), and the clips get shorter (median 180 to 163 audio tokens). Fewer coughs are heard (25 to 20 of 50; 9 fixed, 14 broken, p = 0.41). For laughter the spoken tokens do rise (median 5 to 11, share 13% to 24%), and so do the laughs heard. This fits panel (b): what counts is the tokens that are spoken. It remains an association.
- **Panel (b) does not extend to the other five tags** (breath, quick breath, lipsmack, hissing, clucking). There the heard rate is flat (44%, 65%, 52%, 54% over the same bins), as expected if NVV tokens do not describe those sounds.
- **Sighs barely respond:** predicted NVV tokens at the tag go 4%, 5%, 8%.
- **Say "drifts past the tag", not "skips the tag".** The reading position never lands on the tag in 98 of 400 native clips and in 105 of 400 with excitation, so excitation does not repair skipping.
- **The brighter tag row in Figure 3 is partly there by construction,** since excitation adds to exactly that attention. The evidence that it helps is the longer stay, the NVV tokens and the verifier's result.
- **The size of the tag's influence does not predict which clips fail** (AUC 0.53, where 0.5 is chance).
- **The links with success are correlations.** A sound that is present is partly made of NVV tokens. The guidance and excitation runs are the stronger evidence, because only the method changes.
- **OmniVoice findings do not carry over.** On CosyVoice 2 the tag barely lowers the top token's probability (0.338 to 0.330 at the tag) and guidance lowers it further (0.293). Removing the tag also changes the prediction about as much as swapping it (12.1% and 11.8% in the window), not three to six times more. Section 2.2 still states both older claims.

## Still open

- **Why the guided coughs end sooner,** although the model predicts more NVV tokens at each step.
- **NVV tokens for the other five sounds** would need recordings of those sounds.
- **Match with the evaluated audio.** The guided token counts come from a re-run with the same seed and settings. The native and excitation re-runs match the evaluated clips; the guided one could not be checked, because its audio is not on this machine.
- **The other two models** in the paper.

## Reproducing

```
python -m bench.influence_figure --out out    # Figure 1
python -m bench.attention_figure --out out    # Figure 3
```

The checks behind the other numbers are in `out/scripts/`, which git ignores.
