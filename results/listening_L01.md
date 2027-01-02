# Listening test: scores of listener L01

Preliminary, 2 January 2027. L01 judged the whole test: 240 clips for tag accuracy and 180 pairs for naturalness (3 models, 20 NVV-SuperBench utterances each, 4 settings). Every score below rests on this one listener.

| Model | Setting | Acc. ↑ | Pres. ↑ | Unreq. ↓ | CMOS ↑ [95% CI] | Fixed / broken |
|---|---|---|---|---|---|---|
| CosyVoice 2 | native | 0.15 | 0.15 | 0.00 | ref. | |
| | presence | 0.90 | 0.90 | 0.00 | +0.45 [+0.20, +0.75] | 15 / 0 (p < .001) |
| | excitation | 0.70 | 0.70 | 0.00 | +0.40 [+0.10, +0.70] | 11 / 0 (p < .001) |
| | both | 0.90 | 0.90 | 0.00 | +0.68 [+0.42, +0.95] | 15 / 0 (p < .001) |
| Chatterbox Turbo | native | 0.65 | 0.65 | 0.00 | ref. | |
| | presence | 0.95 | 0.95 | 0.00 | +0.25 [+0.00, +0.50] | 6 / 0 (p = .031) |
| | excitation | 1.00 | 1.00 | 0.00 | +0.50 [+0.25, +0.75] | 7 / 0 (p = .016) |
| | both | 1.00 | 1.00 | 0.00 | +0.60 [+0.25, +0.95] | 7 / 0 (p = .016) |
| VoxCPM2-NVV | native | 0.75 | 0.75 | 0.00 | ref. | |
| | presence | 1.00 | 1.00 | 0.00 | +0.25 [−0.05, +0.55] | 5 / 0 (p = .062) |
| | excitation | 1.00 | 1.00 | 0.00 | +0.15 [+0.00, +0.30] | 5 / 0 (p = .062) |
| | both | 1.00 | 1.00 | 0.00 | +0.35 [+0.15, +0.55] | 5 / 0 (p = .062) |

- **Acc.:** share of clips with the requested sound heard at its place. **Pres.:** heard at its place or elsewhere. **Unreq.:** an unrequested sound heard.
- **CMOS:** naturalness against native decoding of the same utterance, from −3 to +3. Each value has 20 ratings (19 for CosyVoice 2, both). The interval is a bootstrap over utterances, so it does not cover differences between listeners.
- **Fixed / broken:** utterances that gain or lose the sound at its place against native decoding, with an exact sign test.

## With all three listeners

L03 and L67 each judged 60 of the 240 clips (the same 60) and 60 of the 180 pairs. With their answers pooled in, a clip counts when most of its listeners agree, and the CMOS interval also resamples listeners.

| Model | Setting | Acc. ↑ | CMOS ↑ [95% CI] |
|---|---|---|---|
| CosyVoice 2 | native | 0.15 | ref. |
| | presence | 0.85 | +0.47 [−0.20, +1.40] |
| | excitation | 0.70 | +0.27 [−0.38, +0.66] |
| | both | 0.85 | +0.56 [−0.39, +1.06] |
| Chatterbox Turbo | native | 0.65 | ref. |
| | presence | 0.95 | +0.18 [−0.45, +0.60] |
| | excitation | 1.00 | +0.21 [−0.80, +0.69] |
| | both | 1.00 | +0.30 [−0.69, +0.79] |
| VoxCPM2-NVV | native | 0.80 | ref. |
| | presence | 1.00 | +0.35 [−0.02, +0.85] |
| | excitation | 1.00 | +0.18 [−0.06, +0.54] |
| | both | 1.00 | +0.15 [−0.60, +0.53] |

Accuracy barely changes, but every CMOS interval now includes 0. The CMOS gain is therefore not established beyond L01.

## Before using these numbers

- **One-sided result.** The methods fix 76 utterances and break none, over nine comparisons with native decoding.
- **Disagreement with the verifier.** On the 20 native CosyVoice 2 clips, L01 hears 3 sounds at their place; the verifier (Qwen3.8-Omni-Flash, run 1) finds 12.
- **Agreement with the other listeners.** On the 60 shared clips, L01 agrees with L03 on 85% and with L67 on 87%. L03 and L67 agree with each other on 82%.
- **Different design.** L01 heard each sentence in all four settings, while the paper's appendix on the subjective evaluation says that no listener hears a sentence twice.
- **To confirm:** whether L01 was blind to the settings and not involved in the paper, and what `marked` means in L01's build name (`23e3fdfc-marked`; the other two used `23e3fdfc`).
