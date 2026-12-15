# Baseline TTS models on NVV-SuperBench: how to reproduce the rows

This guide covers running three TTS models on the English tag-based part of NVV-SuperBench and scoring them:
VoxCPM2 (two checkpoints), Dia and Fish Audio Drama 3. They are run unguided, as context rows for the results table.
Everything runs with this repository's code, so the numbers match the guided OmniVoice and CosyVoice 2 rows
computed the same way.

What you hand back is one folder, `out_baselines/`, holding the clips, the judge's verdicts, WER and SIM-o per clip,
timings and the summary table (step 6).

## 1. What you need

- **GPU.**
  - VoxCPM2 and Dia: one CUDA GPU with 16 GB or more (both use under 10 GB).
  - Drama 3: an H100, L40S or other GPU of compute capability 8.9 or higher with 48 GB or more (FP8 experts), or an
    80 GB A100. A 40 GB A100 cannot load it.
- **Disk.** About 15 GB for VoxCPM2 and Dia weights, about 45 GB for Drama 3, and a few GB of clips.
- **Judge API key.** An Alibaba Model Studio (DashScope) key with access to `qwen3.8-omni-flash`. The judge makes
  one call per clip: 1,450 calls for all four rows (100 + 300 + 650 + 400).
- **Software.** Python 3.10 to 3.12, git and ffmpeg. Each model gets its own virtual environment, because their
  torch and transformers pins conflict.

## 2. Code and data

    git clone https://github.com/nhakanasi/nvv-tag-guidance.git
    cd nvv-tag-guidance
    git clone https://github.com/lmxue/NVV-SuperBench third_party/NVV-SuperBench
    git -C third_party/NVV-SuperBench checkout 70321c8
    cp .env.example .env        # then set QWEN_API_KEY in .env (see step 5)

- **Items.** `third_party/NVV-SuperBench/dataset/nvbench_data_en.json` holds the benchmark's English items. Each item
  has an `id`, a `text_with_mark` with one inline `<type>` marker where the NVV belongs, and `non_verbal_events`
  (the type). The judge script also comes from this checkout (`evaluation/objective_evaluation/...`), so clone it
  whole, not only `dataset/`.
- **Reference voices.** `refs/female.wav` and `refs/male.wav`, with their transcripts in `refs/*.txt`, are
  committed. Every item clones one of them: female for odd item ids, male for even ones. Use the committed files
  rather than regenerating them.
- **Tag maps.** `configs/superbench.yaml` maps each benchmark type to each model's native tag. A model only runs on
  the types it has a tag for, which is the benchmark's coverage rule:

| Row (`--model`) | Checkpoint | Types: native tag | Items |
|---|---|---|---|
| `voxcpm` | `openbmb/VoxCPM2` | laugh `[laughing]`, sigh `[sigh]` | 100 |
| `voxcpmnv` | `NVVSpeech-Challenge/NVVSpeech-Challenge-Track2-Baseline` | breath `[breath]`, laugh `[laugh]`, cough `[cough]`, hiss `[hiss]`, sigh `[sigh]`, lipsmack `[lipsmack]` | 300 |
| `dia` | `nari-labs/Dia-1.6B-0626` | laugh `(laughs)`, chuckle `(chuckle)`, sigh `(sighs)`, gasp `(gasps)`, cough `(coughs)`, clears_throat `(clears throat)`, groan `(groans)`, sniff `(sniffs)`, sneeze `(sneezes)`, inhale `(inhales)`, exhale `(exhales)`, burps `(burps)`, humming `(humming)` | 650 |
| `drama` | `fishaudio/drama-3` | breath `[breath]`, laugh `[laughs]`, cough `[cough]`, clucking `[tongue click]`, quick_breath `[quick breath]`, hiss `[hiss]`, sigh `[sighs]`, lipsmack `[lip smack]` | 400 |

Each model's text is the item's `text_with_mark` with the marker replaced by that model's tag, for example
`Well, there goes my paycheck. Again. [sigh] Another month, another mountain of debt.`

## 3. Environments

Run every command from the repository root, with `PYTHONPATH=src:.` (on Windows, `src;.`).

**VoxCPM2** (both checkpoints):

    python -m venv .venv-voxcpm && . .venv-voxcpm/bin/activate
    pip install torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128
    pip install voxcpm==2.0.3 soundfile pyyaml requests

**Dia:**

    python -m venv .venv-dia && . .venv-dia/bin/activate
    pip install "git+https://github.com/nari-labs/dia.git@876125e" pyyaml

Dia pins torch 2.6. On RTX 50-series (Blackwell) GPUs, install torch 2.8 (cu128) first, then install Dia with
`--no-deps` plus `descript-audio-codec safetensors huggingface-hub soundfile`.

**Drama 3:** use `colab/baselines.ipynb` (step 4c).

**Scoring.** Two environments:

- Judge:

      python -m venv .venv-score && . .venv-score/bin/activate
      pip install requests tqdm numpy pyyaml soundfile

- WER and SIM-o, which need OmniVoice's evaluation models:

      python -m venv .venv-quality && . .venv-quality/bin/activate
      pip install torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128
      pip install transformers==5.14.1 accelerate==1.14.0 jiwer "git+https://github.com/k2-fsa/OmniVoice@08be0b4"

## 4. Synthesis

Every run writes `out_baselines/<model>_base/<id>.wav` and adds one line per clip to
`out_baselines/timing.jsonl`. A stopped run resumes where it left off.

**Protocol** (fixed by the code; don't change it):
- One sample per item, seed 0.
- Each model's default sampling settings.
- The item's reference voice is the prompt.
- Model loading and one warm-up clip are excluded from the timings.

**Test first.** Before each full run, run with `--per_type 1` into a scratch folder. Listen to the clips: the voice
should match the reference, the sound should be at the tag, and the tag should not be read out as a word.

**a. VoxCPM2** (`.venv-voxcpm`). About 8 s per clip on an RTX 5070 Ti.

    python -m bench.run_baseline --model voxcpm   --out out_baselines
    python -m bench.run_baseline --model voxcpmnv --out out_baselines

VoxCPM2 gets the reference clip and its transcript as a continuation prompt, and the same clip as its timbre
reference.

**b. Dia** (`.venv-dia`). About 22 s per clip, so about 4 hours for 650.

    python -m bench.run_baseline --model dia --out out_baselines

Dia's input is a single speaker turn `[S1] <reference transcript> <item text>`, with the reference clip as the audio
prompt. Dia returns only the audio after the prompt.

**c. Drama 3** (Colab or any Linux machine with a large enough GPU). Open `colab/baselines.ipynb` and run all cells:
- First run them with `PER_TYPE = 1`: 8 clips, which the notebook plays back.
- Then set `PER_TYPE = 0` and rerun the last three cells.

The notebook does the following:
1. Installs fish-speech.
2. Downloads the weights.
3. Picks FP8 or bf16 experts from the GPU, and stops early if the GPU is too small.
4. Starts fish-speech's API server.
5. Sends every item with the reference clip and transcript inline.

Download `/content/out_baselines_drama.zip` and unpack it into the same `out_baselines/`. Its timings come as
`timing_drama.jsonl`; append that file to `timing.jsonl`.

## 5. Judging and quality

**Judge** (`.venv-score`).

Put the key in `.env`:
- `QWEN_API_KEY` is required.
- `QWEN_BASE_URL` is only needed for an endpoint other than the international DashScope one.

Run one judge pass per model:

    python -m bench.score --out out_baselines --systems voxcpm_base voxcpmnv_base dia_base drama_base --runs 1

This runs the benchmark's own verifier (`predict_nvc.py`, unchanged) with Qwen3.8-Omni-Flash instead of Gemini.
For each clip it gets the audio, the text and the target type. It reports whether the NVV is present, the word it
is heard before, and any NVVs heard that were not asked for. Verdicts go to
`out_baselines/nvv_pred/qwen3.8-omni-flash/run1/<system>/`. A rerun skips clips that are already judged.

**WER and SIM-o** (`.venv-quality`). Run once per model; one call handles one model only.

    python -m bench.quality --out out_baselines --systems voxcpm_base
    python -m bench.quality --out out_baselines --systems voxcpmnv_base
    python -m bench.quality --out out_baselines --systems dia_base
    python -m bench.quality --out out_baselines --systems drama_base

This writes one line per clip to `out_baselines/quality.jsonl`, with the transcript, WER and SIM-o.

## 6. The table, and what to send back

    python -m bench.baselines_report --root .

`--root` is the folder holding `out_baselines/`. The command writes `out_baselines/baselines_report.md` with one
row per model: items, F1, hits, WER, SIM-o and RTF.

If `--root` also holds our `out/` folder (the judged CosyVoice 2 runs), the report adds CosyVoice 2 unguided,
presence guidance and excitation, recomputed on the same item ids. For Dia, which shares only laugh, cough and sigh
with CosyVoice 2, it also adds a row on those 150 shared items. If you don't have `out/`, send `out_baselines/` back
and we add those rows.

**Before sending, check:**
- The clip counts are 100, 300, 650 and 400.
- `run1/<system>/<system>.json` exists for each system.
- `quality.jsonl` has one line per clip and system.

Then send the whole `out_baselines/` folder, zipped, and say which GPU each model ran on.

## 7. Metrics

**Notation.** I is a system's item set and N = |I|. For item i, the judge gives:
- `present_i`: the target NVV is heard;
- `pos_i`: the index of the word it is heard before;
- `hall_i`: the list of NVVs it heard that were not asked for.

`ref_i` is the number of words before the marker in `text_with_mark`, counted the same way the judge pipeline
counts words. The collar is δ = 2 words, the benchmark's value for English.

**Hit:**

    hit_i = present_i AND pos_i defined AND |pos_i − ref_i| ≤ δ

**F1.** The benchmark's paired F1, implemented in `bench/majority.py`:

    TP = Σ_i hit_i
    FP = Σ_i [present_i AND NOT hit_i] + Σ_i |hall_i|     (heard in the wrong place, plus extra NVVs)
    FN = N − TP
    P  = TP / (TP + FP)
    R  = TP / (TP + FN) = TP / N
    F1 = 2 P R / (P + R)

**Hits.** TP, reported as a count of N. F1 also penalizes extra NVVs; hits count only the requested one.

**WER.**
1. Whisper large-v3 transcribes each clip (English, greedy).
2. Both the transcript and the item text without its tag are normalized: drop spans in `[...]`, `(...)` and
   `*...*` (Whisper writes "[laughs]"), lowercase, turn punctuation other than apostrophes into spaces, and collapse
   runs of spaces.
3. jiwer computes each clip's WER, which is capped at 1. The cap is there because Whisper spells a long hiss as
   "s-s-s...".

       WER = (1/N) Σ_i min(1, (S_i + D_i + I_i) / W_i)

   S, D and I are word substitutions, deletions and insertions; W is the number of reference words.

**SIM-o.** The cosine similarity of speaker embeddings from WavLM-large ECAPA-TDNN (`k2-fsa/TTS_eval_models`,
16 kHz mono), between each clip and its reference voice:

    SIM-o = (1/N) Σ_i cos(e(clip_i), e(ref_i))

**RTF.** Total synthesis time over total audio length, from `timing.jsonl`:

    RTF = Σ_i gen_s_i / Σ_i out_s_i

RTF compares only across runs on the same GPU.

The judge samples, so a second judge run moves F1 by about 0.01 to 0.03. One run is the protocol for these rows.
Compare a baseline only with CosyVoice 2 rows on the same items.
