# Results

Judge outputs and quality scores behind the paper. Synthesized audio is not included (regenerate with `bench/run_*.py`).

## Models

Every English run used the public base checkpoints, unchanged:

| Model | Hugging Face repo | Revision | Weights SHA-256 |
|---|---|---|---|
| OmniVoice | `k2-fsa/OmniVoice` | `c5fdb5ccb189668d56333f77ba2629f4cd7535f4` | `model.safetensors`: `730839316de585f4c8298ec0e1712efc10fb19c6fa4e36eb741cb8d51ebcf6aa` |
| CosyVoice 2 | `FunAudioLLM/CosyVoice2-0.5B` | `eec1ae6c79877dbd9379285cf8789c9e0879293d` | `llm.pt`: `b144ef55b51ce8cfb79a73c90dbba0bdaba4e451c0ebcfab20f769264f84a608` |

`OMNIVOICE_CKPT` and `COSYVOICE_MODEL_DIR` pointed to local downloads of these revisions; the hashes above were
checked against the files on Hugging Face. The fine-tuned OmniVoice checkpoints of the earlier Vietnamese pilot were
not used for any English result.

## Judge runs (seed 0)

`nvv_pred/qwen3.8-omni-flash/run{1,2,3}/<system>/` hold the verifier's per-clip predictions (`<system>.json`), the
prompt/response audit (`.raw.json`) and skipped clips (`.skipped.json`); `<system>.metrics.json` aggregates the runs
with the benchmark's scorer.

- Three runs: the main settings (`omnivoice_{base,p2,e2}`, `cosyvoice_{base,p2,e2}`) and the OmniVoice window
  sweep (`omnivoice_{p2,e2}_{d0,d015,d06,global,lcg}`).
- One run: everything else in `run1/`: the combined `*_p2t3e2` and contrast-only `*_t3` settings, the CosyVoice 2
  window sweep (`cosyvoice_{p2,e2}_{d0,d2,dur,global}`), the extra OmniVoice seed `omnivoice_base_s1`, and the step
  and target controls (`omnivoice_e2_{first,prev,from24,from28,late,all}`, `omnivoice_p2_all`).

The OmniVoice outputs cover all 150 English items with an OmniVoice tag, including the 18 `[dissatisfaction-hnn]`
items, which the paper leaves out because OmniVoice reads the tag aloud as a word. `bench/majority.py` drops them
(`superbench.reported`), so its F1 is over the 132 reported items; the `.metrics.json` files are over all 150.

Table 1's F1 (mean and s.d. over the three runs) is reproduced by

    python -m bench.majority --out results --systems omnivoice_base omnivoice_p2 omnivoice_e2
    python -m bench.majority --out results --systems cosyvoice_base cosyvoice_p2 cosyvoice_e2

## Seeds 1 and 2

`seed1/` and `seed2/` hold the same three systems per model synthesized with seeds 1 and 2. Each seed was judged
once (`nvv_pred/qwen3.8-omni-flash/run1/`), with quality scores (`quality.jsonl`), timing and windows alongside.

    python -m bench.majority --out results/seed1 --systems omnivoice_base omnivoice_p2 omnivoice_e2
