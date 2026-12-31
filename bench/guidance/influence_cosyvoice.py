"""How much of CosyVoice 2's next-token prediction depends on the tag, in probability (no guidance).

Each item is decoded once without guidance (same seed and voice as the base clips). The emitted speech tokens are then
fed, unchanged, to the model on every variant of the text: the tag as asked for, the tag removed, and the tag swapped for
every other tag of the inventory. At each decoding step this gives the next-token distribution under each text for the
same speech so far. Saved per step:

    moved    total variation between the distribution with the asked-for tag and with each variant: the share of the
             next-token probability that goes to other tokens, 0 to 1
    changed  whether the most likely token differs
    guided   total variation between presence guidance (l1 = 2) on this state and the untagged distribution
    top      the most likely token's probability: tag, untagged, guided
    pos      the read position after the step, which sets the window for the next one (tagguide/cosyvoice.py)

    python -m bench.guidance.influence_cosyvoice --out out [--ids en_617]

Writes <out>/attn/cosyvoice_influence.pt; `bench.influence_figure` plots it.
"""
import argparse
from pathlib import Path

from bench import run_cosyvoice
from bench import superbench as sb

L1 = 2.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--ids", nargs="*", default=None, help="items (default: all)")
    ap.add_argument("--seed", type=int, default=sb.CONFIG["seed"])
    run_cosyvoice.add_args(ap)
    args = ap.parse_args()

    import torch

    from tagguide.cosyvoice import guided_inference

    items = [it for it in sb.items("cosyvoice") if args.ids is None or it["id"] in args.ids]
    cosy = run_cosyvoice.Cosy(args)
    cosy.cosy.model.flow = cosy.cosy.model.hift = None  # no audio is made: free the flow matcher and vocoder
    torch.cuda.empty_cache()
    lm, reader = cosy.lm, cosy.reader
    device = next(lm.parameters()).device
    inventory = list(sb.CONFIG["cosyvoice"]["confuser"])

    @torch.inference_mode()
    def replay(text, prompt_text, prompt_speech, tokens):
        """[steps, vocabulary] next-token probabilities on `text`, given the speech tokens emitted so far."""
        embed = lm.llm.model.model.embed_tokens
        x = torch.cat([lm.llm_embedding.weight[lm.sos].reshape(1, 1, -1),
                       embed(torch.cat([prompt_text, text.to(device)], dim=1)),
                       lm.llm_embedding.weight[lm.task_id].reshape(1, 1, -1), lm.speech_embedding(prompt_speech),
                       lm.speech_embedding(torch.tensor([tokens[:-1]], device=device))], dim=1)
        masks = torch.tril(torch.ones((1, x.shape[1], x.shape[1]), device=device)).to(torch.bool)
        reader.on = False
        y, _ = lm.llm.forward_one_step(x, masks=masks, cache=None)
        return lm.llm_decoder(y[0, -len(tokens):]).float().log_softmax(-1)

    path = args.out / "attn" / "cosyvoice_influence.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    result, voices = torch.load(path, weights_only=False) if path.exists() else {}, {}
    for k, it in enumerate(items):
        if it["id"] in result:
            continue
        ref_wav, ref_text = sb.ref_for(it["id"])
        if ref_wav not in voices:  # the prompt's text, speech tokens and embedding do not depend on the item
            voices[ref_wav] = cosy.cosy.frontend.frontend_zero_shot(it["text"], ref_text, str(ref_wav),
                                                                    cosy.sample_rate, "")
        inputs, text = voices[ref_wav], cosy.encode(it["text"]).to(device)
        job, pos = cosy.job(it, (0, 0, 0)), []
        job["gate"] = lambda p: pos.append(p) or False
        prompt_text = inputs["prompt_text"].to(device)
        prompt_speech = inputs["llm_prompt_speech_token"].to(device)
        torch.manual_seed(args.seed)
        tokens = list(guided_inference(lm, reader, job)(
            text=text, text_len=text.shape[1], prompt_text=prompt_text, prompt_text_len=prompt_text.shape[1],
            prompt_speech_token=prompt_speech, prompt_speech_token_len=prompt_speech.shape[1],
            embedding=inputs["llm_embedding"].to(device)))

        others = [t for t in inventory if t != it["tag"]]
        texts = [it["text"], it["notag"]] + [it["text"].replace(it["tag"], t) for t in others]
        lps = [replay(cosy.encode(t), prompt_text, prompt_speech, tokens) for t in texts]
        c, notag = lps[0], lps[1]
        guided = (c + L1 * (c - notag)).softmax(-1)
        moved = torch.stack([0.5 * (c.exp() - o.exp()).abs().sum(-1) for o in lps[1:]], 1)
        lo, hi = job["window"][0] - job["dilate"], job["window"][1] + job["dilate"]
        result[it["id"]] = {
            "moved": moved.cpu(), "changed": torch.stack([c.argmax(-1) != o.argmax(-1) for o in lps[1:]], 1).cpu(),
            "guided": (0.5 * (guided - notag.exp()).abs().sum(-1)).cpu(),
            "top": torch.stack([c.exp().amax(-1), notag.exp().amax(-1), guided.amax(-1)], 1).cpu(),
            "pos": torch.tensor(pos), "tokens": torch.tensor(tokens), "variants": ["notag"] + others,
            "tag": job["tag"], "window": (lo, hi), "type": it["type"]}
        if (k + 1) % 5 == 0:
            torch.save(result, path)
        inside = torch.tensor([False] + [lo <= p < hi for p in pos])[:len(tokens)]
        w = moved[inside].mean(0)
        print(f"[influence {k + 1}/{len(items)}] {it['id']} steps={len(tokens)} moved in window: removed {w[0]:.2f}, "
              f"closest swap {w[1:].min():.2f}", flush=True)
    torch.save(result, path)


if __name__ == "__main__":
    main()
