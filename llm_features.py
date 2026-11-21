"""
Step 2 (optional but recommended): LLM features from a small local Hugging Face model.

For every (prompt, answer) in data/sampled.csv it computes:
  lp_sum, lp_mean     log P(answer | "Question: <prompt>\nAnswer:")   - how "expected" it is
  lp_uncond_sum       log P(answer | "Answer:")                        - general familiarity
  pmi                 lp_sum - lp_uncond_sum                           - typicality for THIS prompt
  n_tok               number of answer tokens
And per prompt it samples the model N times ("simulated players"):
  samp_freq, samp_partial     share of plain samples that match the answer
  clever_freq, clever_partial share of "give a rare answer" samples that match (Too Clever signal)

Runs on CPU (slow but fine) or a GPU automatically. Results are cached per prompt in
data/llm_cache/, so you can stop with Ctrl+C and re-run to resume.

Usage:  python llm_features.py --limit 5        # quick test on 5 prompts
        python llm_features.py                  # everything (CPU: a few hours; run overnight)
Output: data/llm_features.csv
"""
import argparse
import json
import re
import time
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DATA = Path("data")
CACHE = DATA / "llm_cache"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_model(name):
    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dtype = torch.float16 if DEVICE == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype).to(DEVICE).eval()
    return tok, model


@torch.inference_mode()
def score_continuations(tok, model, context, conts, batch_size):
    """Return [(sum_logprob, n_tokens)] for each continuation given one shared context."""
    ctx_ids = tok(context, add_special_tokens=False)["input_ids"]
    items = []
    for i, c in enumerate(conts):
        c_ids = tok(" " + c, add_special_tokens=False)["input_ids"][:32] or [tok.eos_token_id]
        items.append((i, c_ids))
    items.sort(key=lambda x: len(x[1]))  # similar lengths per batch = less padding
    out = [None] * len(conts)
    for b in range(0, len(items), batch_size):
        batch = items[b: b + batch_size]
        seqs = [ctx_ids + c for _, c in batch]
        L = max(map(len, seqs))
        ids = torch.full((len(seqs), L), tok.pad_token_id, dtype=torch.long)
        mask = torch.zeros((len(seqs), L), dtype=torch.long)
        for r, s in enumerate(seqs):
            ids[r, : len(s)] = torch.tensor(s)
            mask[r, : len(s)] = 1
        logits = model(input_ids=ids.to(DEVICE), attention_mask=mask.to(DEVICE)).logits.float()
        logp = torch.log_softmax(logits, dim=-1)
        c0 = len(ctx_ids)
        for r, (i, c) in enumerate(batch):
            pos = torch.arange(c0 - 1, c0 - 1 + len(c), device=logp.device)
            tgt = torch.tensor(c, device=logp.device)
            out[i] = (logp[r, pos, tgt].sum().item(), len(c))
    return out


def clean_sample(text):
    line = text.strip().split("\n")[0]
    line = re.sub(r"^(answer|a)\s*[:\-]\s*", "", line, flags=re.I)
    line = line.strip(" .!\"'*`“”")
    return re.sub(r"\s+", " ", line.casefold()).removeprefix("the ").strip()


@torch.inference_mode()
def sample_answers(tok, model, prompt, instruction, n, max_new_tokens=16):
    msgs = [{"role": "user", "content": f"{prompt} {instruction}"}]
    enc = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt",
                                  return_dict=True)
    ids = enc["input_ids"].to(DEVICE)
    gen = model.generate(ids, attention_mask=enc["attention_mask"].to(DEVICE), do_sample=True, temperature=1.0, top_p=1.0,
                         max_new_tokens=max_new_tokens, num_return_sequences=n,
                         pad_token_id=tok.pad_token_id)
    texts = tok.batch_decode(gen[:, ids.shape[1]:], skip_special_tokens=True)
    return [clean_sample(t) for t in texts]


def match_rates(norm, samples):
    if not samples:
        return 0.0, 0.0
    exact = sum(s == norm for s in samples)
    partial = sum(len(s) >= 3 and len(norm) >= 3 and (s in norm or norm in s) for s in samples)
    return exact / len(samples), partial / len(samples)


def main(model_name, n_samples, batch_size, limit):
    CACHE.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA / "sampled.csv", keep_default_na=False)
    groups = list(df.groupby("prompt_uid", sort=False))
    if limit:
        groups = groups[:limit]
    print(f"Device: {DEVICE} | model: {model_name} | prompts: {len(groups)}")
    tok, model = load_model(model_name)

    t0, done = time.time(), 0
    for uid, g in groups:
        path = CACHE / f"{uid}.json"
        if path.exists():
            continue
        prompt = g["prompt_text"].iloc[0]
        # score the original spelling, keyed by normalized form
        first = g.drop_duplicates("norm")
        answers, norms = first["answer"].tolist(), first["norm"].tolist()
        cond = score_continuations(tok, model, f"Question: {prompt}\nAnswer:", answers, batch_size)
        unc = score_continuations(tok, model, "Answer:", answers, batch_size)
        plain = sample_answers(tok, model, prompt, "Reply with only the answer, nothing else.", n_samples)
        clever = sample_answers(tok, model, prompt,
                                "Give a rare, unusual answer that few people would think of. "
                                "Reply with only the answer, nothing else.", n_samples)
        rec = {"prompt_uid": uid, "model": model_name, "plain_samples": plain,
               "clever_samples": clever,
               "scores": {n: [c[0], c[1], u[0]] for n, c, u in zip(norms, cond, unc)}}
        path.write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
        done += 1
        rate = (time.time() - t0) / done
        print(f"[{done}] {uid}: {len(norms)} answers | {rate:.1f}s/prompt | top plain: "
              f"{pd.Series(plain).value_counts().head(3).to_dict()}")

    # --- assemble features from cache ---------------------------------------
    rows = []
    for uid, g in groups:
        path = CACHE / f"{uid}.json"
        if not path.exists():
            continue
        rec = json.loads(path.read_text(encoding="utf-8"))
        for norm in g["norm"].unique():
            if norm not in rec["scores"]:
                continue
            lp, ntok, lpu = rec["scores"][norm]
            sf, sp = match_rates(norm, rec["plain_samples"])
            cf, cp = match_rates(norm, rec["clever_samples"])
            rows.append(dict(prompt_uid=uid, norm=norm, lp_sum=lp, lp_mean=lp / ntok,
                             lp_uncond_sum=lpu, pmi=lp - lpu, n_tok=ntok,
                             samp_freq=sf, samp_partial=sp, clever_freq=cf, clever_partial=cp))
    feats = pd.DataFrame(rows)
    feats.to_csv(DATA / "llm_features.csv", index=False)
    print(f"\nWrote data/llm_features.csv: {len(feats):,} rows for "
          f"{feats['prompt_uid'].nunique() if len(feats) else 0} prompts")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct",
                    help="any small HF chat model; 1.5B is better but ~3x slower")
    ap.add_argument("--samples", type=int, default=30, help="simulated players per prompt (x2)")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--limit", type=int, default=None, help="only the first N prompts")
    a = ap.parse_args()
    main(a.model, a.samples, a.batch_size, a.limit)
