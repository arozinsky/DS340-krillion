"""
Use the trained Part 2 models on a NEW Krillion question.

Live mode: type a question, get a ranked answer list and the answer to play.
    python predict.py "Name a country with the letter L in its name"
    python predict.py "Name a mythical creature" --top 15 --save

  1. Cooper's generator (openai_answer_bank_gen.py, used as-is) asks GPT for candidate answers,
     exactly as it did for the clue file: route -> generate -> verifier (score >= 4, or 5 for
     open-ended questions) -> letter filter. Needs OPENAI_API_KEY in .env and internet.
  2. The same features as training are computed for each candidate (word frequency,
     within-question ranks, GPT clues).
  3. The saved models in models/ predict each answer's tier (Model A) and rank the answers to
     find the One in a Krillion (Model B).
  4. "Play" = the ranker's #1 answer (the decision rule chosen on validation).

End-to-end check: score the whole pipeline on archive questions, using GPT lists that were
already generated (no API calls, free):
    python predict.py --evaluate test
    python predict.py --evaluate test --candidates data/candidates_all.csv
  For each question: take GPT's candidate list, let the model pick, and score the pick with
  the archive's real tier (0 points if the pick is not in the game's answer bank).

Uses the models from the LAST train_part2.py run (models/ + models/meta.json), so retrain your
final configuration once before using this.
"""
import argparse
import importlib.util
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBClassifier, XGBRanker

from prepare_data import normalize
from train_part2 import (POINTS, TIERS, OrdinalTierModel, add_relative, basic_features,
                         prepare_clues)

DATA, MODELS, RESULTS = Path("data"), Path("models"), Path("results")
GENERATOR_FILE = Path("openai_answer_bank_gen.py")
REL_BASE = ["zipf_full", "zipf_min", "zipf_mean", "zipf_gap", "zipf_last", "n_chars"]  # as in training
PTS = np.array([POINTS[t] for t in TIERS])
DC = TIERS.index("deepcut")


# ------------------------------------------------------------------ models
def load_models():
    meta = json.loads((MODELS / "meta.json").read_text())
    if meta.get("use_llm"):
        print("Warning: these models were trained WITH local LLM features, which predict.py does "
              "not compute. Retrain with --no-llm for best results.")
    if meta.get("tier_model") == "ordinal":
        clf = OrdinalTierModel.__new__(OrdinalTierModel)
        clf.n_classes, clf.models = len(TIERS), []
        for k in range(len(TIERS) - 1):
            m = XGBClassifier()
            m.load_model(MODELS / f"tier_clf_above{k}.json")
            clf.models.append(m)
    else:
        clf = XGBClassifier()
        clf.load_model(MODELS / "tier_clf.json")
    n = int(meta.get("ensemble", 1))
    paths = [MODELS / "krillion_ranker.json"] if n == 1 else \
            [MODELS / f"krillion_ranker_{i}.json" for i in range(n)]
    rankers = []
    for p in paths:
        r = XGBRanker()
        r.load_model(p)
        rankers.append(r)
    return meta, clf, rankers


# ------------------------------------------------------------------ features
def build_features(cands: pd.DataFrame, prompt_text: str, meta: dict):
    """Same features as train_part2.py, computed over this question's candidate list."""
    c = cands.copy()
    c["candidate"] = c["candidate"].astype(str)
    c["norm"] = c["candidate"].map(normalize)
    c = c[c["norm"] != ""].drop_duplicates("norm").reset_index(drop=True)
    df = pd.DataFrame({"prompt_uid": c["prompt_uid"], "prompt_text": prompt_text,
                       "answer": c["candidate"], "norm": c["norm"]})
    X = basic_features(df)

    clue_raw = [f for f in meta["features"] if f.startswith("clue_") and not re.search(r"_(pct|z)$", f)]
    if clue_raw:
        cl = prepare_clues(c)                      # same clue processing as training
        m = df[["prompt_uid", "norm"]].merge(cl, on=["prompt_uid", "norm"], how="left")
        for f in clue_raw:
            base = f[len("clue_"):]
            # a generation pass that didn't produce anything for this question = 0 everywhere
            X[f] = m[base].fillna(0).to_numpy(dtype=float) if base in m.columns else 0.0
    X = add_relative(df, X, REL_BASE + clue_raw)
    missing = [f for f in meta["features"] if f not in X.columns]
    return df, X.reindex(columns=meta["features"]), missing


def score_candidates(df, X, meta, clf, rankers):
    """Tier probabilities, One-in-a-Krillion probabilities and expected points for one question."""
    proba = clf.predict_proba(X)
    if len(rankers) == 1:
        s = rankers[0].predict(X)
    else:                                          # same rank averaging as train_part2.py
        s = np.mean([pd.Series(r.predict(X)).rank(pct=True).to_numpy() for r in rankers], axis=0)
    z = (s - s.max()) / float(meta["temperature"])
    p_k = np.exp(z) / np.exp(z).sum()
    adj = proba.copy()
    adj[:, DC] *= float(meta.get("deepcut_weight", 1.0))
    out = df[["answer", "norm"]].copy()
    out["predicted_tier"] = [TIERS[i] for i in adj.argmax(axis=1)]
    for i, t in enumerate(TIERS):
        out[f"p_{t}"] = proba[:, i]
    out["p_krillion"] = p_k
    out["exp_points"] = p_k * 100 + (1 - p_k) * (proba @ PTS)
    # Order: One-in-a-Krillion chance first (as shown, 3 decimals); answers tied on that are
    # ordered by expected points. Most answers have a chance that rounds to 0.000, so below the
    # top few the list is effectively sorted by expected points.
    out["_p_shown"] = out["p_krillion"].round(3)
    out = out.sort_values(["_p_shown", "exp_points"], ascending=False).drop(columns="_p_shown")
    out = out.reset_index(drop=True)
    out.insert(0, "rank", range(1, len(out) + 1))
    return out


# ------------------------------------------------------------------ live mode
def generate_live(prompt_text: str) -> pd.DataFrame:
    """Run Cooper's generator on one question, mirroring its main() steps, without editing it."""
    if not GENERATOR_FILE.exists():
        sys.exit(f"Can't find {GENERATOR_FILE} in this folder.")
    spec = importlib.util.spec_from_file_location("cooper_generator", GENERATOR_FILE)
    gen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen)                   # loads .env; does not run his main()
    gen.CLIENT = gen.init_openai_client()

    prompt_type = gen.classify_prompt_type(prompt_text)
    pool = gen.generate_for_prompt(prompt_text, prompt_type)
    min_conf = 5 if prompt_type == "open_ended" else 4
    verified = gen.verify_candidates_llm(prompt_text, [m["candidate"] for m in pool.values()],
                                         min_confidence=min_conf)
    kept = gen.apply_letter_filter(prompt_text, [m["candidate"] for n, m in pool.items() if n in verified])
    kept_norms = {gen.normalize(k) for k in kept}
    rows = [{"prompt_uid": "live", "candidate": pool[n]["candidate"], "prompt_type": prompt_type,
             "generation_pass": pool[n]["generation_pass"], "pass_votes": pool[n]["pass_votes"],
             "verifier_score": verified[n]} for n in kept_norms]
    print(f"Question type: {prompt_type} | GPT candidates: {len(pool)} | kept after verifier: {len(rows)}")
    try:
        gen.print_cost_summary(1)
    except Exception:
        pass
    return pd.DataFrame(rows)


def run_live(prompt_text: str, top: int, save: bool):
    meta, clf, rankers = load_models()
    if float(meta.get("deepcut_weight", 1.0)) != 1.0:
        print(f"Note: the saved models use a Deep Cut boost of {meta['deepcut_weight']} "
              "(from a --tune-deepcut run). Retrain the final configuration to reset it.")
    t0 = time.time()
    cands = generate_live(prompt_text)
    if cands.empty:
        sys.exit("GPT produced no usable candidates for this question.")
    df, X, missing = build_features(cands, prompt_text, meta)
    if missing:
        print(f"Warning: {len(missing)} features could not be computed: {missing[:5]}")
    out = score_candidates(df, X, meta, clf, rankers)

    print(f"\n{prompt_text}   ({time.time() - t0:.0f}s)")
    print("(sorted by One in a Krillion chance; ties broken by expected points)")
    show = out.head(top)[["rank", "answer", "predicted_tier", "p_krillion", "exp_points"]]
    print(show.to_string(index=False, formatters={"p_krillion": "{:.3f}".format,
                                                   "exp_points": "{:.1f}".format}))
    print(f"\nPlay: {out.loc[0, 'answer']}")
    if save:
        RESULTS.mkdir(exist_ok=True)
        path = RESULTS / f"live_{re.sub(r'[^a-z0-9]+', '_', prompt_text.lower())[:50]}.csv"
        out.to_csv(path, index=False)
        print(f"Saved {path}")


# ------------------------------------------------------------------ end-to-end evaluation
def run_evaluate(split: str, cand_path: Path):
    meta, clf, rankers = load_models()
    cands = pd.read_csv(cand_path, keep_default_na=False)
    prompts = pd.read_csv(DATA / "prompts.csv", keep_default_na=False).set_index("prompt_uid")["prompt_text"]
    s = pd.read_csv(DATA / "sampled.csv", usecols=["prompt_uid", "split"]).drop_duplicates()
    uids = sorted(set(s.loc[s["split"] == split, "prompt_uid"]) & set(cands["prompt_uid"]))

    ans = pd.read_csv(DATA / "answers.csv", keep_default_na=False)
    ans = ans[ans["prompt_uid"].isin(uids)].copy()
    ans["norm"] = ans["answer"].map(normalize)
    ans = ans.sort_values("score", ascending=False).drop_duplicates(["prompt_uid", "norm"])
    bank = {u: dict(zip(g["norm"], zip(g["tier"], g["score"]))) for u, g in ans.groupby("prompt_uid")}

    rows = []
    for u in uids:
        c = cands[cands["prompt_uid"] == u]
        df, X, missing = build_features(c, prompts.get(u, ""), meta)
        if df.empty:
            continue
        out = score_candidates(df, X, meta, clf, rankers)
        b = bank.get(u, {})
        out["tier"] = [b.get(n, ("not in bank", 0))[0] for n in out["norm"]]
        out["points"] = [b.get(n, ("not in bank", 0))[1] for n in out["norm"]]
        pick, ep = out.loc[0], out.loc[out["exp_points"].idxmax()]
        rows.append(dict(prompt_uid=u, prompt_text=prompts.get(u, ""), n_candidates=len(out),
                         pick=pick["answer"], pick_tier=pick["tier"], pick_points=pick["points"],
                         exp_pick=ep["answer"], exp_pick_points=ep["points"],
                         random_points=out["points"].mean(), best_possible=out["points"].max(),
                         krillion_in_list=bool((out["tier"] == "krillion").any()),
                         krillion_picked=pick["tier"] == "krillion"))
    ev = pd.DataFrame(rows)
    RESULTS.mkdir(exist_ok=True)
    ev.to_csv(RESULTS / f"end_to_end_{split}.csv", index=False)

    n = len(ev)
    print(f"\n=== End-to-end on {split.upper()} questions: {n} questions, "
          f"median {ev['n_candidates'].median():.0f} GPT candidates each ===")
    print("Average points per question (max 100):")
    print(f"  model's #1 pick (play rule)      {ev['pick_points'].mean():6.1f}")
    print(f"  highest expected points          {ev['exp_pick_points'].mean():6.1f}")
    print(f"  random answer from GPT's list    {ev['random_points'].mean():6.1f}")
    print(f"  best answer in GPT's list        {ev['best_possible'].mean():6.1f}   (ceiling)")
    print(f"\nPicks that are valid answers (in the answer bank): {(ev['pick_tier'] != 'not in bank').mean():.1%}")
    print("Tier of the model's pick:")
    order = ["krillion", "deepcut", "rare", "schooler", "tooclever", "plankton", "not in bank"]
    vc = ev["pick_tier"].value_counts()
    for t in order:
        if t in vc:
            print(f"  {t:<12} {vc[t]:4d}  ({vc[t] / n:.0%})")
    print(f"\nOne in a Krillion: in GPT's list for {int(ev['krillion_in_list'].sum())} of {n} questions; "
          f"picked by the model for {int(ev['krillion_picked'].sum())}")
    print(f"Saved per-question results to {RESULTS / f'end_to_end_{split}.csv'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("prompt", nargs="?", help='a new question, e.g. "Name a mythical creature"')
    ap.add_argument("--top", type=int, default=10, help="how many answers to show")
    ap.add_argument("--save", action="store_true", help="save the full ranked list to results/")
    ap.add_argument("--evaluate", choices=["train", "val", "test"],
                    help="score the whole pipeline on archive questions instead")
    ap.add_argument("--candidates", default="data/candidates_all.csv",
                    help="GPT candidate file to use with --evaluate")
    a = ap.parse_args()
    if a.evaluate:
        run_evaluate(a.evaluate, Path(a.candidates))
    elif a.prompt:
        run_live(a.prompt, a.top, a.save)
    else:
        ap.error('give a question in quotes, or --evaluate test')