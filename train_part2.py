"""
Step 3: train Part 2 — the tier classifier and the One-in-a-Krillion ranker.

Reads   data/sampled.csv                 (prepare_data.py)
        data/llm_features.csv            (llm_features.py; optional — used if present)
Writes  models/tier_clf.json, models/krillion_ranker.json, models/meta.json
        results/test_predictions.csv     (top-10 candidates + probabilities per test prompt)
        results/metrics.json

Model A  Tier classifier (XGBoost multiclass): plankton / schooler / rare / deepcut
Model B  Krillion ranker (XGBoost rank:pairwise, grouped by prompt). Scores are turned into
         probabilities with a softmax over each prompt's candidates; the softmax temperature
         is fit on the validation set so the probabilities are calibrated.
Decision rules compared on test prompts:
         (1) top-ranked candidate, (2) max expected points, (3) random candidate,
         (4) random candidate the classifier calls Deep Cut.

Usage:  python train_part2.py
        python train_part2.py --no-llm        # ignore llm_features.csv
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from wordfreq import tokenize, zipf_frequency
from xgboost import XGBClassifier, XGBRanker

DATA, MODELS, RESULTS = Path("data"), Path("models"), Path("results")
TIERS = ["plankton", "schooler", "rare", "deepcut"]          # classifier classes
POINTS = {"plankton": 10, "schooler": 30, "rare": 60, "deepcut": 85, "krillion": 100}
LLM_COLS = ["lp_sum", "lp_mean", "lp_uncond_sum", "pmi", "n_tok",
            "samp_freq", "samp_partial", "clever_freq", "clever_partial"]
STOP = {"name", "a", "an", "the", "of", "or", "and", "in", "that", "is", "with", "like",
        "for", "to", "on", "by", "any", "something", "its", "isn't", "can't", "don't"}


# ----------------------------------------------------------------------------- features
def basic_features(df: pd.DataFrame) -> pd.DataFrame:
    """Features computable for ANY candidate answer of a NEW prompt (no archive info)."""
    a = df["answer"].astype(str)
    f = pd.DataFrame(index=df.index)
    f["n_chars"] = a.str.len()
    f["n_words"] = a.str.split().str.len()
    f["has_digit"] = a.str.contains(r"\d").astype(int)
    f["has_paren"] = a.str.contains(r"[()]").astype(int)
    f["has_hyphen"] = a.str.contains("-").astype(int)
    f["has_apos"] = a.str.contains(r"['’]").astype(int)
    f["non_ascii"] = a.map(lambda s: sum(ord(c) > 127 for c in s) / max(len(s), 1))
    f["cap_ratio"] = a.map(lambda s: sum(w[:1].isupper() for w in s.split()) / max(len(s.split()), 1))

    zf, zmin, zmean, zmax = [], [], [], []
    for s in a:
        zf.append(zipf_frequency(s, "en"))
        z = [zipf_frequency(t, "en") for t in tokenize(s, "en")] or [0.0]
        zmin.append(min(z)); zmean.append(float(np.mean(z))); zmax.append(max(z))
    f["zipf_full"], f["zipf_min"], f["zipf_mean"], f["zipf_max"] = zf, zmin, zmean, zmax
    # "fun name" signal: familiar words, unfamiliar combination (e.g. Skywalker hoolock gibbon)
    f["zipf_gap"] = f["zipf_max"] - f["zipf_full"]

    def overlap(row):
        pw = {w for w in re.findall(r"[a-z']+", row.prompt_text.lower()) if w not in STOP}
        aw = set(re.findall(r"[a-z']+", row.answer.lower()))
        return len(pw & aw) / max(len(aw), 1)
    f["prompt_overlap"] = [overlap(r) for r in df[["prompt_text", "answer"]].itertuples()]
    return f


def add_relative(df, f, cols):
    """Percentile of each feature WITHIN its prompt — rarity is relative to the category."""
    for c in cols:
        f[f"{c}_pct"] = f[c].groupby(df["prompt_uid"]).rank(pct=True)
        f[f"{c}_z"] = f[c].groupby(df["prompt_uid"]).transform(
            lambda x: (x - x.mean()) / (x.std() + 1e-9))
    return f


# ----------------------------------------------------------------------------- helpers
def softmax_by_group(scores, groups, T):
    s = pd.Series(scores / T, index=groups.index)
    s = s - s.groupby(groups).transform("max")
    e = np.exp(s)
    return (e / e.groupby(groups).transform("sum")).to_numpy()


def fit_temperature(scores, groups, is_k):
    best = (np.inf, 1.0)
    for T in np.logspace(-1.5, 1.5, 61):
        p = softmax_by_group(scores, groups, T)
        nll = -np.log(np.clip(p[is_k], 1e-12, None)).mean()
        best = min(best, (nll, T))
    return best[1], best[0]


def balanced_weights(y):
    counts = pd.Series(y).value_counts()
    return pd.Series(y).map(len(y) / (len(counts) * counts)).to_numpy()


# ----------------------------------------------------------------------------- main
def main(use_llm: bool, seed: int):
    MODELS.mkdir(exist_ok=True); RESULTS.mkdir(exist_ok=True)
    df = pd.read_csv(DATA / "sampled.csv", keep_default_na=False)
    df = df.sort_values(["split", "prompt_uid"]).reset_index(drop=True)

    print("Computing basic features...")
    X = basic_features(df)
    rel_cols = ["zipf_full", "zipf_min", "zipf_mean", "zipf_gap", "n_chars"]

    llm_path = DATA / "llm_features.csv"
    if use_llm and llm_path.exists():
        llm = pd.read_csv(llm_path, keep_default_na=False)
        merged = df[["prompt_uid", "norm"]].merge(llm, on=["prompt_uid", "norm"], how="left")
        covered = merged["lp_sum"].notna().mean()
        print(f"Using LLM features (coverage {covered:.0%} of rows; missing -> NaN, XGBoost handles it)")
        for c in LLM_COLS:
            X[c] = merged[c].to_numpy()
        rel_cols += ["lp_sum", "lp_mean", "pmi", "samp_partial"]
    else:
        print("No LLM features (run llm_features.py to add them).")
    X = add_relative(df, X, rel_cols)
    feat_names = list(X.columns)

    sp = {s: (df["split"] == s).to_numpy() for s in ["train", "val", "test"]}
    for s in sp:
        print(f"  {s}: {df.loc[sp[s], 'prompt_uid'].nunique()} prompts, {sp[s].sum():,} rows")

    # ---------------- Model A: tier classifier ----------------
    print("\n=== Model A: tier classifier ===")
    nk = (df["tier"] != "krillion").to_numpy()
    y = df["tier"].map({t: i for i, t in enumerate(TIERS)})
    tr, va, te = sp["train"] & nk, sp["val"] & nk, sp["test"] & nk
    clf = XGBClassifier(n_estimators=1000, max_depth=6, learning_rate=0.05, subsample=0.8,
                        colsample_bytree=0.8, objective="multi:softprob", eval_metric="mlogloss",
                        early_stopping_rounds=50, random_state=seed, n_jobs=-1)
    clf.fit(X[tr], y[tr], sample_weight=balanced_weights(y[tr]),
            eval_set=[(X[va], y[va])], sample_weight_eval_set=[balanced_weights(y[va])],
            verbose=False)
    pred = clf.predict(X[te])
    print(classification_report(y[te], pred, labels=range(len(TIERS)), target_names=TIERS,
                                digits=3, zero_division=0))
    cm = confusion_matrix(y[te], pred, labels=range(len(TIERS)))
    print("Confusion matrix (rows = true, cols = predicted):\n" +
          pd.DataFrame(cm, index=TIERS, columns=TIERS).to_string())
    tier_proba = clf.predict_proba(X)  # for every row (incl. krillion rows) -> expected points

    # ---------------- Model B: krillion ranker ----------------
    print("\n=== Model B: One-in-a-Krillion ranker ===")
    is_k = (df["tier"] == "krillion").astype(int).to_numpy()
    has_k = df.groupby("prompt_uid")["tier"].transform(lambda t: (t == "krillion").any()).to_numpy()
    qid = pd.factorize(df["prompt_uid"])[0]
    rtr, rva, rte = sp["train"] & has_k, sp["val"] & has_k, sp["test"] & has_k
    rk = XGBRanker(objective="rank:pairwise", n_estimators=1000, max_depth=6, learning_rate=0.05,
                   subsample=0.8, colsample_bytree=0.8, eval_metric="ndcg@10",
                   early_stopping_rounds=50, random_state=seed, n_jobs=-1)
    rk.fit(X[rtr], is_k[rtr], qid=qid[rtr],
           eval_set=[(X[rva], is_k[rva])], eval_qid=[qid[rva]], verbose=False)
    scores = rk.predict(X)

    g = df["prompt_uid"]
    T, nll = fit_temperature(scores[rva], g[rva], is_k[rva].astype(bool))
    print(f"Softmax temperature (fit on val): T={T:.3f}  val NLL={nll:.3f}")
    df["p_krillion"] = np.nan
    for m in (rva, rte, rtr):
        df.loc[m, "p_krillion"] = softmax_by_group(scores[m], g[m], T)
    for i, t in enumerate(TIERS):
        df[f"p_{t}"] = tier_proba[:, i]
    # E[points] = P(K)*100 + (1-P(K)) * sum_t P(t)*points_t
    base = sum(df[f"p_{t}"] * POINTS[t] for t in TIERS)
    df["exp_points"] = df["p_krillion"] * 100 + (1 - df["p_krillion"]) * base

    # ---------------- evaluation on test prompts ----------------
    rng = np.random.default_rng(seed)
    test = df[rte].copy()
    rows, preds = [], []
    for uid, gt in test.groupby("prompt_uid"):
        gt = gt.sort_values("p_krillion", ascending=False).reset_index(drop=True)
        rank = int(gt.index[gt["tier"] == "krillion"][0]) + 1
        n = len(gt)
        deep_pred = gt[gt[[f"p_{t}" for t in TIERS]].to_numpy().argmax(1) == TIERS.index("deepcut")]
        rows.append(dict(
            prompt_uid=uid, n_candidates=n, true_rank=rank,
            p_true=float(gt.loc[rank - 1, "p_krillion"]),
            top1=rank <= 1, top5=rank <= 5, top10=rank <= 10,
            rand_top1=1 / n, rand_top5=min(5, n) / n, rand_top10=min(10, n) / n,
            pts_top_ranked=gt.loc[0, "score"],
            pts_max_expected=gt.loc[gt["exp_points"].idxmax(), "score"],
            pts_random=gt["score"].mean(),
            pts_random_pred_deepcut=(deep_pred["score"].mean() if len(deep_pred) else np.nan)))
        top = gt.head(10)
        preds.append(top.assign(rank=range(1, len(top) + 1))[
            ["prompt_uid", "prompt_text", "rank", "answer", "tier", "score",
             "p_krillion", "exp_points"]])
    ev = pd.DataFrame(rows)
    pd.concat(preds).to_csv(RESULTS / "test_predictions.csv", index=False)

    print(f"\nTest prompts: {len(ev)}  (median candidates per prompt: {ev['n_candidates'].median():.0f})")
    print("Hit rate for the true One-in-a-Krillion answer (model vs random):")
    for k in (1, 5, 10):
        print(f"  top-{k:<2}: {ev[f'top{k}'].mean():.3f}   random: {ev[f'rand_top{k}'].mean():.3f}")
    print(f"  mean P(true answer): {ev['p_true'].mean():.3f}   median true rank: {ev['true_rank'].median():.0f}")
    print("\nMean points per prompt by decision rule (max 100):")
    for c, label in [("pts_top_ranked", "top-ranked candidate"),
                     ("pts_max_expected", "max expected points"),
                     ("pts_random_pred_deepcut", "random predicted-Deep-Cut"),
                     ("pts_random", "random candidate")]:
        print(f"  {label:<28} {ev[c].mean():6.1f}")
    print("Note: candidates are the downsampled archive list, so hit rates are optimistic vs the"
          "\nfull list. Rerun prepare_data.py with a larger --deepcuts to test a harder setting.")

    # ---------------- importances + save ----------------
    for name, model in [("tier classifier", clf), ("ranker", rk)]:
        imp = pd.Series(model.feature_importances_, index=feat_names).sort_values(ascending=False)
        print(f"\nTop features ({name}):\n" + imp.head(12).round(3).to_string())

    clf.save_model(MODELS / "tier_clf.json")
    rk.save_model(MODELS / "krillion_ranker.json")
    (MODELS / "meta.json").write_text(json.dumps(
        {"features": feat_names, "tiers": TIERS, "temperature": T, "use_llm": "lp_sum" in X}, indent=2))
    metrics = {
        "tier_macro_f1": float(f1_score(y[te], pred, average="macro")),
        "tier_accuracy": float((pred == y[te]).mean()),
        **{f"krillion_top{k}": float(ev[f"top{k}"].mean()) for k in (1, 5, 10)},
        **{f"random_top{k}": float(ev[f"rand_top{k}"].mean()) for k in (1, 5, 10)},
        **{c: float(ev[c].mean()) for c in ev.columns if c.startswith("pts_")},
        "temperature": float(T), "n_test_prompts": int(len(ev)),
    }
    (RESULTS / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print("\nSaved models/ and results/.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--seed", type=int, default=340)
    a = ap.parse_args()
    main(not a.no_llm, a.seed)
