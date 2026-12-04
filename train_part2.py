"""
Step 3: train Part 2 — the tier classifier and the One-in-a-Krillion ranker.

Reads   data/sampled.csv                 (prepare_data.py)
        data/llm_features.csv            (llm_features.py; optional — used if present)
Writes  models/tier_clf.json, models/krillion_ranker.json, models/meta.json
        results/<split>_predictions_<tag>.csv  (top-10 candidates + probabilities per prompt)
        results/metrics_<tag>.json, results/experiments.csv (one row per run)

Model A  Tier classifier: plankton / schooler / rare / deepcut.
         --tier-model multiclass (default): one XGBoost model, tiers treated as separate labels.
         --tier-model ordinal: tiers treated as ORDERED (Frank & Hall): three yes/no XGBoost
           models answer "is it above Plankton?", "above Schooler?", "above Rare?", and their
           answers are combined into a probability for each tier.
         Ordered metrics are always reported: within-one-tier accuracy, mean tier error,
         mean point error, and "big misses" (off by 2+ tiers).
         --tune-deepcut: before picking the most likely tier, multiply the Deep Cut
           probability by a factor w (0.5-3.0), choosing w on the VALIDATION set to give the
           best macro-F1. w > 1 means "call Deep Cut more readily". Only the tier labels
           change; the probabilities, expected points and the ranker are not affected.
Model B  Krillion ranker (XGBoost ranking, grouped by prompt). Scores are turned into
         probabilities with a softmax over each prompt's candidates; the softmax temperature
         is fit on the validation set so the probabilities are calibrated.
         --rank-labels graded (default): every answer gets a relevance by tier (Plankton 0,
           Schooler 1, Rare 2, Deep Cut 3, One in a Krillion 5), so every pair of answers
           teaches the ranker something. --rank-labels binary: only the winner counts (old).
         --rank-objective pairwise (default) | ndcg.
         --ensemble N: train N rankers with different seeds and average their scores.
Decision rules compared on test prompts:
         (1) top-ranked candidate, (2) max expected points, (3) random candidate,
         (4) random candidate the classifier calls Deep Cut.

Usage:  python train_part2.py --no-llm --tag baseline         # reports on VALIDATION
        python train_part2.py --no-llm --rank-labels binary --tier-model multiclass --ensemble 1  # old setup
        python train_part2.py --no-llm --ensemble 5 --tier-model ordinal --tag new
        python train_part2.py --no-llm --tier-model ordinal --tune-deepcut --tag dc
        python train_part2.py --no-llm --drop-group wordfreq --tag no_wordfreq
        python train_part2.py --no-llm --class-weights none --tag w_none
        python train_part2.py --no-llm --eval test --tag final  # final numbers only
        python train_part2.py --no-llm        # ignore llm_features.csv
        python train_part2.py --covered-only  # only prompts that have LLM features
        python train_part2.py --no-llm --clues data/gpt_clues.csv --covered-only   # Cooper's clues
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
# ranker relevance for --rank-labels graded; the winner gets a clear gap above Deep Cut
RANK_RELEVANCE = {"plankton": 0, "schooler": 1, "rare": 2, "deepcut": 3, "krillion": 5}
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

    zf, zmin, zmean, zmax, zfirst, zlast = [], [], [], [], [], []
    for s in a:
        zf.append(zipf_frequency(s, "en"))
        z = [zipf_frequency(t, "en") for t in tokenize(s, "en")] or [0.0]
        zmin.append(min(z)); zmean.append(float(np.mean(z))); zmax.append(max(z))
        zfirst.append(z[0]); zlast.append(z[-1])
    f["zipf_full"], f["zipf_min"], f["zipf_mean"], f["zipf_max"] = zf, zmin, zmean, zmax
    # last word is often the "head noun" (gibbon in Skywalker hoolock gibbon); first word the modifier
    f["zipf_first"], f["zipf_last"] = zfirst, zlast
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


# ----------------------------------------------------------------------------- clue files
SKIP_CLUE_COLS = {"prompt_uid", "norm", "candidate", "prompt_text", "prompt_type",
                  "word_count", "char_len",            # ids, text, or duplicates of our features
                  # answers from the archive itself (alias_matching.py output) -> would leak the
                  # real tier into the features, so they are never used as clues:
                  "matched_bank_answer", "true_tier", "true_score", "is_exact_match",
                  "is_alias_match", "is_playable", "passed_verifier"}


def prepare_clues(clues: pd.DataFrame) -> pd.DataFrame:
    """Accepts either the spec format (prompt_uid, norm, numeric columns) or the raw output of
    Cooper's generator (prompt_uid, candidate, generation_pass, pass_votes, verifier_score, ...).
    Re-normalizes candidates with OUR normalize() so they match data/sampled.csv exactly, turns
    text columns like generation_pass into 0/1 columns, and adds listed=1."""
    from prepare_data import normalize
    clues = clues.copy()
    if "candidate" in clues.columns:
        name = clues["candidate"].astype(str)
        if "matched_bank_answer" in clues.columns:
            # alias_matching.py found the archive spelling (e.g. "Bilbo Baggins" -> "Bilbo"):
            # use it only to line the clue up with the right archive answer
            mb = clues["matched_bank_answer"].astype(str)
            name = mb.where((mb != "") & (mb.str.lower() != "nan"), name)
        clues["norm"] = name.map(normalize)
    clues["listed"] = 1
    for c in list(clues.columns):
        if c in SKIP_CLUE_COLS or pd.api.types.is_numeric_dtype(clues[c]):
            continue
        num = pd.to_numeric(clues[c], errors="coerce")
        if num.notna().all():
            clues[c] = num                                  # numbers stored as text
        elif clues[c].nunique() <= 10:                      # e.g. generation_pass -> 0/1 columns
            clues = pd.concat([clues, pd.get_dummies(clues[c], prefix=c, dtype=int)], axis=1)
    keep = ["prompt_uid", "norm"] + [c for c in clues.columns if c not in SKIP_CLUE_COLS
                                     and pd.api.types.is_numeric_dtype(clues[c])]
    # one row per answer; if GPT listed it twice, keep the strongest evidence
    return clues[keep].groupby(["prompt_uid", "norm"], as_index=False).max()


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


def class_weights(y, mode):
    """balanced = rare tiers count as much as Deep Cut; sqrt = halfway; none = every row equal."""
    if mode == "none":
        return np.ones(len(y))
    w = balanced_weights(y)
    return np.sqrt(w) if mode == "sqrt" else w


class OrdinalTierModel:
    """Tiers are ordered (Plankton < Schooler < Rare < Deep Cut). Instead of one 4-way model,
    train K-1 = 3 yes/no models: P(tier > Plankton), P(tier > Schooler), P(tier > Rare).
    Then P(Plankton) = 1 - P(>P), P(Schooler) = P(>P) - P(>S), P(Rare) = P(>S) - P(>R),
    P(Deep Cut) = P(>R). (Frank & Hall, 2001.) Mistakes between neighbouring tiers become
    'smaller' than mistakes that jump several tiers."""

    def __init__(self, n_classes, **xgb_params):
        self.n_classes = n_classes
        self.models = [XGBClassifier(objective="binary:logistic", eval_metric="logloss",
                                     **xgb_params) for _ in range(n_classes - 1)]

    def fit(self, X, y, sample_weight=None, eval_set=None, sample_weight_eval_set=None, verbose=False):
        y = np.asarray(y)
        Xv, yv = eval_set[0]
        yv = np.asarray(yv)
        for k, m in enumerate(self.models):
            m.fit(X, (y > k).astype(int), sample_weight=sample_weight,
                  eval_set=[(Xv, (yv > k).astype(int))],
                  sample_weight_eval_set=sample_weight_eval_set, verbose=verbose)
        return self

    def predict_proba(self, X):
        above = np.column_stack([m.predict_proba(X)[:, 1] for m in self.models])
        above = np.minimum.accumulate(above, axis=1)          # keep P(>k) non-increasing in k
        ones, zeros = np.ones((len(above), 1)), np.zeros((len(above), 1))
        cum = np.hstack([ones, above, zeros])                  # P(>-1)=1 ... P(>last)=0
        p = np.clip(cum[:, :-1] - cum[:, 1:], 0, None)
        return p / p.sum(axis=1, keepdims=True)

    def predict(self, X):
        return self.predict_proba(X).argmax(axis=1)

    @property
    def feature_importances_(self):
        return np.mean([m.feature_importances_ for m in self.models], axis=0)

    def save_model(self, path):
        path = Path(path)
        for k, m in enumerate(self.models):
            m.save_model(path.with_name(f"{path.stem}_above{k}{path.suffix}"))


def ordered_metrics(y_true, y_pred, proba):
    """Metrics that respect the tier order (a Plankton called Deep Cut is worse than a Rare
    called Deep Cut)."""
    y_true, y_pred = np.asarray(y_true).astype(int), np.asarray(y_pred).astype(int)
    pts = np.array([POINTS[t] for t in TIERS])
    gap = np.abs(y_true - y_pred)
    return {
        "tier_within_one": float((gap <= 1).mean()),
        "tier_mean_error": float(gap.mean()),
        "tier_point_error": float(np.abs(pts[y_true] - pts[y_pred]).mean()),
        "tier_exp_point_error": float(np.abs(proba @ pts - pts[y_true]).mean()),
        "tier_big_misses": float((gap >= 2).mean()),
    }


GROUPS = ["surface", "wordfreq", "prompt", "relative", "llm", "clues"]


def group_of(col: str) -> str:
    """Which feature group a column belongs to (used by --drop-group)."""
    if re.search(r"_(pct|z)$", col):
        return "relative"
    if col.startswith("zipf_"):
        return "wordfreq"
    if col == "prompt_overlap":
        return "prompt"
    if col in LLM_COLS:
        return "llm"
    if col.startswith("clue_"):
        return "clues"
    return "surface"


# ----------------------------------------------------------------------------- main
def main(use_llm: bool, seed: int, covered_only: bool = False, clues_path: str | None = None,
         drop_groups=(), weight_mode: str = "balanced", eval_split: str = "val", tag: str = "run",
         tier_model: str = "multiclass", rank_labels: str = "graded",
         rank_objective: str = "pairwise", ensemble: int = 1, tune_deepcut: bool = False):
    MODELS.mkdir(exist_ok=True); RESULTS.mkdir(exist_ok=True)
    df = pd.read_csv(DATA / "sampled.csv", keep_default_na=False)
    if covered_only:
        # Use only prompts that have LLM features, so runs with and without --no-llm
        # are compared on exactly the same prompts.
        src = clues_path or (DATA / "llm_features.csv")
        covered = set(pd.read_csv(src, usecols=["prompt_uid"])["prompt_uid"])
        df = df[df["prompt_uid"].isin(covered)]
        print(f"--covered-only: keeping {df['prompt_uid'].nunique()} prompts covered by {src}")
    df = df.sort_values(["split", "prompt_uid"]).reset_index(drop=True)

    print("Computing basic features...")
    X = basic_features(df)
    rel_cols = ["zipf_full", "zipf_min", "zipf_mean", "zipf_gap", "zipf_last", "n_chars"]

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
    if clues_path:
        # External clue file (e.g. from Cooper's GPT generator): one row per (prompt_uid, norm)
        # plus any numeric columns. Answers the generator never listed get 0 (= "never said").
        clues = pd.read_csv(clues_path, keep_default_na=False)
        clues = prepare_clues(clues)
        clue_cols = [c for c in clues.columns if c not in ("prompt_uid", "norm")
                     and pd.api.types.is_numeric_dtype(clues[c])]
        covered_prompts = set(clues["prompt_uid"])
        m = df[["prompt_uid", "norm"]].merge(clues[["prompt_uid", "norm"] + clue_cols],
                                             on=["prompt_uid", "norm"], how="left")
        in_cov = df["prompt_uid"].isin(covered_prompts).to_numpy()
        for c in clue_cols:
            col = m[c].to_numpy(dtype=float, copy=True)
            col[np.isnan(col) & in_cov] = 0.0       # prompt was run, answer never came up
            X[f"clue_{c}"] = col                     # prompt never run -> stays NaN
        print(f"Using clue file {clues_path}: columns {clue_cols}; "
              f"{len(covered_prompts)} prompts covered; "
              f"{(m[clue_cols[0]].notna()).mean():.0%} of rows matched an answer the generator listed")
        rel_cols += [f"clue_{c}" for c in clue_cols]
    X = add_relative(df, X, rel_cols)
    if drop_groups:
        # dropping a group also drops its within-prompt (_pct/_z) versions
        base = lambda c: group_of(re.sub(r"_(pct|z)$", "", c))
        X = X[[c for c in X.columns if group_of(c) not in drop_groups and base(c) not in drop_groups]]
        print(f"Dropped feature groups: {list(drop_groups)}")
    feat_names = list(X.columns)
    print(f"{len(feat_names)} features | class weights: {weight_mode} | evaluating on: {eval_split.upper()}")
    print(f"Model A: {tier_model} | Model B: {rank_labels} labels, rank:{rank_objective}, "
          f"ensemble of {ensemble}")
    if eval_split == "test":
        print("  (TEST set: use this only for your final numbers, not for choosing settings)")

    sp = {s: (df["split"] == s).to_numpy() for s in ["train", "val", "test"]}
    for s in sp:
        print(f"  {s}: {df.loc[sp[s], 'prompt_uid'].nunique()} prompts, {sp[s].sum():,} rows")

    # ---------------- Model A: tier classifier ----------------
    print("\n=== Model A: tier classifier ===")
    nk = (df["tier"] != "krillion").to_numpy()
    y = df["tier"].map({t: i for i, t in enumerate(TIERS)})
    tr, va, te = sp["train"] & nk, sp["val"] & nk, sp[eval_split] & nk
    xgb_common = dict(n_estimators=1000, max_depth=6, learning_rate=0.05, subsample=0.8,
                      colsample_bytree=0.8, early_stopping_rounds=50, n_jobs=-1)
    if tier_model == "ordinal":
        clf = OrdinalTierModel(len(TIERS), random_state=seed, **xgb_common)
    else:
        clf = XGBClassifier(objective="multi:softprob", eval_metric="mlogloss",
                            random_state=seed, **xgb_common)
    clf.fit(X[tr], y[tr], sample_weight=class_weights(y[tr], weight_mode),
            eval_set=[(X[va], y[va])], sample_weight_eval_set=[class_weights(y[va], weight_mode)],
            verbose=False)
    tier_proba = clf.predict_proba(X)  # for every row (incl. krillion rows) -> expected points
    DC = TIERS.index("deepcut")

    def labels_from(proba, w):
        """Most likely tier after multiplying the Deep Cut probability by w (w=1: unchanged)."""
        p = proba.copy()
        p[:, DC] *= w
        return p.argmax(axis=1)

    dc_weight = 1.0
    if tune_deepcut:
        # choose w on VALIDATION only, then apply it unchanged to the evaluation split
        yv, pv = y[va].astype(int).to_numpy(), tier_proba[va]
        grid = np.round(np.arange(0.5, 3.0001, 0.1), 2)
        tune = []
        for w in grid:
            pr = labels_from(pv, w)
            tune.append(dict(w=w, macro_f1=f1_score(yv, pr, average="macro"),
                             deepcut_recall=float((pr[yv == DC] == DC).mean()),
                             deepcut_precision=float((yv[pr == DC] == DC).mean()) if (pr == DC).any() else 0.0,
                             rare_recall=float((pr[yv == TIERS.index("rare")] == TIERS.index("rare")).mean())))
        tune = pd.DataFrame(tune)
        dc_weight = float(tune.loc[tune["macro_f1"].idxmax(), "w"])
        tune.to_csv(RESULTS / f"deepcut_tuning_{tag}.csv", index=False)
        shown = tune[np.isclose(tune["w"] % 0.5, 0) | np.isclose(tune["w"], dc_weight)]
        print("Deep Cut cutoff tuning on VALIDATION (w = multiplier on P(Deep Cut)):")
        print(shown.round(3).to_string(index=False))
        print(f"-> chosen w = {dc_weight:g}  (full table: results/deepcut_tuning_{tag}.csv)")
        if eval_split == "val":
            print("  note: w was chosen on these same validation questions, so this score is a bit optimistic")
    pred = labels_from(tier_proba[te], dc_weight)
    print(classification_report(y[te], pred, labels=range(len(TIERS)), target_names=TIERS,
                                digits=3, zero_division=0))
    cm = confusion_matrix(y[te], pred, labels=range(len(TIERS)))
    cm_df = pd.DataFrame(cm, index=[f"true_{t}" for t in TIERS], columns=[f"pred_{t}" for t in TIERS])
    print("Confusion matrix (rows = true, cols = predicted):\n" +
          pd.DataFrame(cm, index=TIERS, columns=TIERS).to_string())
    cm_df.to_csv(RESULTS / f"confusion_{tag}.csv")
    om = ordered_metrics(y[te], pred, tier_proba[te])
    print(f"Ordered view: within one tier {om['tier_within_one']:.1%} | mean tier error "
          f"{om['tier_mean_error']:.2f} | mean point error {om['tier_point_error']:.1f} pts | "
          f"expected-point error {om['tier_exp_point_error']:.1f} pts | off by 2+ tiers "
          f"{om['tier_big_misses']:.1%}")

    # ---------------- Model B: krillion ranker ----------------
    print("\n=== Model B: One-in-a-Krillion ranker ===")
    is_k = (df["tier"] == "krillion").astype(int).to_numpy()
    has_k = df.groupby("prompt_uid")["tier"].transform(lambda t: (t == "krillion").any()).to_numpy()
    qid = pd.factorize(df["prompt_uid"])[0]
    rtr, rva = sp["train"] & has_k, sp["val"] & has_k
    rte = sp[eval_split] & has_k
    if rank_labels == "graded":
        rel = df["tier"].map(RANK_RELEVANCE).fillna(0).astype(int).to_numpy()
    else:
        rel = is_k
    rankers, all_scores = [], []
    for i in range(ensemble):
        rk = XGBRanker(objective=f"rank:{rank_objective}", n_estimators=1000, max_depth=6,
                       learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                       eval_metric="ndcg@10", early_stopping_rounds=50,
                       random_state=seed + 1000 * i, n_jobs=-1)
        rk.fit(X[rtr], rel[rtr], qid=qid[rtr],
               eval_set=[(X[rva], rel[rva])], eval_qid=[qid[rva]], verbose=False)
        s_i = rk.predict(X)
        # rank each answer within its own question (1.0 = best in that question), so every
        # ranker gets an equal vote no matter how spread out its raw scores are
        all_scores.append(pd.Series(s_i).groupby(df["prompt_uid"].to_numpy()).rank(pct=True).to_numpy())
        rankers.append(rk)
    scores = np.mean(all_scores, axis=0)
    if ensemble > 1:
        print(f"Averaged {ensemble} rankers (seeds {seed}, {seed + 1000}, ...)")

    g = df["prompt_uid"]
    T, nll = fit_temperature(scores[rva], g[rva], is_k[rva].astype(bool))
    print(f"Softmax temperature (fit on val): T={T:.3f}  val NLL={nll:.3f}")
    df["p_krillion"] = np.nan
    for m in (rtr, rva, sp["test"] & has_k):
        df.loc[m, "p_krillion"] = softmax_by_group(scores[m], g[m], T)
    for i, t in enumerate(TIERS):
        df[f"p_{t}"] = tier_proba[:, i]
    # E[points] = P(K)*100 + (1-P(K)) * sum_t P(t)*points_t
    base = sum(df[f"p_{t}"] * POINTS[t] for t in TIERS)
    df["exp_points"] = df["p_krillion"] * 100 + (1 - df["p_krillion"]) * base

    # ---------------- evaluation on the chosen split ----------------
    rng = np.random.default_rng(seed)
    test = df[rte].copy()
    rows, preds = [], []
    for uid, gt in test.groupby("prompt_uid"):
        gt = gt.sort_values("p_krillion", ascending=False).reset_index(drop=True)
        rank = int(gt.index[gt["tier"] == "krillion"][0]) + 1
        n = len(gt)
        deep_pred = gt[labels_from(gt[[f"p_{t}" for t in TIERS]].to_numpy(), dc_weight) == DC]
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
    pd.concat(preds).to_csv(RESULTS / f"{eval_split}_predictions_{tag}.csv", index=False)

    print(f"\n{eval_split.capitalize()} prompts: {len(ev)}  (median candidates per prompt: {ev['n_candidates'].median():.0f})")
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
    rank_imp = np.mean([r.feature_importances_ for r in rankers], axis=0)
    for name, values in [("tier classifier", clf.feature_importances_), ("ranker", rank_imp)]:
        imp = pd.Series(values, index=feat_names).sort_values(ascending=False)
        print(f"\nTop features ({name}):\n" + imp.head(12).round(3).to_string())

    clf.save_model(MODELS / "tier_clf.json")
    for i, r in enumerate(rankers):
        r.save_model(MODELS / (f"krillion_ranker_{i}.json" if ensemble > 1 else "krillion_ranker.json"))
    (MODELS / "meta.json").write_text(json.dumps(
        {"features": feat_names, "tiers": TIERS, "temperature": T, "use_llm": "lp_sum" in X,
         "tier_model": tier_model, "rank_labels": rank_labels, "rank_objective": rank_objective,
         "ensemble": ensemble, "deepcut_weight": dc_weight}, indent=2))
    metrics = {
        "tier_macro_f1": float(f1_score(y[te], pred, average="macro")),
        "tier_accuracy": float((pred == y[te]).mean()),
        "deepcut_weight": dc_weight,
        "deepcut_recall": float((pred[np.asarray(y[te]).astype(int) == DC] == DC).mean()),
        **om,
        **{f"krillion_top{k}": float(ev[f"top{k}"].mean()) for k in (1, 5, 10)},
        **{f"random_top{k}": float(ev[f"rand_top{k}"].mean()) for k in (1, 5, 10)},
        **{c: float(ev[c].mean()) for c in ev.columns if c.startswith("pts_")},
        "temperature": float(T), "n_eval_prompts": int(len(ev)),
    }
    (RESULTS / f"metrics_{tag}.json").write_text(json.dumps(metrics, indent=2))
    # one row per run -> results/experiments.csv is your results table
    row = {"tag": tag, "eval_split": eval_split, "dropped": "+".join(drop_groups) or "-",
           "class_weights": weight_mode, "llm": "lp_sum" in X, "clues": bool(clues_path),
           "covered_only": covered_only, "n_features": len(feat_names),
           "tier_model": tier_model, "rank_labels": rank_labels,
           "rank_objective": rank_objective, "ensemble": ensemble, "tune_deepcut": tune_deepcut,
           "n_train_rows": int(tr.sum()), **{k: round(v, 4) for k, v in metrics.items()}}
    log = RESULTS / "experiments.csv"
    new = pd.DataFrame([row])
    if log.exists():   # re-write so new columns line up with older runs (blank for old rows)
        new = pd.concat([pd.read_csv(log), new], ignore_index=True)
    new.to_csv(log, index=False)
    print(f"\nSaved models/ and results/ (this run logged as '{tag}' in results/experiments.csv).")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--seed", type=int, default=340)
    ap.add_argument("--clues", default=None,
                    help="CSV with prompt_uid, norm + numeric clue columns (e.g. data/gpt_clues.csv)")
    ap.add_argument("--covered-only", action="store_true",
                    help="only prompts that have LLM features (for fair with/without comparisons)")
    ap.add_argument("--drop-group", action="append", default=[], choices=GROUPS,
                    help="leave out a feature group (repeatable): " + ", ".join(GROUPS))
    ap.add_argument("--class-weights", default="balanced", choices=["balanced", "sqrt", "none"])
    ap.add_argument("--eval", default="val", choices=["val", "test"],
                    help="split to report on; use test only for final numbers")
    ap.add_argument("--tag", default="run", help="name for this run in results/experiments.csv")
    ap.add_argument("--tier-model", default="multiclass", choices=["multiclass", "ordinal"],
                    help="Model A: separate labels (multiclass) or ordered tiers (ordinal)")
    ap.add_argument("--rank-labels", default="graded", choices=["graded", "binary"],
                    help="Model B: graded relevance by tier, or winner-only (old behaviour)")
    ap.add_argument("--rank-objective", default="pairwise", choices=["pairwise", "ndcg"])
    ap.add_argument("--ensemble", type=int, default=1, help="Model B: number of rankers to average")
    ap.add_argument("--tune-deepcut", action="store_true",
                    help="Model A: choose the Deep Cut cutoff on validation (more Deep Cuts caught)")
    a = ap.parse_args()
    main(not a.no_llm, a.seed, a.covered_only, a.clues,
         tuple(a.drop_group), a.class_weights, a.eval, a.tag,
         a.tier_model, a.rank_labels, a.rank_objective, a.ensemble, a.tune_deepcut)
