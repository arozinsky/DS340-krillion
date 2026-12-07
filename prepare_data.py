"""
Step 1: clean the scraped archive, split by date, and downsample Deep Cuts.

Reads   data/prompts.csv, data/answers.csv   (from scrape_krillion.py)
Writes  data/sampled.csv                     (one row per kept answer)

Why downsample: ~97% of answers are Deep Cut. We keep EVERY non-Deep-Cut answer
(Plankton / Too Clever / Schooler / Rare / One in a Krillion) and a random sample
of Deep Cuts per prompt. `weight` records how many real Deep Cuts each sampled
row stands for, in case you want true-distribution metrics later.

Usage:  python prepare_data.py                    # 50 Deep Cuts per prompt, split by date
        python prepare_data.py --deepcuts 100
        python prepare_data.py --random-split 1    # split whole DAYS at random (seed 1)

--random-split N shuffles the dive days with seed N before cutting 70/15/15, so train, val and
test each mix old and new questions. Whole days stay together (a day's questions never span two
sets). The Deep Cut sample is the same either way; only the split column changes. Run
`python prepare_data.py` with no flag to go back to the date split.
"""
import argparse
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path("data")
SAFE_PUNCT = set(" '’-.,&()!?:/")


def normalize(s: str) -> str:
    """Lowercase, strip accents/extra spaces, drop a leading 'the '."""
    s = unicodedata.normalize("NFKD", str(s))
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = re.sub(r"\s+", " ", s.casefold()).strip()
    s = re.sub(r"^the ", "", s)
    return s


def is_junk(ans: str) -> bool:
    """Heuristic filter for garbage rows like '!!iikb& a'na 21'. Keeps "'O'u"."""
    a = str(ans).strip()
    if sum(c.isalpha() for c in a) < 2:
        return True
    if len(a) >= 2 and not a[0].isalnum() and not a[1].isalnum():
        return True  # starts with 2+ symbols
    ok = sum(c.isalnum() or c in SAFE_PUNCT for c in a)
    return ok / len(a) < 0.85


def main(n_deepcuts: int, val_frac: float, test_frac: float, seed: int, random_split=None):
    prompts = pd.read_csv(DATA / "prompts.csv")
    answers = pd.read_csv(DATA / "answers.csv", keep_default_na=False)
    print(f"Loaded {len(prompts)} prompts, {len(answers):,} answers")

    # --- clean -------------------------------------------------------------
    junk = answers["answer"].map(is_junk)
    print(f"Dropping {junk.sum():,} junk rows, e.g. {answers.loc[junk, 'answer'].head(5).tolist()}")
    answers = answers[~junk].copy()
    answers["norm"] = answers["answer"].map(normalize)
    answers = (answers.sort_values("score", ascending=False)
                      .drop_duplicates(["prompt_uid", "norm"])
                      .copy())
    answers["tier_raw"] = answers["tier"]
    # Too Clever is ~0-1 answers per prompt: fold it into Plankton.
    answers["tier"] = answers["tier"].replace({"tooclever": "plankton"})

    # --- split by date, or by randomly shuffled days (never split a day across sets)
    dates = sorted(prompts["date"].unique())
    if random_split is not None:
        dates = list(np.random.default_rng(random_split).permutation(dates))
        print(f"Random split of days (seed {random_split})")
    else:
        print("Date split: oldest days train, newest days test")
    n = len(dates)
    n_test, n_val = max(1, round(n * test_frac)), max(1, round(n * val_frac))
    split_of = {d: "train" for d in dates[: n - n_val - n_test]}
    split_of.update({d: "val" for d in dates[n - n_val - n_test: n - n_test]})
    split_of.update({d: "test" for d in dates[n - n_test:]})
    prompts["split"] = prompts["date"].map(split_of)
    answers = answers.merge(prompts[["prompt_uid", "date", "split", "prompt_text"]], on="prompt_uid")

    # --- downsample Deep Cuts ----------------------------------------------
    rng = np.random.default_rng(seed)
    parts = []
    for uid, g in answers.groupby("prompt_uid", sort=False):
        keep = g[g["tier"] != "deepcut"].assign(weight=1.0)
        deep = g[g["tier"] == "deepcut"]
        if len(deep):
            k = min(n_deepcuts, len(deep))
            idx = rng.choice(len(deep), size=k, replace=False)
            keep = pd.concat([keep, deep.iloc[idx].assign(weight=len(deep) / k)])
        parts.append(keep)
    out = pd.concat(parts, ignore_index=True)

    no_k = set(out["prompt_uid"]) - set(out.loc[out["tier"] == "krillion", "prompt_uid"])
    if no_k:
        print(f"Warning: {len(no_k)} prompts have no One in a Krillion answer after cleaning")

    cols = ["prompt_uid", "date", "split", "prompt_text", "answer", "norm",
            "tier", "tier_raw", "score", "weight"]
    out[cols].to_csv(DATA / "sampled.csv", index=False)

    print(f"\nWrote data/sampled.csv: {len(out):,} rows")
    print(out.groupby("split")["prompt_uid"].nunique().rename("prompts").to_string())
    rng_dates = out.groupby("split")["date"].agg(["min", "max", "nunique"]).rename(
        columns={"min": "first day", "max": "last day", "nunique": "days"})
    print("\nDays in each set:\n" + rng_dates.to_string())
    print("\nRows per tier:\n" + out["tier"].value_counts().to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--deepcuts", type=int, default=50, help="Deep Cuts kept per prompt")
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--test-frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=340)
    ap.add_argument("--random-split", type=int, default=None, metavar="SEED",
                    help="split whole days at random with this seed instead of by date")
    a = ap.parse_args()
    main(a.deepcuts, a.val_frac, a.test_frac, a.seed, a.random_split)
