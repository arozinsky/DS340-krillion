"""
Day-by-day scores: what the model predicted vs what the archive says.

For every question that Cooper's generator covered (data/candidates_all.csv), this script
1. scores GPT's list with the saved Part 2 models (same code and play rule as predict.py),
2. takes the model's #1 pick,
3. records the points Part 2 PREDICTED for that pick (from Model A's tier, e.g. Deep Cut = 85),
4. looks up the pick's REAL tier in the archive (e.g. Rare = 60; not in the answer bank = 0).

Then it adds the questions up by dive day and prints, for each day, the predicted and real
totals and averages, plus an overall summary by split.

    python daily_scores.py                          # all days
    python daily_scores.py --split test             # only test days
    python daily_scores.py --out results/my.csv     # where to save the per-day table

Saves:
    results/daily_scores.csv       one row per day
    results/daily_questions.csv    one row per question (pick, predicted tier/points, real tier/points)

Note: train days are questions the models were trained on, so their scores are optimistic.
Validation and test days are the fair ones.
Uses the models in models/ (the last train_part2.py run).
"""
import argparse
from pathlib import Path

import pandas as pd

from predict import DATA, RESULTS, build_features, load_models, score_candidates
from prepare_data import normalize
from train_part2 import POINTS

ORDER = ["krillion", "deepcut", "rare", "schooler", "tooclever", "plankton", "not in bank"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", default="data/candidates_all.csv")
    ap.add_argument("--split", choices=["all", "train", "val", "test"], default="all")
    ap.add_argument("--out", default=str(RESULTS / "daily_scores.csv"))
    a = ap.parse_args()

    meta, clf, rankers = load_models()
    cands = pd.read_csv(a.candidates, keep_default_na=False)
    prompts = pd.read_csv(DATA / "prompts.csv", keep_default_na=False).set_index("prompt_uid")
    split = pd.read_csv(DATA / "sampled.csv", usecols=["prompt_uid", "split"]).drop_duplicates() \
              .set_index("prompt_uid")["split"]

    uids = sorted(set(cands["prompt_uid"]) & set(prompts.index) & set(split.index))
    if a.split != "all":
        uids = [u for u in uids if split[u] == a.split]
    print(f"Scoring {len(uids)} questions ...")

    ans = pd.read_csv(DATA / "answers.csv", keep_default_na=False,
                      usecols=["prompt_uid", "answer", "tier", "score"])
    ans = ans[ans["prompt_uid"].isin(uids)].copy()
    ans["norm"] = ans["answer"].map(normalize)
    ans = ans.sort_values("score", ascending=False).drop_duplicates(["prompt_uid", "norm"])
    bank = {u: dict(zip(g["norm"], zip(g["tier"], g["score"]))) for u, g in ans.groupby("prompt_uid")}

    rows = []
    for i, u in enumerate(uids, 1):
        text = prompts.at[u, "prompt_text"]
        df, X, _ = build_features(cands[cands["prompt_uid"] == u], text, meta)
        if df.empty:
            continue
        out = score_candidates(df, X, meta, clf, rankers)
        b = bank.get(u, {})
        real = [b.get(n, ("not in bank", 0)) for n in out["norm"]]
        pick = out.loc[0]
        real_tier, real_pts = real[0]
        # fallback: first answer in the model's order that the game accepts (in the archive)
        fb = next((i for i, (t, _) in enumerate(real) if t != "not in bank"), None)
        # alternative play rule: highest expected points (with and without fallback)
        order_e = out["exp_points"].to_numpy().argsort()[::-1]
        real_e = [real[i] for i in order_e]
        fb_e = next((r for r in real_e if r[0] != "not in bank"), None)
        rows.append(dict(
            date=prompts.at[u, "date"], day_number=prompts.at[u, "day_number"], split=split[u],
            prompt_uid=u, prompt_text=text, pick=pick["answer"],
            predicted_tier=pick["predicted_tier"], predicted_points=POINTS[pick["predicted_tier"]],
            p_krillion=round(float(pick["p_krillion"]), 3), exp_points=round(float(pick["exp_points"]), 1),
            real_tier=real_tier, real_points=float(real_pts),
            best_in_list=float(max(p for _, p in real)),
            random_answer=float(sum(p for _, p in real) / len(real)),
            fallback_pick=out.loc[fb, "answer"] if fb is not None else "",
            fallback_rank=(fb + 1) if fb is not None else None,
            fallback_tier=real[fb][0] if fb is not None else "none accepted",
            fallback_points=float(real[fb][1]) if fb is not None else 0.0,
            exp_pick_points=float(real_e[0][1]),
            exp_fallback_points=float(fb_e[1]) if fb_e is not None else 0.0,
        ))
        if i % 100 == 0:
            print(f"  {i}/{len(uids)}")
    q = pd.DataFrame(rows)
    q["tier_match"] = q["predicted_tier"] == q["real_tier"].replace({"tooclever": "plankton"})
    q["difference"] = q["real_points"] - q["predicted_points"]

    # ---------- per day
    day = q.groupby(["date", "day_number", "split"]).agg(
        questions=("prompt_uid", "size"),
        predicted_total=("predicted_points", "sum"),
        real_total=("real_points", "sum"),
        predicted_avg=("predicted_points", "mean"),
        real_avg=("real_points", "mean"),
        best_possible_avg=("best_in_list", "mean"),
        best_possible_total=("best_in_list", "sum"),
        random_total=("random_answer", "sum"),
        fallback_total=("fallback_points", "sum"),
        exp_total=("exp_pick_points", "sum"),
        exp_fallback_total=("exp_fallback_points", "sum"),
        tiers_correct=("tier_match", "sum"),
        krillions_found=("real_tier", lambda s: int((s == "krillion").sum())),
    ).reset_index()
    day["difference_avg"] = day["real_avg"] - day["predicted_avg"]
    day = day.round(1)

    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    day.to_csv(out_path, index=False)
    q_path = out_path.with_name("daily_questions.csv")
    q.to_csv(q_path, index=False)

    pd.set_option("display.width", 200, "display.max_rows", 500)
    show = day[["date", "split", "questions", "predicted_avg", "real_avg", "difference_avg",
                "predicted_total", "real_total", "tiers_correct", "krillions_found"]]
    print("\n=== Per day: model's #1 pick, predicted points (Part 2) vs real points (archive) ===")
    print(show.to_string(index=False))

    # ---------- simulated daily games (days with all 7 prompts; max 700 points)
    games = day[day["questions"] == 7]
    print("\n=== Simulated daily game: total points over the day's 7 prompts (max 700) ===")
    print(f"{'split':<7}{'games':>7}{'model pick':>12}{'w/ fallback':>13}{'random GPT':>12}{'best in list':>14}{'model > random':>16}")
    for name in ["train", "val", "test", "ALL"]:
        g = games if name == "ALL" else games[games["split"] == name]
        if len(g):
            print(f"{name:<7}{len(g):>7}{g['real_total'].mean():>12.1f}{g['fallback_total'].mean():>13.1f}"
                  f"{g['random_total'].mean():>12.1f}"
                  f"{g['best_possible_total'].mean():>14.1f}"
                  f"{(g['real_total'] > g['random_total']).mean():>16.0%}")
    print("(model pick and random: a rejected answer scores 0. w/ fallback: if the pick is rejected, play the")
    print(" model's next answer until one is accepted. best in list = best accepted answer GPT listed)")
    print("\n=== Play rule comparison on the same games: highest P(One in a Krillion) vs highest expected points ===")
    print(f"{'split':<7}{'games':>7}{'P(K) pick':>11}{'exp pick':>10}{'P(K) + fallback':>17}{'exp + fallback':>16}")
    for name in ["train", "val", "test", "ALL"]:
        g = games if name == "ALL" else games[games["split"] == name]
        if len(g):
            print(f"{name:<7}{len(g):>7}{g['real_total'].mean():>11.1f}{g['exp_total'].mean():>10.1f}"
                  f"{g['fallback_total'].mean():>17.1f}{g['exp_fallback_total'].mean():>16.1f}")
    fbq = q[q["real_tier"] == "not in bank"]
    if len(fbq):
        print(f"Fallback used on {len(fbq)} of {len(q)} questions; accepted answer found at median "
              f"rank {fbq['fallback_rank'].median():.0f}, worth {fbq['fallback_points'].mean():.1f} pts on average")

    # ---------- overall
    print("\n=== Overall (average per question; max 100) ===")
    print(f"{'split':<7}{'days':>6}{'questions':>11}{'predicted':>11}{'real':>8}{'real-pred':>11}"
          f"{'best in list':>14}{'tier right':>12}{'krillions':>11}")
    groups = [(s, q[q["split"] == s]) for s in ["train", "val", "test"] if (q["split"] == s).any()]
    for name, g in groups + [("ALL", q)]:
        print(f"{name:<7}{g['date'].nunique():>6}{len(g):>11}{g['predicted_points'].mean():>11.1f}"
              f"{g['real_points'].mean():>8.1f}{g['difference'].mean():>+11.1f}"
              f"{g['best_in_list'].mean():>14.1f}{g['tier_match'].mean():>12.0%}"
              f"{int((g['real_tier'] == 'krillion').sum()):>11}")
    print("(train days were used to train the models, so they look better than they are)")

    print("\n=== Predicted tier vs real tier of the model's pick (number of questions) ===")
    ct = pd.crosstab(q["predicted_tier"], q["real_tier"])
    ct = ct.reindex(index=[t for t in ["deepcut", "rare", "schooler", "plankton"] if t in ct.index],
                    columns=[t for t in ORDER if t in ct.columns], fill_value=0)
    print(ct.to_string())

    print(f"\nSaved {out_path} (per day) and {q_path} (per question)")


if __name__ == "__main__":
    main()
