# One in a Krillion: predicting the rarest Krillion answer

DS340 Final Project, Anna Rozinsky and Cooper Hassman

[Krillion](https://krillion.io) is a daily trivia game with seven prompts. Each answer is scored by how rare it is:
Plankton (10), Too Clever (15), Schooler (30), Rare (60), Deep Cut (85), One in a Krillion (100). An invalid answer
scores 0. This project builds a pipeline that, given a Krillion prompt, generates candidate answers with an LLM and
uses two XGBoost models to choose the answer most likely to score the most points.

## Setup

```bash
pip install -r requirements.txt
pip install python-dotenv                # used by the answer generator to read .env
```

## How to run the full pipeline

```bash
python scrape_krillion.py                                  # 1. scrape the archive
python prepare_data.py                                     # 2. clean, split by date, downsample
python openai_answer_bank_gen.py --sample 0                # 3. generate GPT candidates (all prompts; uses the API)
                                                           #    copy data/candidates.csv to data/candidates_all.csv
python train_part2.py --no-llm --class-weights sqrt --covered-only \
    --clues data/candidates_all.csv --tier-model ordinal --eval test --tag deploy   # 4. train final models
python predict.py "Name a type of pepper"                  # 5. play a new prompt
python predict.py --evaluate test                          # 6. end-to-end score on test prompts
python daily_scores.py --split test                        # 7. simulated daily games
```

`data/`, `models/` and `results/` are not committed; the scripts above recreate them.

## Files

| File | Part | What it does |
|---|---|---|
| `scrape_krillion.py` | Data | Scrapes the Krillion answer archive into CSVs |
| `prepare_data.py` | Data | Cleans answers, splits prompts into train/val/test, downsamples Deep Cuts |
| `openai_answer_bank_gen.py` | Part 1 | Generates candidate answers for each prompt with GPT |
| `train_part2.py` | Part 2 | Trains and evaluates Model A (tier classifier) and Model B (One in a Krillion ranker) |
| `predict.py` | Part 2 | Uses the trained models on a new prompt, or scores the full pipeline on archive prompts |
| `daily_scores.py` | Evaluation | Simulates daily 7-prompt games and compares predicted vs real points |
| `requirements.txt` | Setup | Python packages |

### `scrape_krillion.py`
Scrapes each dated page of `krilliongame.com/krillion-answers/YYYY-MM-DD/`. Every page embeds its full answer data as
JSON in a `<script id="krilling-practice-data">` tag, which the script parses with BeautifulSoup.

- **Writes:** `data/prompts.csv` (prompt_uid, date, day_number, prompt_id, prompt_text, n_answers),
  `data/answers.csv` (prompt_uid, answer, tier, score), and cached raw JSON in `data/raw/`.
- **Data collected:** July 16 – November 16, 2026 (game days 1–124; 123 days, 861 prompts, 1.3M answers).
- **Usage:** `python scrape_krillion.py` (all dates) or `python scrape_krillion.py --limit 3` (quick test).

### `prepare_data.py`
Prepares the archive for training.
- Normalizes answers (accents removed, lowercase, leading "the" dropped) so spellings match, and removes junk rows.
- Merges Too Clever into Plankton (522 answers, 0.04% of the archive: too few to learn as a separate class).
- Splits prompts **by date**: oldest 70% of days train, next 15% validation, newest 15% test. A day never spans two sets.
- About 93% of answers are Deep Cuts, so it keeps every non-Deep-Cut answer plus 50 random Deep Cuts per prompt;
  the `weight` column records how many real Deep Cuts each sampled row stands for.

- **Reads:** `data/prompts.csv`, `data/answers.csv`. **Writes:** `data/sampled.csv`.
- **Usage:** `python prepare_data.py`; `--deepcuts 100` keeps more Deep Cuts; `--random-split 1` splits whole days at
  random (seed 1) instead of by date, as a robustness check. Run with no flags to return to the date split.

### `openai_answer_bank_gen.py` (Part 1)
Given a prompt, generates a bank of candidate answers with successive GPT calls (`gpt-4o-mini`).
- Routes each prompt to one of three types: `letter_constrained`, `general_deep_cut` or `open_ended`.
- Generates in passes: an "obvious anchor" pass at low temperature, then "exclude-the-obvious" deep-cut passes at
  higher temperature (letter prompts get broad generation plus a strict Python letter filter).
- Normalizes text, then an LLM verifier scores each answer 1–5 for validity; answers scoring 4–5 are kept
  (5 for open-ended prompts).
- Saves metadata used by Part 2 as clue features: prompt_type, generation_pass, pass_votes, verifier_score.

- **Writes:** `data/candidates.csv` (the full run is kept as `data/candidates_all.csv`).
- **Usage:** `python openai_answer_bank_gen.py --sample 10 --seed 42` (10 random prompts) or `--sample 0` (all prompts).
  Needs `OPENAI_API_KEY`.

### `train_part2.py` (Part 2)
Builds features for every archive answer and trains the two XGBoost models.

**Features (58 in the final model):** surface features (length, word count, capitals, special characters), word
frequency (wordfreq Zipf scores for the whole phrase and its words), prompt overlap, relative features (each feature's
percentile and z-score within its prompt), and GPT clues from Part 1 (which pass listed the answer, number of passes,
verifier score, whether it was listed).

**Model A: tier classifier.** Predicts Plankton, Schooler, Rare or Deep Cut. The final version is ordinal: three
yes/no XGBoost models ("above Plankton?", "above Schooler?", "above Rare?") combined into tier probabilities, with
square-root class weights for the imbalanced tiers. One in a Krillion is left to Model B.

**Model B: One in a Krillion ranker.** An XGBoost ranker that compares answers within a prompt, trained with graded
labels (Plankton 0, Schooler 1, Rare 2, Deep Cut 3, One in a Krillion 5). Scores are turned into probabilities with a
softmax within each prompt; the temperature is fit on validation.

The two are combined into expected points: `P(K)·100 + (1 − P(K))·Σ P(tier)·points(tier)`.

- **Reads:** `data/sampled.csv` and the GPT clue file (`--clues`). **Writes:** `models/` (model files + `meta.json`),
  `results/` (metrics, confusion matrix, top-10 predictions), and one row per run in `results/experiments.csv`.
- **Main options:** `--clues FILE`, `--covered-only`, `--class-weights balanced|sqrt|none`,
  `--tier-model multiclass|ordinal`, `--rank-labels graded|binary`, `--eval val|test`, `--seed N`, `--tag NAME`,
  `--drop-group GROUP` (ablations), `--ensemble N`, `--tune-deepcut`. Keep `--no-llm` in the command: it turns
  off features from an earlier local-LLM experiment that is no longer part of the project. Settings were chosen on
  validation; use `--eval test` only for final numbers.

### `predict.py` (Part 2)
Uses the trained models.
- **Live mode:** `python predict.py "Name a mythical creature" [--top 15] [--save]` runs the Part 1 generator on the
  prompt, computes the same features, applies both models, and prints the ranked answers (sorted by One in a Krillion
  probability, ties broken by expected points) and the answer to play. Needs `OPENAI_API_KEY`; about 20–60 seconds.
- **Evaluation mode:** `python predict.py --evaluate test` scores the full pipeline on archive prompts using the GPT
  lists already generated (no API calls): the model's pick vs a random GPT answer vs the best answer in GPT's list.
  Writes `results/end_to_end_<split>.csv`.

Uses whatever is in `models/`, so retrain the final configuration first.

### `daily_scores.py` (evaluation)
For every prompt GPT covered, takes the model's #1 pick, compares the points Part 2 predicted (from Model A's tier)
with the real archive points (0 if rejected), and adds them up by day. Also simulates full 7-prompt daily games
(max 700) for: the model's pick, the model with a retry on rejected answers (next choice until accepted), a random GPT
answer, and the best answer GPT listed. It also compares the two play rules from the proposal (highest One in a
Krillion probability vs highest expected points), with and without retries.

- **Writes:** `results/daily_scores.csv` (per day), `results/daily_questions.csv` (per prompt).
- **Usage:** `python daily_scores.py` or `python daily_scores.py --split test`. Train days were used for training, so
  report the val/test rows.

## Results (test set: the 17 newest days, 125 prompts)

| Measure | Result | Baseline |
|---|---|---|
| Model A: answers within one tier | 98.9% | — |
| Model A: macro-F1 | 0.51 | 0.21 (always guess Rare) |
| Model B: One in a Krillion ranked first (archive lists) | 23% | 0.7% random |
| Points per prompt, full pipeline on GPT lists | 42.7 | 30.9 random GPT answer |
| Points per daily game (max 700) | 302 | 216 random play |
| Points per daily game with retries on rejected answers | 436 | 286 random valid answers |
| Points per daily game, highest-expected-points rule instead | 283 (432 with retries) | 216 random play |

The main limits are answer validity (35% of the model's picks were not in Krillion's answer bank) and the generator's
recall of the rarest answers (it listed the One in a Krillion for 6 of 125 test prompts).
