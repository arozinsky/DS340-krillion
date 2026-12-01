"""
Standalone Alias-Aware Evaluator for Krillion Candidate Banks.

3-Step Hybrid Matching:
  1. Deterministic normalization (Unicode accent stripping, lowercase, punctuation/article cleanup)
  2. Fast fuzzy shortlist retrieval via rapidfuzz (top 7 closest strings in the prompt's answer bank)
  3. Strict Alias-Only LLM Judge (gpt-4o-mini at temp=0.0) to resolve true naming-convention aliases
     (e.g., 'Bilbo Baggins' -> 'Bilbo') while rejecting mere subtypes ('Pulse' != 'Pulse strength').

Reads:  data/candidates.csv, data/answers.csv, data/prompts.csv
Writes: data/candidates_evaluated.csv

Usage:
  python evaluate_candidates.py
"""
import os
import re
import time
import unicodedata
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI
from rapidfuzz import fuzz, process

# ===========================================================================
load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

MODEL_ID = "gpt-4o-mini"
INPUT_COST_PER_M = 0.15
OUTPUT_COST_PER_M = 0.60

CANDIDATES_CSV = Path("data/candidates.csv")
ANSWERS_CSV = Path("data/answers.csv")
PROMPTS_CSV = Path("data/prompts.csv")
EVAL_OUT_CSV = Path("data/candidates_evaluated.csv")
# ===========================================================================

TOKEN_USAGE = {"input": 0, "output": 0}
CLIENT: OpenAI | None = None


def init_openai_client() -> OpenAI:
    if not OPENAI_API_KEY:
        raise ValueError("OPENAI_API_KEY not found. Make sure it is set in your .env file.")
    return OpenAI(api_key=OPENAI_API_KEY)


def normalize(text: str) -> str:
    """Strips Unicode diacritics, leading articles, punctuation, and extra spaces."""
    text = unicodedata.normalize("NFKD", str(text))
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = text.lower().strip()
    text = re.sub(r"^(?:the|a|an)\s+", "", text)
    text = re.sub(r"[^\w\s]", "", text)
    return re.sub(r"\s+", " ", text)


def call_llm(system_msg: str, user_msg: str, max_tokens: int = 600, max_retries: int = 3) -> str:
    for attempt in range(max_retries):
        try:
            resp = CLIENT.chat.completions.create(
                model=MODEL_ID,
                messages=[
                    {"role": "system", "content": system_msg},
                    {"role": "user", "content": user_msg},
                ],
                temperature=0.0,
                max_tokens=max_tokens,
            )
            if resp.usage:
                TOKEN_USAGE["input"] += resp.usage.prompt_tokens
                TOKEN_USAGE["output"] += resp.usage.completion_tokens
            return (resp.choices[0].message.content or "").strip()
        except Exception as e:
            time.sleep(2 * (attempt + 1))
            print(f"  [OpenAI retry {attempt + 1}] {e}")
    return ""


def get_fuzzy_shortlist(cand: str, bank_answers: list[str], limit: int = 5) -> list[str]:
    if not bank_answers:
        return []
    cand_tokens = set(normalize(cand).split())
    top_w = process.extract(cand, bank_answers, scorer=fuzz.WRatio, score_cutoff=65, limit=5)
    top_t = process.extract(cand, bank_answers, scorer=fuzz.token_set_ratio, score_cutoff=75, limit=5)

    seen, shortlist = set(), []
    for match_str, score, _ in top_w + top_t:
        match_tokens = set(normalize(match_str).split())
        # Require either high overall similarity (>=80) or at least one shared word token
        if match_str not in seen and (score >= 80 or bool(cand_tokens & match_tokens)):
            seen.add(match_str)
            shortlist.append(match_str)
    return shortlist[:limit]


def judge_alias_batch(
    prompt_text: str, unmatched_items: list[tuple[str, list[str]]]
) -> dict[str, str]:
    """
    Given a list of (candidate, shortlist_of_bank_strings), asks gpt-4o-mini whether any
    shortlist item is a STRICT alias for the exact same entity/concept.
    Returns dict: candidate -> exact_matched_bank_string.
    """
    if not unmatched_items:
        return {}

    sys_msg = (
        "You are a strict trivia alias resolver. For each numbered candidate below, check if ANY option "
        "in its Shortlist refers to the EXACT SAME entity, person, or concept under a different naming convention.\n"
        "VALID ALIASES (MATCH):\n"
        "  - Full name vs. first/last name of the same character/person (e.g., 'Bilbo Baggins' <-> 'Bilbo')\n"
        "  - Common name vs. official/scientific name of the exact same thing (e.g., 'Heart rate' <-> 'Pulse rate')\n"
        "  - Minor spelling/transliteration variant of the same name\n"
        "INVALID (NONE):\n"
        "  - Subtypes, supersets, or merely related concepts (e.g., 'Pulse' != 'Pulse strength', "
        "'Vision acuity' != 'Visual field', 'Nail Gun' != 'Gun')\n"
        "Output ONLY lines in the format: Candidate | Exact_Shortlist_Option (or NONE)"
    )

    blocks = []
    for cand, shortlist in unmatched_items:
        opts = ", ".join(shortlist) if shortlist else "(no close matches)"
        blocks.append(f"Candidate: {cand}\nShortlist: [{opts}]")

    user_msg = f"Trivia Prompt: {prompt_text}\n\n" + "\n---\n".join(blocks)
    raw = call_llm(sys_msg, user_msg, max_tokens=700)

    resolved: dict[str, str] = {}
    valid_by_cand = {cand: {s.lower(): s for s in sl} for cand, sl in unmatched_items}

    for line in raw.splitlines():
        if "|" not in line:
            continue
        c_part, m_part = line.rsplit("|", 1)
        cand_clean = re.sub(r"^[\d\-\.\*\)\s]+", "", c_part).strip()
        match_clean = m_part.strip().strip("\"'")

        if cand_clean in valid_by_cand and match_clean.upper() != "NONE":
            # Verify the returned string actually came from that candidate's shortlist
            orig_bank_str = valid_by_cand[cand_clean].get(match_clean.lower())
            if orig_bank_str:
                resolved[cand_clean] = orig_bank_str

    return resolved


def main():
    global CLIENT
    CLIENT = init_openai_client()

    cands = pd.read_csv(CANDIDATES_CSV)
    ans = pd.read_csv(ANSWERS_CSV)
    prompts = pd.read_csv(PROMPTS_CSV).set_index("prompt_uid")["prompt_text"].to_dict()

    tested_uids = cands["prompt_uid"].unique()
    ans = ans[ans["prompt_uid"].isin(tested_uids)].copy()

    cands["norm"] = cands["candidate"].apply(normalize)
    ans["norm"] = ans["answer"].apply(normalize)

    # Build lookup tables per prompt_uid
    exact_lookup: dict[tuple[str, str], dict] = {}
    bank_strings_by_uid: dict[str, list[str]] = {}
    bank_meta_by_str: dict[tuple[str, str], dict] = {}

    for uid, grp in ans.groupby("prompt_uid"):
        bank_strings_by_uid[uid] = grp["answer"].astype(str).tolist()
        for _, r in grp.iterrows():
            a_str = str(r["answer"])
            info = {"answer": a_str, "tier": r["tier"], "score": r["score"]}
            exact_lookup.setdefault((uid, r["norm"]), info)
            bank_meta_by_str[(uid, a_str)] = info

    # Step 1: Exact normalized matches
    is_exact = []
    is_alias = []
    matched_answer = []
    true_tier = []
    true_score = []

    unmatched_by_uid: dict[str, list[tuple[str, list[str]]]] = {}
    for idx, r in cands.iterrows():
        hit = exact_lookup.get((r["prompt_uid"], r["norm"]))
        if hit:
            is_exact.append(True)
            is_alias.append(False)
            matched_answer.append(hit["answer"])
            true_tier.append(hit["tier"])
            true_score.append(hit["score"])
        else:
            is_exact.append(False)
            is_alias.append(False)
            matched_answer.append(None)
            true_tier.append("invalid")
            true_score.append(0)
            sl = get_fuzzy_shortlist(str(r["candidate"]), bank_strings_by_uid.get(r["prompt_uid"], []))
            if sl:
                unmatched_by_uid.setdefault(r["prompt_uid"], []).append((str(r["candidate"]), sl))

    cands["is_exact_match"] = is_exact
    cands["is_alias_match"] = is_alias
    cands["matched_bank_answer"] = matched_answer
    cands["true_tier"] = true_tier
    cands["true_score"] = true_score

    # Step 2 & 3: Batch alias resolution on remaining unmatched candidates
    print("Running strict alias resolution on unmatched candidates...")
    alias_audit_log = []
    for uid, items in unmatched_by_uid.items():
        p_text = prompts.get(uid, "")
        for i in range(0, len(items), 15):
            batch = items[i : i + 15]
            resolved_map = judge_alias_batch(p_text, batch)
            for cand_str, bank_str in resolved_map.items():
                meta = bank_meta_by_str.get((uid, bank_str))
                if meta:
                    mask = (cands["prompt_uid"] == uid) & (cands["candidate"] == cand_str)
                    cands.loc[mask, "is_alias_match"] = True
                    cands.loc[mask, "matched_bank_answer"] = bank_str
                    cands.loc[mask, "true_tier"] = meta["tier"]
                    cands.loc[mask, "true_score"] = meta["score"]
                    alias_audit_log.append((uid, cand_str, bank_str, meta["tier"], meta["score"]))

    cands["is_playable"] = cands["is_exact_match"] | cands["is_alias_match"]
    cands.to_csv(EVAL_OUT_CSV, index=False)

    # Print Results
    print("\n" + "=" * 72)
    print(f"STRICT EXACT-MATCH PRECISION:   {cands['is_exact_match'].mean():.1%} "
          f"({cands['is_exact_match'].sum()}/{len(cands)})")
    print(f"ALIAS-ADJUSTED PRECISION:       {cands['is_playable'].mean():.1%} "
          f"({cands['is_playable'].sum()}/{len(cands)})  [+{cands['is_alias_match'].sum()} alias matches]")
    print("=" * 72)

    if "prompt_type" in cands.columns:
        print("\n--- Alias-Adjusted Precision by Prompt Type ---")
        pt = cands.groupby("prompt_type").agg(
            total=("is_playable", "count"),
            exact=("is_exact_match", "sum"),
            alias=("is_alias_match", "sum"),
            adjusted_prec=("is_playable", "mean"),
            avg_pts=("true_score", "mean"),
        )
        pt["adjusted_prec"] = pt["adjusted_prec"].map("{:.1%}".format)
        pt["avg_pts"] = pt["avg_pts"].map("{:.1f}".format)
        print(pt)

    print("\n--- Alias Audit Log (Inspect to verify judge strictness) ---")
    if alias_audit_log:
        for uid, cand_s, bank_s, tier, pts in alias_audit_log[:30]:
            print(f"  [{uid}] '{cand_s}'  -->  '{bank_s}' ({tier}, {pts} pts)")
    else:
        print("  No additional alias matches found.")

    print("\n--- Remaining Unmatched Candidates (Sample per Prompt) ---")
    for uid in tested_uids:
        sub = cands[cands["prompt_uid"] == uid]
        unmatched = sub[~sub["is_playable"]]["candidate"].tolist()
        print(f"  {uid}: {sub['is_playable'].sum()}/{len(sub)} playable ({sub['is_playable'].mean():.1%}) | "
              f"Unmatched sample: {unmatched[:4]}")

    in_tok, out_tok = TOKEN_USAGE["input"], TOKEN_USAGE["output"]
    cost = (in_tok / 1_000_000) * INPUT_COST_PER_M + (out_tok / 1_000_000) * OUTPUT_COST_PER_M
    print(f"\nSaved full evaluation table to {EVAL_OUT_CSV}")
    print(f"Evaluator API Cost: ${cost:.4f} ({in_tok:,} input | {out_tok:,} output tokens)")


if __name__ == "__main__":
    main()