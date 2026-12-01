"""
Krillion Candidate Answer-Bank Generator (Precision & Deep-Cut Focused).

Key Upgrades:
  1. Drops noisy raw Wikidata generation (eliminates ~94% invalid Wikidata noise).
  2. Automatic 3-Way Prompt Router (no prompt-specific overfitting):
       - letter_constrained : Generates broad valid matches + deterministic Python letter filter
       - general_deep_cut   : "Obvious Anchor" pass -> "Exclude-the-Obvious" Deep-Cut passes
       - open_ended         : Canonical dictionary-headword passes + strict score==5 verifier gate
  3. Unicode diacritic-aware normalization (e.g., Éowyn <-> Eowyn).
  4. Saves ML-ready metadata (prompt_type, generation_pass, pass_votes, verifier_score, word_count)
     and prints diagnostic precision/tier breakdowns per pass and prompt type.

Terminal Usage:
  python generate_candidates.py --sample 10 --seed 42
  python generate_candidates.py --sample 25 --seed 99
"""
import argparse
import os
import re
import time
import unicodedata
from collections import Counter
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI

# ===========================================================================
# MANUAL CONFIGURATION
# ===========================================================================
load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

MODEL_ID = "gpt-4o-mini"
INPUT_COST_PER_M = 0.15
OUTPUT_COST_PER_M = 0.60

DEFAULT_SAMPLE = 10   # Number of random prompts to test (set to None for all)
DEFAULT_SEED = 42     # Reproducible random seed

PROMPTS_CSV = Path("data/prompts.csv")
ANSWERS_CSV = Path("data/answers.csv")
OUT_CSV = Path("data/candidates.csv")
# ===========================================================================

TOKEN_USAGE = {"input": 0, "output": 0}
CLIENT: OpenAI | None = None


# ---------------------------------------------------------------------------
# 1. OpenAI Helper & Text Normalization
# ---------------------------------------------------------------------------

def init_openai_client() -> OpenAI:
    if not OPENAI_API_KEY:
        raise ValueError("OPENAI_API_KEY not found. Make sure it is set in your .env file.")
    return OpenAI(api_key=OPENAI_API_KEY)


def call_llm(
    system_msg: str,
    user_msg: str,
    temperature: float = 0.0,
    max_tokens: int = 800,
    max_retries: int = 3,
) -> str:
    for attempt in range(max_retries):
        try:
            resp = CLIENT.chat.completions.create(
                model=MODEL_ID,
                messages=[
                    {"role": "system", "content": system_msg},
                    {"role": "user", "content": user_msg},
                ],
                temperature=temperature,
                max_tokens=max_tokens,
            )
            if resp.usage:
                TOKEN_USAGE["input"] += resp.usage.prompt_tokens
                TOKEN_USAGE["output"] += resp.usage.completion_tokens
            return (resp.choices[0].message.content or "").strip()
        except Exception as e:
            wait = 2 * (attempt + 1)
            print(f"  [OpenAI retry {attempt + 1}/{max_retries}] {e} (waiting {wait}s)")
            time.sleep(wait)
    return ""


def normalize(text: str) -> str:
    """Strips Unicode accents/diacritics, punctuation, and extra whitespace."""
    text = unicodedata.normalize("NFKD", str(text))
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = text.lower().strip()
    text = re.sub(r"[^\w\s]", "", text)
    return re.sub(r"\s+", " ", text)


def parse_lines(raw_text: str) -> list[str]:
    """Cleans numbered/bulleted LLM lines and drops overly wordy phrases (> 4 words)."""
    items = []
    for line in raw_text.splitlines():
        cleaned = re.sub(r"^[\d\-\.\*\)\s]+", "", line).strip()
        # Strip trailing parenthetical notes like "Mercury (element)" -> "Mercury"
        cleaned = re.sub(r"\s*\([^)]*\)\s*$", "", cleaned).strip()
        if cleaned and len(cleaned) < 55 and len(cleaned.split()) <= 4:
            items.append(cleaned)
    return items


# ---------------------------------------------------------------------------
# 2. Letter-Constraint Detection & Deterministic Filter
# ---------------------------------------------------------------------------

def has_letter_constraint(prompt_text: str) -> bool:
    p = prompt_text.lower()
    patterns = [
        r"(?:with|containing|contains|has) (?:the letter |a |an )?['\"]?([a-z])['\"]? in its name",
        r"(?:with|containing|contains) the letter ['\"]?([a-z])['\"]?",
        r"start(?:s|ing)? with (?:the letter )?['\"]?([a-z])['\"]?\b",
        r"end(?:s|ing)? (?:with|in) (?:the letter )?['\"]?([a-z])['\"]?\b",
    ]
    return any(re.search(pat, p) for pat in patterns)


def apply_letter_filter(prompt_text: str, candidates: list[str]) -> list[str]:
    """Hard rule-based gate for prompts with explicit letter constraints."""
    p = prompt_text.lower()

    m_contains = re.search(
        r"(?:(?:with|containing|contains|has) (?:the letter |a |an )?['\"]?([a-z])['\"]? in its name"
        r"|(?:with|containing|contains) the letter ['\"]?([a-z])['\"]?)",
        p,
    )
    if m_contains:
        letter = m_contains.group(1) or m_contains.group(2)
        return [c for c in candidates if letter in normalize(c)]

    m_starts = re.search(r"start(?:s|ing)? with (?:the letter )?['\"]?([a-z])['\"]?\b", p)
    if m_starts:
        letter = m_starts.group(1)
        return [c for c in candidates if normalize(c).startswith(letter)]

    m_ends = re.search(r"end(?:s|ing)? (?:with|in) (?:the letter )?['\"]?([a-z])['\"]?\b", p)
    if m_ends:
        letter = m_ends.group(1)
        return [c for c in candidates if normalize(c).endswith(letter)]

    return candidates


# ---------------------------------------------------------------------------
# 3. Automatic 3-Way Prompt Router
# ---------------------------------------------------------------------------

def classify_prompt_type(prompt_text: str) -> str:
    """
    Routes each prompt into one of three generation strategies:
      - 'letter_constrained' : Explicit spelling/letter rule detected
      - 'open_ended'         : Abstract, functional, or descriptive concepts (high paraphrase risk)
      - 'general_deep_cut'   : Standard named-entity or taxonomic category
    """
    if has_letter_constraint(prompt_text):
        return "letter_constrained"

    sys_msg = (
        "Classify the trivia prompt into ONE of two categories:\n"
        "- OPEN_ENDED: The answers are abstract concepts, actions, measurements, everyday objects, "
        "or phrases where people might word the same idea differently (e.g., 'something you can measure...', "
        "'things used to...', 'a reason why...').\n"
        "- NAMED_CATEGORY: The answers are established proper nouns, named entities, species, brands, "
        "or standard taxonomic terms (e.g., 'a gemstone', 'a mythical creature', 'a sports car brand').\n"
        "Output ONLY OPEN_ENDED or NAMED_CATEGORY."
    )
    label = call_llm(sys_msg, f"Prompt: {prompt_text}", temperature=0.0, max_tokens=10).upper()
    return "open_ended" if "OPEN_ENDED" in label else "general_deep_cut"


# ---------------------------------------------------------------------------
# 4. Tailored LLM Generation Strategies
# ---------------------------------------------------------------------------

CANONICAL_RULES = (
    "STRICT FORMATTING RULES:\n"
    "1. Output ONLY standard, canonical dictionary headwords or Wikipedia article titles (1 to 3 words).\n"
    "2. Never output descriptive phrases, explanations, parentheticals, or possessive paraphrases.\n"
    "3. If the category has fewer valid answers than requested, stop early—never pad with stretches.\n"
    "4. Output ONLY a newline-separated list with no numbering or bullets."
)


def generate_for_prompt(prompt_text: str, prompt_type: str) -> dict[str, dict]:
    """
    Generates candidates tailored to prompt_type and returns a dict keyed by normalized string:
      norm -> {"candidate": str, "generation_pass": str, "pass_votes": int}
    """
    pool: dict[str, dict] = {}
    votes = Counter()

    def add_batch(items: list[str], pass_name: str):
        filtered = apply_letter_filter(prompt_text, items)
        pass_seen = set()
        for item in filtered:
            norm = normalize(item)
            if not norm:
                continue
            if norm not in pass_seen:
                pass_seen.add(norm)
                votes[norm] += 1
            if norm not in pool:
                pool[norm] = {"candidate": item, "generation_pass": pass_name}

    if prompt_type == "letter_constrained":
        # Step 1: Extract the unconstrained base category and check if it is small/finite
        route_sys = (
            "Strip any letter/spelling constraint from this trivia prompt to find the base category. "
            "Determine if the ENTIRE unconstrained base category has roughly <= 250 total members "
            "(e.g., countries, US states, chemical elements, months) or > 250 members (e.g., animals, foods, names).\n"
            "Output ONLY: FINITE | <base category>   OR   BROAD | <base category>"
        )
        route_resp = call_llm(route_sys, f"Prompt: {prompt_text}", temperature=0.0, max_tokens=25)
        is_finite = route_resp.upper().startswith("FINITE")
        base_cat = route_resp.split("|", 1)[1].strip() if "|" in route_resp else ""

        if is_finite and base_cat:
            # Generate the full unconstrained superset, then filter deterministically in Python
            sys_sup1 = (
                f"List up to 120 valid, canonical members of the category: '{base_cat}'. "
                "Be as exhaustive as possible.\n" + CANONICAL_RULES
            )
            raw_sup1 = call_llm(sys_sup1, f"Category: {base_cat}", temperature=0.2, max_tokens=1200)
            sup1_items = parse_lines(raw_sup1)
            add_batch(sup1_items, "letter_superset_p1")

            sys_sup2 = (
                f"List any remaining valid, canonical members of '{base_cat}' NOT listed below.\n"
                + CANONICAL_RULES
            )
            user_sup2 = f"Category: {base_cat}\nAlready listed: {', '.join(sup1_items[:100])}"
            raw_sup2 = call_llm(sys_sup2, user_sup2, temperature=0.4, max_tokens=900)
            add_batch(parse_lines(raw_sup2), "letter_superset_p2")
        else:
            # Broad category fallback: prompt with the letter rule + hard Python regex filter
            sys_p1 = (
                "List up to 35 well-known and moderately known strictly valid canonical answers that obey "
                "every rule (including letter rules) in the trivia prompt. Check spelling carefully.\n"
                + CANONICAL_RULES
            )
            raw_p1 = call_llm(sys_p1, f"Prompt: {prompt_text}", temperature=0.3, max_tokens=800)
            add_batch(parse_lines(raw_p1), "letter_p1")

            existing_str = ", ".join(v["candidate"] for v in list(pool.values())[:30])
            sys_p2 = (
                "List up to 30 additional, less-obvious strictly valid canonical answers to the trivia prompt "
                "that are NOT already listed below. Double-check every letter constraint.\n"
                + CANONICAL_RULES
            )
            user_p2 = f"Prompt: {prompt_text}\nAlready listed (do not repeat): {existing_str}"
            raw_p2 = call_llm(sys_p2, user_p2, temperature=0.65, max_tokens=700)
            add_batch(parse_lines(raw_p2), "letter_p2")

    elif prompt_type == "open_ended":
        # Pass 1: Standard canonical terms (temperature=0.25 to minimize paraphrase drift)
        sys_p1 = (
            "List up to 25 indisputable, standard single-concept or technical dictionary terms "
            "that directly answer the trivia prompt. Avoid vague or overly broad umbrella words.\n"
            + CANONICAL_RULES
        )
        raw_p1 = call_llm(sys_p1, f"Prompt: {prompt_text}", temperature=0.25, max_tokens=600)
        p1_items = parse_lines(raw_p1)
        add_batch(p1_items[:12], "obvious_anchor")

        # Pass 2: Exclude-the-Obvious specific canonical terms
        exclude_str = ", ".join(p1_items[:20])
        sys_p2 = (
            "List up to 25 more specific, established canonical terms that answer the trivia prompt, "
            "excluding the common examples below. Use exact textbook/dictionary terminology only.\n"
            + CANONICAL_RULES
        )
        user_p2 = f"Prompt: {prompt_text}\nDo NOT repeat: {exclude_str}"
        raw_p2 = call_llm(sys_p2, user_p2, temperature=0.55, max_tokens=650)
        add_batch(parse_lines(raw_p2), "deep_cut_p1")

    else:  # "general_deep_cut"
        # Step A: Obvious Anchor Pass (captures safe baseline + builds exclusion list)
        sys_anchor = (
            "List the 15 most obvious, everyday answers that almost anyone would think of first "
            "for this trivia prompt.\n" + CANONICAL_RULES
        )
        raw_anchor = call_llm(sys_anchor, f"Prompt: {prompt_text}", temperature=0.2, max_tokens=400)
        anchor_items = parse_lines(raw_anchor)
        # Keep top 8 obvious anchors as a safety net, use all 15 as exclusion list
        add_batch(anchor_items[:8], "obvious_anchor")
        exclude_list = anchor_items[:15]

        # Step B1: Exclude-the-Obvious Deep-Cut Pass 1 (targets Rare / Deep Cut tiers)
        sys_dc1 = (
            "List up to 30 real, established, canonical answers to the trivia prompt that are LESS OBVIOUS "
            "than the common answers listed below. Aim for legitimate encyclopedic entries that a knowledgeable "
            "trivia player would recognize, avoiding both top-10 obvious picks and ultra-obscure stretches.\n"
            + CANONICAL_RULES
        )
        user_dc1 = f"Prompt: {prompt_text}\nCommon answers to EXCLUDE: {', '.join(exclude_list)}"
        raw_dc1 = call_llm(sys_dc1, user_dc1, temperature=0.6, max_tokens=700)
        dc1_items = parse_lines(raw_dc1)
        add_batch(dc1_items, "deep_cut_p1")

        # Step B2: Exclude-the-Obvious Deep-Cut Pass 2 (cross-domain / deeper cut)
        combined_exclude = (exclude_list + dc1_items)[:35]
        sys_dc2 = (
            "Think across different regions, eras, sub-genres, or specializations of the trivia prompt, "
            "and list up to 25 more real, canonical answers NOT in the exclusion list below. "
            "Every single item must be a 100% valid, established member of the category.\n"
            + CANONICAL_RULES
        )
        user_dc2 = f"Prompt: {prompt_text}\nAnswers to EXCLUDE: {', '.join(combined_exclude)}"
        raw_dc2 = call_llm(sys_dc2, user_dc2, temperature=0.7, max_tokens=700)
        add_batch(parse_lines(raw_dc2), "deep_cut_p2")

    for norm, meta in pool.items():
        meta["pass_votes"] = votes[norm]

    return pool


# ---------------------------------------------------------------------------
# 5. Confidence-Scored Validity Verifier
# ---------------------------------------------------------------------------

def verify_candidates_llm(
    prompt_text: str, candidates: list[str], min_confidence: int = 4, batch_size: int = 30
) -> dict[str, int]:
    """
    Scores each candidate 1-5 on strict canonical validity.
    Returns dict mapping normalized_candidate -> score (for candidates >= min_confidence).
    """
    if not candidates:
        return {}

    verified_scores: dict[str, int] = {}
    sys_msg = (
        "You are a strict trivia answer-bank editor. Rate each candidate from 1 to 5 on whether it "
        "belongs in an official trivia answer bank for the prompt:\n"
        "  5 = Indisputable, exact canonical headword/title that strictly obeys every rule\n"
        "  4 = Valid canonical answer, slightly less common\n"
        "  3 = Borderline, overly broad/vague umbrella term, or non-canonical phrasing\n"
        "  2 = Wrong subcategory, descriptive phrase, or overly obscure stretch\n"
        "  1 = Factually invalid or violates a prompt constraint\n"
        "Output ONLY lines in the exact format: Candidate | Score"
    )

    for i in range(0, len(candidates), batch_size):
        batch = candidates[i : i + batch_size]
        batch_str = "\n".join(batch)
        generated = call_llm(
            sys_msg,
            f"Prompt: {prompt_text}\n\nCandidates:\n{batch_str}",
            temperature=0.0,
            max_tokens=750,
        )
        batch_norms = {normalize(c) for c in batch}
        for line in generated.splitlines():
            if "|" not in line:
                continue
            cand_part, score_part = line.rsplit("|", 1)
            m = re.search(r"[1-5]", score_part)
            norm = normalize(re.sub(r"^[\d\-\.\*\)\s]+", "", cand_part).strip())
            if m and norm in batch_norms:
                score = int(m.group(0))
                if score >= min_confidence:
                    verified_scores[norm] = score

    return verified_scores


# ---------------------------------------------------------------------------
# 6. Diagnostic Evaluation & Cost Summary
# ---------------------------------------------------------------------------

def print_diagnostics(cands: pd.DataFrame, prompts_df: pd.DataFrame):
    """Prints detailed precision, tier-targeting, and routing diagnostics."""
    if not ANSWERS_CSV.exists() or cands.empty:
        return

    ans = pd.read_csv(ANSWERS_CSV)
    prompts_map = prompts_df.set_index("prompt_uid")["prompt_text"].to_dict()
    tested_uids = cands["prompt_uid"].unique()
    ans = ans[ans["prompt_uid"].isin(tested_uids)].copy()
    if ans.empty:
        return

    cands = cands.copy()
    cands["norm"] = cands["candidate"].apply(normalize)
    ans["norm"] = ans["answer"].apply(normalize)

    # Map (prompt_uid, norm) -> (tier, score)
    ans_lookup = (
        ans.drop_duplicates(subset=["prompt_uid", "norm"])
        .set_index(["prompt_uid", "norm"])[["tier", "score"]]
        .to_dict("index")
    )

    def match_info(row):
        hit = ans_lookup.get((row["prompt_uid"], row["norm"]))
        if hit:
            return pd.Series([True, hit["tier"], hit["score"]])
        return pd.Series([False, "invalid", 0])

    cands[["is_playable", "matched_tier", "matched_score"]] = cands.apply(match_info, axis=1)
    cands["is_high_value"] = cands["matched_tier"].isin(["rare", "deepcut", "krillion"])

    cand_map = cands.groupby("prompt_uid")["norm"].apply(set).to_dict()
    ans["was_found"] = ans.apply(
        lambda r: r["norm"] in cand_map.get(r["prompt_uid"], set()), axis=1
    )

    print("\n" + "=" * 72)
    print(f"STRICT EXACT-MATCH PRECISION: {cands['is_playable'].mean():.1%} "
          f"({cands['is_playable'].sum()}/{len(cands)} candidates in bank)")
    print(f"HIGH-VALUE HIT RATE (60-100pt): {cands['is_high_value'].mean():.1%} "
          f"({cands['is_high_value'].sum()}/{len(cands)} candidates are Rare/DeepCut/Krillion)")
    print(f"OVERALL BANK COVERAGE (Recall): {ans['was_found'].mean():.1%} "
          f"({ans['was_found'].sum()}/{len(ans)} ground-truth answers found)")
    print("=" * 72)

    print("\n--- 1. Performance by Prompt Router Type ---")
    pt_stats = cands.groupby("prompt_type").agg(
        candidates=("is_playable", "count"),
        playable=("is_playable", "sum"),
        precision=("is_playable", "mean"),
        high_value_hits=("is_high_value", "sum"),
        avg_pts=("matched_score", "mean"),
    )
    pt_stats["precision"] = pt_stats["precision"].map("{:.1%}".format)
    pt_stats["avg_pts"] = pt_stats["avg_pts"].map("{:.1f}".format)
    print(pt_stats)

    print("\n--- 2. Performance by Generation Pass (Anchor vs. Deep-Cut Passes) ---")
    pass_stats = cands.groupby("generation_pass").agg(
        candidates=("is_playable", "count"),
        playable=("is_playable", "sum"),
        precision=("is_playable", "mean"),
        high_value_hits=("is_high_value", "sum"),
        avg_pts=("matched_score", "mean"),
    )
    pass_stats["precision"] = pass_stats["precision"].map("{:.1%}".format)
    pass_stats["avg_pts"] = pass_stats["avg_pts"].map("{:.1f}".format)
    print(pass_stats)

    print("\n--- 3. Performance by Verifier Confidence Score ---")
    ver_stats = cands.groupby("verifier_score").agg(
        candidates=("is_playable", "count"),
        playable=("is_playable", "sum"),
        precision=("is_playable", "mean"),
        avg_pts=("matched_score", "mean"),
    )
    ver_stats["precision"] = ver_stats["precision"].map("{:.1%}".format)
    ver_stats["avg_pts"] = ver_stats["avg_pts"].map("{:.1f}".format)
    print(ver_stats)

    print("\n--- 4. Ground-Truth Bank Recall by Krillion Tier ---")
    tier_stats = ans.groupby("tier")["was_found"].agg(
        total_in_bank="count", found="sum", recall="mean"
    )
    tier_stats["recall"] = tier_stats["recall"].map("{:.1%}".format)
    print(tier_stats)

    print("\n--- 5. Per-Prompt Summary ---")
    for uid in tested_uids:
        sub_c = cands[cands["prompt_uid"] == uid]
        sub_a = ans[ans["prompt_uid"] == uid]
        ptype = sub_c["prompt_type"].iloc[0]
        prec = sub_c["is_playable"].mean()
        rec = sub_a["was_found"].mean()
        hv = sub_c["is_high_value"].sum()
        invalid_examples = sub_c[~sub_c["is_playable"]]["candidate"].head(4).tolist()
        print(f"\n{uid} [{ptype}]: {prompts_map.get(uid, '')} (bank={len(sub_a)})")
        print(f"  Precision: {prec:.1%} ({sub_c['is_playable'].sum()}/{len(sub_c)}) | "
              f"Recall: {rec:.1%} | Rare/DeepCut hits: {hv}")
        if invalid_examples:
            print(f"  Sample unmatched: {invalid_examples}")


def print_cost_summary(n_prompts: int):
    in_tok = TOKEN_USAGE["input"]
    out_tok = TOKEN_USAGE["output"]
    cost = (in_tok / 1_000_000) * INPUT_COST_PER_M + (out_tok / 1_000_000) * OUTPUT_COST_PER_M
    print("\n--- OpenAI API Usage & Estimated Cost ---")
    print(f"Prompts processed: {n_prompts}")
    print(f"Tokens used:       {in_tok:,} input | {out_tok:,} output")
    print(f"Estimated cost:    ${cost:.4f} (avg ${cost / max(n_prompts, 1):.4f}/prompt)")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(sample_n: int | None = DEFAULT_SAMPLE, seed: int = DEFAULT_SEED):
    global CLIENT
    CLIENT = init_openai_client()

    prompts_df = pd.read_csv(PROMPTS_CSV)
    if sample_n and sample_n < len(prompts_df):
        prompts_df = prompts_df.sample(n=sample_n, random_state=seed).reset_index(drop=True)

    print(f"Generating candidates for {len(prompts_df)} prompts (seed={seed})...")

    rows = []
    for idx, row in prompts_df.iterrows():
        uid = row["prompt_uid"]
        text = row["prompt_text"]

        prompt_type = classify_prompt_type(text)
        print(f"\n[{idx + 1}/{len(prompts_df)}] {uid} -> routed as [{prompt_type}]")
        print(f"  Prompt: {text}")

        # 1. Generate candidates using the routed strategy
        pool = generate_for_prompt(text, prompt_type)
        print(f"  Generated unique candidates: {len(pool)}")

        # 2. Confidence-scored verification (stricter threshold for open_ended prompts)
        min_conf = 5 if prompt_type == "open_ended" else 4
        raw_cands = [meta["candidate"] for meta in pool.values()]
        verified_scores = verify_candidates_llm(text, raw_cands, min_confidence=min_conf)

        # 3. Hard final letter-filter gate
        kept_cands = apply_letter_filter(
            text, [meta["candidate"] for norm, meta in pool.items() if norm in verified_scores]
        )
        kept_norms = {normalize(c) for c in kept_cands}
        print(f"  Kept after verification (score >= {min_conf}): {len(kept_norms)}")

        for norm in kept_norms:
            meta = pool[norm]
            cand_str = meta["candidate"]
            rows.append({
                "prompt_uid": uid,
                "candidate": cand_str,
                "prompt_type": prompt_type,
                "generation_pass": meta["generation_pass"],
                "pass_votes": meta["pass_votes"],
                "verifier_score": verified_scores[norm],
                "word_count": len(cand_str.split()),
                "char_len": len(cand_str),
            })

    out_df = pd.DataFrame(rows)
    out_df.to_csv(OUT_CSV, index=False)
    print(f"\nSaved {len(out_df)} verified candidates + ML metadata to {OUT_CSV}")

    print_diagnostics(out_df, prompts_df)
    print_cost_summary(len(prompts_df))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=DEFAULT_SAMPLE, help="Random prompts to test")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Random seed")
    args, _ = ap.parse_known_args()
    main(sample_n=args.sample, seed=args.seed)