"""
Part 1: generate a candidate answer list for each prompt, then measure coverage
against the archive.

Two sources:
  LLM       a local Hugging Face model (runs on your computer, free) asked repeatedly to
            "list answers", each round excluding what it already said -> obvious first,
            obscure later.
  Wikidata  hand-written SPARQL templates, filled in per prompt in prompt_types.csv.

Workflow:
  1. python answer_builder.py --make-template
        -> writes prompt_types.csv listing the TEST-split prompts (from data/sampled.csv)
  2. Open prompt_types.csv in Excel. For prompts that fit a template, fill in
        type=kb, template=<name below>, params=<key=value;key=value>
     Use | for several values, e.g.  taxon=Q12345|Q67890  (one query per value).
     Leave type=open for everything else (LLM only).
  3. python answer_builder.py --limit 3      # quick test
     python answer_builder.py                # all rows in prompt_types.csv

Outputs:
  data/candidates.csv             prompt_uid, prompt_text, candidate, norm, source, llm_round
  results/part1_coverage_<style>.csv  per-prompt recall / precision / krillion found
  (caches: data/llm_lists/, data/wd_cache/  -> reruns are free)
"""
import argparse
import hashlib
import json
import re
from pathlib import Path

import pandas as pd

from prepare_data import is_junk, normalize  # same cleaning as the training data

DATA, RESULTS = Path("data"), Path("results")
LLM_CACHE, WD_CACHE = DATA / "llm_lists", DATA / "wd_cache"
TYPES_FILE = Path("prompt_types.csv")

# ------------------------------------------------------------------ Wikidata templates
# Write/test each query at https://query.wikidata.org first (Ctrl+Space autocompletes).
LABEL = 'SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en". }}'  # {{ }} = literal braces
TEMPLATES = {
    # sovereign countries with a property, e.g. official language French: prop=P37;value=Q150
    "country_prop": "SELECT ?item ?itemLabel WHERE {{ ?item wdt:P31 wd:Q3624078 ; "
                    "wdt:{prop} wd:{value} . " + LABEL + " }}",
    # all sovereign countries (then filter by letters etc. in Python): no params
    "all_countries": "SELECT ?item ?itemLabel WHERE {{ ?item wdt:P31 wd:Q3624078 . "
                     + LABEL + " }}",
    # cities in a country above a population: country=Q30;min_pop=100000
    "cities_in_country": "SELECT DISTINCT ?item ?itemLabel WHERE {{ ?item wdt:P31/wdt:P279* wd:Q515 ; "
                         "wdt:P17 wd:{country} ; wdt:P1082 ?pop . FILTER(?pop > {min_pop}) "
                         + LABEL + " }}",
    # every species under a taxon (family, order...): taxon=Q...|Q...
    "species_under": "SELECT DISTINCT ?item ?itemLabel ?common WHERE {{ ?item wdt:P171+ wd:{taxon} ; "
                     "wdt:P105 wd:Q7432 . OPTIONAL {{ ?item wdt:P1843 ?common . "
                     "FILTER(LANG(?common) = 'en') }} " + LABEL + " }}",
    # anything that is an instance of a class (or subclass): cls=Q...
    "instances_of": "SELECT DISTINCT ?item ?itemLabel WHERE {{ ?item wdt:P31/wdt:P279* wd:{cls} . "
                    + LABEL + " }} LIMIT 20000",
}


def run_wikidata(query: str) -> list[str]:
    """Run a SPARQL query (cached on disk) and return English names."""
    import requests
    WD_CACHE.mkdir(parents=True, exist_ok=True)
    cache = WD_CACHE / (hashlib.md5(query.encode()).hexdigest() + ".json")
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    r = requests.get("https://query.wikidata.org/sparql",
                     params={"query": query, "format": "json"},
                     headers={"User-Agent": "DS340 Krillion course project (student)"},
                     timeout=90)
    r.raise_for_status()
    names = set()
    for b in r.json()["results"]["bindings"]:
        for key in ("itemLabel", "common"):          # 'common' = taxon common name
            if key in b:
                names.add(b[key]["value"])
    names = sorted(n for n in names if not re.fullmatch(r"Q\d+", n))  # drop unlabeled items
    cache.write_text(json.dumps(names, ensure_ascii=False), encoding="utf-8")
    return names


def parse_params(s: str) -> dict:
    """'prop=P37;value=Q150' -> {'prop': ['P37'], 'value': ['Q150']}"""
    out = {}
    for part in str(s).split(";"):
        if "=" in part:
            k, v = part.split("=", 1)
            out[k.strip()] = [x.strip() for x in v.split("|") if x.strip()]
    return out


def wikidata_candidates(template: str, params: str) -> list[str]:
    if template not in TEMPLATES:
        raise ValueError(f"Unknown template '{template}'. Options: {list(TEMPLATES)}")
    p = parse_params(params)
    multi = [k for k, v in p.items() if len(v) > 1]      # at most one multi-valued key
    keys = p[multi[0]] if multi else [None]
    names = []
    for val in keys:
        filled = {k: (val if k == (multi[0] if multi else None) else v[0]) for k, v in p.items()}
        try:
            names += run_wikidata(TEMPLATES[template].format(**filled))
        except Exception as e:                            # timeouts etc.: keep going
            print(f"    [wikidata error] {template} {filled}: {e}")
    return names


# ------------------------------------------------------------------ LLM list loop
# Prompt styles you can compare with --style (recall vs the archive tells you which works best):
#   basic    just the question
#   expert   + a "trivia expert" system message and explicit rules
#   fewshot  + expert, plus one worked example showing a common-to-obscure answer list
#   subcats  + expert, but first asks for subgroups of the category, then answers per subgroup
SYSTEM_EXPERT = (
    "You are an expert trivia player with encyclopedic knowledge. When asked to name things, you "
    "give real, specific, correctly spelled names (not descriptions or made-up names). Every answer "
    "must satisfy every condition in the question. You know both the famous answers and the "
    "obscure ones that few people would think of.")
# A made-up example (NOT from the archive, so there is no test-set leakage).
FEWSHOT = [
    {"role": "user", "content": "Name a fruit that has a pit (stone).\nList 15 different valid "
                                "answers, one per line, no numbering, no explanations."},
    {"role": "assistant", "content": "Peach\nCherry\nPlum\nApricot\nMango\nOlive\nNectarine\n"
                                     "Lychee\nDate\nDamson\nLoquat\nMirabelle\nJujube\n"
                                     "Rambutan\nLongan"},
]
STYLES = ["basic", "expert", "fewshot", "subcats"]


class ListLLM:
    """Small local Hugging Face chat model used to brainstorm answer lists."""

    def __init__(self, model_name: str, style: str = "fewshot"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch, self.style = torch, style
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(model_name)
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype)
        self.model.to(self.device).eval()
        print(f"Loaded {model_name} on {self.device} | prompt style: {style}")

    def _messages(self, user_msg: str) -> list[dict]:
        msgs = []
        if self.style != "basic":
            msgs.append({"role": "system", "content": SYSTEM_EXPERT})
        if self.style == "fewshot":
            msgs += FEWSHOT
        return msgs + [{"role": "user", "content": user_msg}]

    def _generate(self, user_msg: str, temperature: float, max_new_tokens: int = 600) -> str:
        enc = self.tok.apply_chat_template(self._messages(user_msg), add_generation_prompt=True,
                                           return_tensors="pt", return_dict=True).to(self.device)
        with self.torch.inference_mode():
            out = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=True,
                                      temperature=temperature, top_p=0.95,
                                      pad_token_id=self.tok.eos_token_id)
        return self.tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)

    def ask(self, prompt_text: str, exclude: list[str], n: int = 40, temperature: float = 0.7,
            subgroup: str | None = None) -> list[str]:
        msg = prompt_text
        if subgroup:
            msg += f"\nOnly give answers that are {subgroup}."
        msg += f"\nList {n} different valid answers, one per line, no numbering, no explanations."
        if exclude:
            msg += ("\nDo NOT repeat any of these: " + ", ".join(exclude[-150:]) +
                    "\nGive less common answers that are still correct.")
        return parse_list(self._generate(msg, temperature))

    def subgroups(self, prompt_text: str, k: int = 10) -> list[str]:
        msg = (f"Question: {prompt_text}\nBefore answering, break the possible answers into {k} "
               f"distinct subgroups or kinds (for example, for 'Name an animal' you might say "
               f"'birds', 'insects', 'deep-sea fish'). List the subgroups only, one per line.")
        return parse_list(self._generate(msg, temperature=0.7, max_new_tokens=200))[:k]


def parse_list(text: str) -> list[str]:
    """Turn the model's reply into clean answer strings."""
    items = []
    for line in text.split("\n"):
        line = re.sub(r"^\s*(\d+[\.\)]|[-*•])\s*", "", line).strip()   # "1. ", "- ", "* "
        line = re.split(r"\s+[-–—:]\s+", line)[0]                       # drop " - explanation"
        line = re.sub(r"\s*\([^)]*\)", "", line)                        # drop "(Burma)", "(PPC)"
        line = re.sub(r",\s*(Province of )?China$", "", line)           # "Hong Kong, China"
        line = line.strip(" .,;\"'*`")
        if not line or line.endswith(":") or len(line) > 60 or len(line.split()) > 8:
            continue                                                    # headers / sentences
        items.append(line)
    return items


def llm_candidates(llm: ListLLM, uid: str, prompt_text: str, max_rounds: int) -> dict:
    """Ask repeatedly, excluding earlier answers. Returns {norm: (text, round)}.
    Cached per prompt style, so you can compare styles without rerunning."""
    cache_dir = LLM_CACHE / llm.style
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache = cache_dir / f"{uid}.json"
    if cache.exists():
        return {k: tuple(v) for k, v in json.loads(cache.read_text(encoding="utf-8")).items()}
    found = {}

    def add(answers, r):
        new = 0
        for a in answers:
            k = normalize(a)
            if k and k not in found:
                found[k] = (a, r)
                new += 1
        return new

    if llm.style == "subcats":
        # round 1 = the plain question (gets the obvious answers), then one round per subgroup
        new = add(llm.ask(prompt_text, []), 1)
        print(f"    round 1: +{new} (total {len(found)})")
        groups = llm.subgroups(prompt_text)
        print(f"    subgroups: {groups}")
        for r, g in enumerate(groups, 2):
            new = add(llm.ask(prompt_text, [], n=20, temperature=0.8, subgroup=g), r)
            print(f"    round {r} [{g}]: +{new} (total {len(found)})")
    else:
        for r in range(1, max_rounds + 1):
            temp = min(0.7 + 0.1 * (r - 1), 1.1)        # more randomness in later rounds
            new = add(llm.ask(prompt_text, [v[0] for v in found.values()], temperature=temp), r)
            print(f"    round {r}: +{new} (total {len(found)})")
            if new < 5:
                break
    cache.write_text(json.dumps(found, ensure_ascii=False), encoding="utf-8")
    return found


# ------------------------------------------------------------------ string constraints
NUM_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
             "eight": 8, "nine": 9, "ten": 10}


def parse_constraints(prompt: str) -> list[tuple]:
    """Read simple spelling rules out of the prompt text. Returns e.g.
    [('contains', 'b')], [('starts', ['a', 'c'])], [('ends', 'ton')], [('length', 4)]."""
    rules = []
    m = re.search(r"without the letter ([A-Z])\b", prompt)
    if m:
        rules.append(("not_contains", m.group(1).lower()))
    elif re.search(r"in (its|their|the) name", prompt):
        # "letter B", "a G", "an X", "both an O and an R"  (uppercase single letters)
        letters = re.findall(r"\b(?:letter|an?)\s+\"?([A-Z])\"?(?=[\s,.]|$)", prompt)
        for L in letters:
            rules.append(("contains", L.lower()))
        m = re.search(r"\"(\w+)\" in (its|their|the) name", prompt)   # "and" in its name
        if m:
            rules.append(("contains_word", m.group(1).lower()))
    m = re.search(r"starts? with (?:the letter |the word )?(.+?)(?:\s*\(|[.?!]|$)", prompt)
    if m:
        opts = [o.strip(" \"'") for o in re.split(r",\s*|\s+or\s+", m.group(1))]
        opts = [o.lower() for o in opts if o and o[0].isupper() and len(o) <= 4]
        if opts:
            rules.append(("starts", opts))
    m = re.search(r"end(?:s|ing)? in -([a-z]+)", prompt) or \
        re.search(r"end(?:s|ing)? in the letter ([A-Z])\b", prompt)
    if m:
        rules.append(("ends", m.group(1).lower()))
    m = re.search(r"\b(\w+)-letter\b", prompt) or re.search(r"exactly (\w+) letters", prompt)
    if m:
        n = NUM_WORDS.get(m.group(1).lower()) or (int(m.group(1)) if m.group(1).isdigit() else None)
        if n:
            rules.append(("length", n))
    return rules


def passes(name: str, rules: list[tuple]) -> bool:
    s = name.lower().strip()
    letters = re.sub(r"[^a-z]", "", s)
    for kind, val in rules:
        if kind == "contains" and val not in letters: return False
        if kind == "not_contains" and val in letters: return False
        if kind == "contains_word" and not re.search(rf"\b{val}\b", s): return False
        if kind == "starts" and not any(s.startswith(v + " ") or (len(v) == 1 and s.startswith(v))
                                        for v in val): return False
        if kind == "ends" and not letters.endswith(val): return False
        if kind == "length" and len(letters) != val: return False
    return True


# ------------------------------------------------------------------ merge + evaluate
def merge(llm_found: dict, wd_names: list[str]) -> pd.DataFrame:
    rows = {}
    for k, (text, rnd) in llm_found.items():
        rows[k] = dict(candidate=text, norm=k, source="llm", llm_round=rnd)
    for name in wd_names:
        k = normalize(name)
        if not k or is_junk(name):
            continue
        if k in rows:
            rows[k]["source"] = "both"
        else:
            rows[k] = dict(candidate=name, norm=k, source="wikidata", llm_round=None)
    return pd.DataFrame(rows.values(), columns=["candidate", "norm", "source", "llm_round"])


def coverage(cands: pd.DataFrame, archive: pd.DataFrame) -> dict:
    """Compare generated candidates to the archive's full answer list for one prompt."""
    real = set(archive["norm"])
    gen = set(cands["norm"])
    hit = real & gen
    out = dict(n_archive=len(real), n_generated=len(gen), n_hit=len(hit),
               recall=len(hit) / max(len(real), 1),
               precision=len(hit) / max(len(gen), 1))
    for tier in ["plankton", "schooler", "rare", "deepcut", "krillion"]:
        t = set(archive.loc[archive["tier"] == tier, "norm"])
        out[f"recall_{tier}"] = len(t & gen) / len(t) if t else None
    out["krillion_found"] = bool(set(archive.loc[archive["tier"] == "krillion", "norm"]) & gen)
    for src in ["llm", "wikidata", "both"]:
        out[f"hits_from_{src}"] = int(cands.loc[cands["norm"].isin(real), "source"].eq(src).sum())
    return out


def load_archive() -> pd.DataFrame:
    ans = pd.read_csv(DATA / "answers.csv", keep_default_na=False)
    ans = ans[~ans["answer"].map(is_junk)].copy()
    ans["norm"] = ans["answer"].map(normalize)
    ans["tier"] = ans["tier"].replace({"tooclever": "plankton"})
    return ans


def make_template():
    s = pd.read_csv(DATA / "sampled.csv", keep_default_na=False)
    p = s[s["split"] == "test"].drop_duplicates("prompt_uid")[["prompt_uid", "prompt_text"]]
    p = p.assign(type="open", template="", params="")
    if TYPES_FILE.exists():
        raise SystemExit(f"{TYPES_FILE} already exists - not overwriting your labels.")
    p.to_csv(TYPES_FILE, index=False)
    print(f"Wrote {TYPES_FILE} with {len(p)} test prompts. Fill in template/params for some rows.")
    print("Templates:", ", ".join(TEMPLATES))


def main(model_name, rounds, limit, use_llm, use_wd, style="fewshot"):
    types = pd.read_csv(TYPES_FILE, keep_default_na=False)
    if limit:
        types = types.head(limit)
    archive = load_archive()
    llm = ListLLM(model_name, style) if use_llm else None

    all_cands, report = [], []
    for i, row in enumerate(types.itertuples(), 1):
        print(f"[{i}/{len(types)}] {row.prompt_text}")
        llm_found = llm_candidates(llm, row.prompt_uid, row.prompt_text, rounds) if llm else {}
        wd = []
        if use_wd and row.type == "kb" and row.template:
            wd = wikidata_candidates(row.template, row.params)
            print(f"    wikidata: {len(wd)} names")
        cands = merge(llm_found, wd).assign(prompt_uid=row.prompt_uid, prompt_text=row.prompt_text)
        rules = parse_constraints(row.prompt_text)
        if rules:
            keep = cands["candidate"].map(lambda c: passes(c, rules))
            print(f"    spelling rules {rules}: kept {keep.sum()} of {len(cands)}")
            cands = cands[keep]
        all_cands.append(cands)

        arch = archive[archive["prompt_uid"] == row.prompt_uid]
        if len(arch):
            cov = coverage(cands, arch)
            report.append(dict(prompt_uid=row.prompt_uid, prompt_text=row.prompt_text,
                               type=row.type, style=llm.style if llm else "none", **cov))
            print(f"    recall {cov['recall']:.2f} | precision {cov['precision']:.2f} | "
                  f"krillion found: {cov['krillion_found']}")

    RESULTS.mkdir(exist_ok=True)
    out = pd.concat(all_cands, ignore_index=True)
    out[["prompt_uid", "prompt_text", "candidate", "norm", "source", "llm_round"]].to_csv(
        DATA / "candidates.csv", index=False)
    rep = pd.DataFrame(report)
    style_tag = llm.style if llm else "nollm"
    rep.to_csv(RESULTS / f"part1_coverage_{style_tag}.csv", index=False)

    if len(rep):
        cols = ["recall", "precision", "recall_plankton", "recall_rare", "recall_deepcut",
                "krillion_found"]
        print("\n=== Coverage summary (mean over prompts) ===")
        print(rep[cols].mean().round(3).to_string())
        print("\nBy prompt type:")
        print(rep.groupby("type")[cols].mean().round(3).to_string())
        print(f"\nAnswers found by source: llm={rep['hits_from_llm'].sum()}, "
              f"wikidata={rep['hits_from_wikidata'].sum()}, both={rep['hits_from_both'].sum()}")
    print(f"\nWrote data/candidates.csv ({len(out):,} rows) and results/part1_coverage_{style_tag}.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--make-template", action="store_true", help="create prompt_types.csv")
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct",
                    help="HF chat model; try Qwen/Qwen2.5-3B-Instruct if your laptop can")
    ap.add_argument("--rounds", type=int, default=6, help="max LLM list rounds per prompt")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--no-llm", action="store_true", help="Wikidata only")
    ap.add_argument("--no-wikidata", action="store_true", help="LLM only")
    ap.add_argument("--style", default="fewshot", choices=STYLES,
                    help="LLM prompt style (see comments above ListLLM)")
    a = ap.parse_args()
    if a.make_template:
        make_template()
    else:
        main(a.model, a.rounds, a.limit, not a.no_llm, not a.no_wikidata, a.style)