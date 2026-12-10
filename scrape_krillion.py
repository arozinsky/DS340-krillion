"""
Scrape the krilliongame.com Krillion archive into CSVs.

Each dated page (/krillion-answers/YYYY-MM-DD/) embeds its full answer data as JSON in
<script id="krilling-practice-data" type="application/json">, shaped like:
  {date, dayNumber, dates:[{date, dayNumber}...],
   prompts:[{id, text, answers:[{answer, tier, score}, ...]}, ...]}

Outputs:
  data/prompts.csv  -> prompt_uid, date, day_number, prompt_id, prompt_text, n_answers
  data/answers.csv  -> prompt_uid, answer, tier, score
  data/raw/<date>.json (cached raw JSON so you never need to re-download)
<<<<<<< HEAD

Usage:  pip install requests beautifulsoup4 pandas
        python scrape_krillion.py            # all dates
=======
>>>>>>> 560e024be9bf49416f6b386c02c701edf79e75ab
"""
import argparse, json, time
from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup

BASE = "https://krilliongame.com/krillion-answers/"
HEADERS = {"User-Agent": "DS340 course project scraper (polite, cached)"}
OUT = Path("data")
RAW = OUT / "raw"


def fetch_day(date: str, session: requests.Session) -> dict:
    cache = RAW / f"{date}.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    r = session.get(f"{BASE}{date}/", headers=HEADERS, timeout=60)
    r.raise_for_status()
    tag = BeautifulSoup(r.text, "html.parser").find("script", id="krilling-practice-data")
    if tag is None:
        raise ValueError(f"No embedded data on {date}")
    data = json.loads(tag.string)
    cache.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    time.sleep(2)  # be polite: only on real downloads
    return data


def main(limit=None):
    RAW.mkdir(parents=True, exist_ok=True)
    s = requests.Session()

    # Any dated page lists every saved date; seed from the newest known one.
    seed = fetch_day("2026-11-14", s)
    dates = [d["date"] for d in seed["dates"]]
    if limit:
        dates = dates[:limit]

    prompt_rows, answer_rows = [], []
    for i, date in enumerate(dates, 1):
        try:
            day = fetch_day(date, s)
        except Exception as e:
            print(f"[skip] {date}: {e}")
            continue
        for p in day["prompts"]:
            uid = f"{date}_{p['id']}"
            prompt_rows.append(dict(prompt_uid=uid, date=date, day_number=day.get("dayNumber"),
                                    prompt_id=p["id"], prompt_text=p["text"],
                                    n_answers=len(p["answers"])))
            for a in p["answers"]:
                answer_rows.append(dict(prompt_uid=uid, answer=a["answer"],
                                        tier=a["tier"], score=a["score"]))
        print(f"[{i}/{len(dates)}] {date}: {len(day['prompts'])} prompts")

    pd.DataFrame(prompt_rows).to_csv(OUT / "prompts.csv", index=False)
    answers = pd.DataFrame(answer_rows)
    answers.to_csv(OUT / "answers.csv", index=False)
    print(f"\n{len(prompt_rows)} prompts, {len(answers)} answer rows")
    print(answers["tier"].value_counts())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    main(ap.parse_args().limit)
