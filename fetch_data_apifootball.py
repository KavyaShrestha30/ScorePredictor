#!/usr/bin/env python3
"""
fetch_data_apifootball.py
-------------------------

Pulls historical results and upcoming fixtures from API-FOOTBALL (v3) and writes:

  • data/matches.csv   (date,home_team,away_team,home_goals,away_goals)
  • data/fixtures.csv  (date,home_team,away_team)

It supports BOTH providers:
  - Direct API-FOOTBALL (api-sports.io)
  - RapidAPI (api-football-v1)

Pick one:
  # api-sports.io key
  $env:APIFOOTBALL_KEY = "<YOUR_APISPORTS_KEY>"

  # RapidAPI key
  $env:RAPIDAPI_KEY = "<YOUR_RAPIDAPI_KEY>"

Usage examples (PowerShell / Bash):

  # Finished matches (EPL = league 39), seasons 2023 and 2024
  python fetch_data_apifootball.py results --league 39 --seasons 2023 2024 --out_dir data

  # Upcoming fixtures (next 14 days)
  python fetch_data_apifootball.py fixtures --league 39 --season 2025 --days_ahead 14 --out_dir data

Optional:
  --provider apisports|rapidapi   (auto-detect by env vars if omitted)
  --only_teams "Arsenal,Chelsea"  (fixtures filter)
  --verbose                       (log requests)

Install:
  pip install requests pandas
"""
from __future__ import annotations

import argparse
import datetime as dt
import os
import json
from typing import Dict, Iterable, List, Optional
from datetime import date

import pandas as pd
import requests

# Providers & constants
API_BASE_APISPORTS = "https://v3.football.api-sports.io"
USER_AGENT = "score-predictor/1.1"
SLEEP_BETWEEN_REQUESTS = 0.35  # be gentle with rate limits

# def get_results():
#     headers = {
#         "x-apisports-key": API_KEY,
#         "User-Agent": USER_AGENT,
#         "Accept": "application/json",
#     }
#     url = f"{API_BASE_APISPORTS}/fixtures"
    
#     r = requests.get(url, headers=headers, params={"league":39, "season":2023})
#     if r.status_code != 200:
#         raise RuntimeError(f"API error {r.status_code}: {r.text[:200]}")
#     data = r.json()
#     if not isinstance(data, dict) or "response" not in data or "paging" not in data:
#         raise RuntimeError(f"Unexpected API response shape: {str(data)[:200]}")
#     return data

# def main():
#     print(get_results())

# if __name__ == "__main__":
#     main()

# ----------------------------
# Status helpers
# ----------------------------

def _status_is_final(short_status: str) -> bool:
    # FT=full time, AET=after ET, PEN=after pens
    return short_status in {"FT", "AET", "PEN"}

def _status_is_scheduled(short_status: str) -> bool:
    # NS, PST, TBD, TIME are upcoming/scheduled; allow LIVE as well in fetch_fixtures
    return short_status in {"NS", "PST", "TBD", "TIME"}

# # ----------------------------
# # HTTP helpers
# # ----------------------------

def _api_get(path: str, params: Dict, api_key: str, verbose: bool=False) -> dict:
    
    headers = {
        "x-apisports-key": api_key,
        "User-Agent": USER_AGENT,
        "Accept": "application/json",
    }
    base = API_BASE_APISPORTS

    url = f"{base}{path}"
    if verbose:
        print(f"GET {url} params={params}")

    r = requests.get(url, headers=headers, params=params)
    if r.status_code != 200:
        raise RuntimeError(f"API error {r.status_code}: {r.text[:200]}")
    data = r.json()
    if not isinstance(data, dict) or "response" not in data or "paging" not in data:
        raise RuntimeError(f"Unexpected API response shape: {str(data)[:200]}")
    return data

# def _paginate(path: str, base_params: Dict, api_key: str, verbose: bool=False) -> List[dict]:
#     page = 1
#     out: List[dict] = []
#     while True:
#         params = dict(base_params)
#         params["page"] = page
#         data = _api_get(path, params, api_key, verbose)
#         out.extend(data.get("response", []))
#         cur = data.get("paging", {}).get("current", page)
#         total = data.get("paging", {}).get("total", page)
#         if cur >= total:
#             break
#         page += 1
#         time.sleep(SLEEP_BETWEEN_REQUESTS)
#     return out

# ----------------------------
# Data builders
# ----------------------------

def fetch_results(league: int, season: int, api_key: str, verbose: bool=False) -> pd.DataFrame:
    rows: List[Dict] = []
    
    base = {"league": league, "season": season}
    items = _api_get("/fixtures", base, api_key, verbose)
    
    if not items:
        print(f"[warn] No data returned for league={league} season={season}. Check the ID/year or plan coverage.")
    for fx in items["response"]:
        # status = (fx.get("fixture", {}).get("status", {}) or {}).get("short", "")
        # if not (_status_is_scheduled(status) or status == "LIVE"):
        #     continue
        home_team = fx["teams"]["home"]["name"]
        away_team = fx["teams"]["away"]["name"]
        home_goals = fx["goals"]["home"]
        away_goals = fx["goals"]["away"]
        # h = fx.get("teams", {}).get("home", {}) or {}
        # a = fx.get("teams", {}).get("away", {}) or {}
        date_iso = fx["fixture"]["date"]
        if not date_iso or home_team is None or away_team is None:
            continue
        if home_goals is None or away_goals is None:
            continue
        try:
            date = pd.to_datetime(date_iso).tz_localize(None)
        except Exception:
            continue
        rows.append({
            "date": date.normalize().date().isoformat(),
            "home_team": home_team,
            "away_team": away_team,
            "home_goals": int(home_goals),
            "away_goals": int(away_goals),
        })

    df = pd.DataFrame(rows, columns=["date", "home_team", "away_team", "home_goals", "away_goals"])
    if df.empty:
        print("[error] No finished matches returned by the API for your inputs.")
        print("        Double-check league ID (EPL=39) and season years (e.g., 2023, 2024),")
        return df
    df = df.drop_duplicates().sort_values("date").reset_index(drop=True)
    return df

def fetch_fixtures(
    league: int,
    season: int,
    api_key: str,
    #days_ahead: int = 14,
    #only_teams: Optional[List[str]] = None,
    verbose: bool=False,
) -> pd.DataFrame:
    # today = dt.date.today()
    # to_date = today + dt.timedelta(days=days_ahead)
    base = {"league": league, "season": season}

    rows: List[Dict] = []
    items = _api_get("/fixtures", base, api_key, verbose)
    if not items:
        print(f"[warn] No data returned for league={league} season={season}. Check the ID/year or plan coverage.")
    for fx in items["response"]:
        # status = (fx.get("fixture", {}).get("status", {}) or {}).get("short", "")
        # if not (_status_is_scheduled(status) or status == "LIVE"):
        #     continue
        home_team = fx["teams"]["home"]["name"]
        away_team = fx["teams"]["away"]["name"]
        # h = fx.get("teams", {}).get("home", {}) or {}
        # a = fx.get("teams", {}).get("away", {}) or {}
        date_iso = fx["fixture"]["date"]
        if not date_iso or home_team is None or away_team is None:
            continue
        try:
            date = pd.to_datetime(date_iso).tz_localize(None)
        except Exception:
            continue
        rows.append({
            "date": date.normalize().date().isoformat(),
            "home_team": home_team,
            "away_team": away_team
        })

    df = pd.DataFrame(rows, columns=["date", "home_team", "away_team"])
    if df.empty:
        print("[warn] No upcoming fixtures returned by the API for this window.")
        print("       Try increasing --days_ahead, verify league/season, or check off-season dates.")
        return df
    df = df.drop_duplicates().sort_values("date").reset_index(drop=True)
    return df

# ----------------------------
# CLI
# ----------------------------

def main():
    parser = argparse.ArgumentParser("Fetch matches & fixtures from API-FOOTBALL and write CSVs")
    parser.add_argument("--verbose", action="store_true", help="Print requests for debugging")

    sub = parser.add_subparsers(dest="cmd", required=True)

    # results subcommand
    p_res = sub.add_parser("results", help="Download historical finished matches to matches.csv")
    p_res.add_argument("--league", type=int, required=True, help="League ID (e.g., 39 = Premier League)")
    p_res.add_argument("--season", type=int, nargs="+", required=True,
                       help="Season to include (use starting year, e.g., 2023 2024)")
    p_res.add_argument("--out_dir", default="data", help="Directory to write matches.csv")
    p_res.add_argument("--api_key", default=None, help="API key override (otherwise read from env)")

    # fixtures subcommand
    p_fix = sub.add_parser("fixtures", help="Download upcoming fixtures to fixtures.csv")
    p_fix.add_argument("--league", type=int, required=True, help="League ID")
    p_fix.add_argument("--season", type=int, required=True, help="Season (starting year, e.g., 2025)")
    p_fix.add_argument("--days_ahead", type=int, default=14, help="How many days ahead to fetch")
    p_fix.add_argument("--only_teams", type=str, default=None, help="Comma-separated team filter (optional)")
    p_fix.add_argument("--out_dir", default="data", help="Directory to write fixtures.csv")
    p_fix.add_argument("--api_key", default=None, help="API key override (otherwise read from env)")

    args = parser.parse_args()

    # Choose env var name
    env_key_name = "APIFOOTBALL_KEY"
    api_key = (args.api_key
               or os.environ.get(env_key_name))

    if not api_key:
        raise SystemExit(f"Missing API key. Pass --api_key or set env {env_key_name}")

    os.makedirs(args.out_dir, exist_ok=True)

    if args.cmd == "results":
        df = fetch_results(args.league, args.season, api_key, args.verbose)
        if df is None or df.empty:
            raise SystemExit("No results to write. Adjust --seasons / provider / key and try again.")
        out_path = os.path.join(args.out_dir, "matches.csv")
        df.to_csv(out_path, index=False)
        print(f"Wrote {len(df):,} rows to {out_path}")

    elif args.cmd == "fixtures":
        only = None
        if args.only_teams:
            only = [t.strip() for t in args.only_teams.split(",") if t.strip()]
        df = fetch_fixtures(args.league, args.season, api_key, args.verbose)
        if df is None or df.empty:
            raise SystemExit("No fixtures to write. Try a wider --days_ahead or verify league/season.")
        out_path = os.path.join(args.out_dir, "fixtures.csv")
        df.to_csv(out_path, index=False)
        print(f"Wrote {len(df):,} rows to {out_path}")

if __name__ == "__main__":
    main()
