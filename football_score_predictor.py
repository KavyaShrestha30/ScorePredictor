#!/usr/bin/env python3
"""
Simple Football Match Score Predictor (PyTorch)
----------------------------------------------

Keeps it simple: predicts home/away goals for upcoming fixtures using ONLY
previous match results of both teams. No news, no head-to-head extras.

Features derived from recent results (time-aware, no leakage):
  • Rolling averages of goals for/against
  • Rolling average points (win=3, draw=1, loss=0)
  • Short-form sum of points (last 5)
  • Days since last match
  • A simple EMA "rating" from goal differences
  • (Optional) rolling xG if `home_xg/away_xg` exist in matches.csv

Data files (CSV):
  1) matches.csv  — historical results
     Required: date (YYYY-MM-DD), home_team, away_team, home_goals, away_goals
     Optional: home_xg, away_xg, competition
  2) fixtures.csv — upcoming matches to predict
     Required: date (YYYY-MM-DD), home_team, away_team

Usage
-----
Train:
  python football_score_predictor.py train \
    --matches data/matches.csv \
    --artifacts artifacts/ \
    --val_cutoff 2024-07-01

Predict:
  python football_score_predictor.py predict \
    --fixtures data/fixtures.csv \
    --matches data/matches.csv \
    --artifacts artifacts/ \
    --out predictions.csv

Notes
-----
- Unknown teams in fixtures (not present in training) caused an embedding
  index error. This refactor filters such fixtures by default (with a warning),
  or you can make it fail-fast with --strict-fixtures.
- Optional --normalize-names applies simple normalization to team names
  (lowercase/strip) in both train and predict so names match.

Output: Poisson rates (λ_home, λ_away), expected goals, and most-probable scoreline.
"""
from __future__ import annotations

import argparse
import dataclasses
from dataclasses import dataclass
from typing import Dict, Tuple, Optional, List
import os
import json
import math

import numpy as np
import pandas as pd

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from sklearn.preprocessing import StandardScaler
import joblib


# ----------------------------
# Config
# ----------------------------

@dataclass
class Config:
    rolling_window_matches: int = 5
    form_window_matches: int = 5
    team_emb_dim: int = 16
    numeric_hidden: int = 64
    combined_hidden: int = 64
    dropout: float = 0.1
    batch_size: int = 256
    lr: float = 1e-3
    weight_decay: float = 1e-5
    epochs: int = 30
    max_scoreline: int = 6
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


# ----------------------------
# Helpers
# ----------------------------

def parse_date(s: str) -> pd.Timestamp:
    return pd.to_datetime(s).tz_localize(None)


def normalize_name(s: str) -> str:
    # Simple normalization. Only used when --normalize-names is passed.
    return str(s).strip().lower()


def maybe_normalize_teams(df: pd.DataFrame, enable: bool) -> pd.DataFrame:
    if not enable:
        return df
    df = df.copy()
    if "home_team" in df.columns:
        df["home_team"] = df["home_team"].map(normalize_name)
    if "away_team" in df.columns:
        df["away_team"] = df["away_team"].map(normalize_name)
    return df


# ----------------------------
# Data prep (results-only)
# ----------------------------

def load_matches(path: str, normalize_names: bool=False) -> pd.DataFrame:
    df = pd.read_csv(path)
    req = ["date","home_team","away_team","home_goals","away_goals"]
    for c in req:
        if c not in df.columns:
            raise ValueError(f"matches.csv missing required column: {c}")
    df["date"] = df["date"].apply(parse_date)
    df = maybe_normalize_teams(df, normalize_names)
    df = df.sort_values("date").reset_index(drop=True)
    return df


def compute_team_rolling_features(matches: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Compute rolling form features based ONLY on previous results (no news/H2H)."""
    home_cols = {
        "team": matches["home_team"],
        "opponent": matches["away_team"],
        "goals_for": matches["home_goals"],
        "goals_against": matches["away_goals"],
        "is_home": 1,
        "date": matches["date"],
    }
    away_cols = {
        "team": matches["away_team"],
        "opponent": matches["home_team"],
        "goals_for": matches["away_goals"],
        "goals_against": matches["home_goals"],
        "is_home": 0,
        "date": matches["date"],
    }
    if "home_xg" in matches.columns and "away_xg" in matches.columns:
        home_cols["xg_for"], home_cols["xg_against"] = matches["home_xg"], matches["away_xg"]
        away_cols["xg_for"], away_cols["xg_against"] = matches["away_xg"], matches["home_xg"]

    long = pd.concat([pd.DataFrame(home_cols), pd.DataFrame(away_cols)], ignore_index=True)
    long = long.sort_values(["team","date"]).reset_index(drop=True)

    def pts_row(r):
        return 3 if r.goals_for > r.goals_against else 1 if r.goals_for == r.goals_against else 0
    long["points"] = long.apply(pts_row, axis=1)

    W = cfg.rolling_window_matches
    g = long.groupby("team", group_keys=False)
    long["gf_avg"] = g["goals_for"].apply(lambda s: s.shift().rolling(W).mean())
    long["ga_avg"] = g["goals_against"].apply(lambda s: s.shift().rolling(W).mean())
    long["pts_avg"] = g["points"].apply(lambda s: s.shift().rolling(W).mean())
    long["form_sum"] = g["points"].apply(lambda s: s.shift().rolling(cfg.form_window_matches).sum())
    long["days_since_last"] = g["date"].apply(lambda s: (s - s.shift()).dt.days).fillna(7)

    if "xg_for" in long.columns:
        long["xgf_avg"] = g["xg_for"].apply(lambda s: s.shift().rolling(W).mean())
        long["xga_avg"] = g["xg_against"].apply(lambda s: s.shift().rolling(W).mean())

    # Simple EMA rating on goal diff
    k = 0.2
    long["gd"] = long["goals_for"] - long["goals_against"]
    long["rating"] = 0.0
    for team, idx in long.groupby("team").indices.items():
        r = 0.0
        for i in idx:
            r = (1 - k) * r + k * float(long.loc[i, "gd"])  # EMA
            long.loc[i, "rating"] = r

    # Split back into home/away feature blocks and merge to original rows
    keep_cols = ["team","date","gf_avg","ga_avg","pts_avg","form_sum","days_since_last","rating"]
    if "xgf_avg" in long.columns:
        keep_cols += ["xgf_avg","xga_avg"]

    H = long[long["is_home"]==1][keep_cols].rename(columns={c: f"home_{c}" for c in keep_cols if c not in ["team","date"]})
    A = long[long["is_home"]==0][keep_cols].rename(columns={c: f"away_{c}" for c in keep_cols if c not in ["team","date"]})

    df = matches.merge(H, left_on=["home_team","date"], right_on=["team","date"], how="left")
    df = df.merge(A, left_on=["away_team","date"], right_on=["team","date"], how="left")
    df = df.drop(columns=[c for c in ["team_x","team_y"] if c in df.columns])
    return df


def make_team_index(matches: pd.DataFrame) -> Dict[str,int]:
    teams = pd.unique(pd.concat([matches["home_team"], matches["away_team"]]))
    return {t: i for i, t in enumerate(sorted(teams))}


# ----------------------------
# Dataset
# ----------------------------

BASE_NUMERIC_FEATURES = [
    "home_gf_avg","home_ga_avg","home_pts_avg","home_form_sum","home_days_since_last","home_rating",
    "away_gf_avg","away_ga_avg","away_pts_avg","away_form_sum","away_days_since_last","away_rating",
]

class MatchDataset(Dataset):
    def __init__(self, df: pd.DataFrame, team_to_idx: Dict[str,int], scaler: Optional[StandardScaler], train: bool, cfg: Config):
        self.df = df.reset_index(drop=True)
        self.team_to_idx = team_to_idx
        self.cfg = cfg

        # Filter out rows where either team is unknown (e.g., appears only after the training window)
        map_home = self.df["home_team"].map(self.team_to_idx)
        map_away = self.df["away_team"].map(self.team_to_idx)
        mask = map_home.notna() & map_away.notna()
        if mask.sum() < len(self.df):
            missing_rows = int((~mask).sum())
            kept_rows = int(mask.sum())
            print(f"[MatchDataset] Skipping {missing_rows} rows with unknown teams (keeping {kept_rows}). "
                  f"Ensure teams in validation/fixtures exist in training data or adjust --val_cutoff.")
        self.df = self.df[mask].reset_index(drop=True)

        feat_cols = list(BASE_NUMERIC_FEATURES)
        if "home_xgf_avg" in df.columns and "away_xgf_avg" in df.columns:
            feat_cols += ["home_xgf_avg","home_xga_avg","away_xgf_avg","away_xga_avg"]
        self.feat_cols = feat_cols

        Xn = self.df[self.feat_cols].astype(float).fillna(0.0).values
        if scaler is None:
            self.scaler = StandardScaler()
            self.Xn = self.scaler.fit_transform(Xn)
        else:
            self.scaler = scaler
            self.Xn = self.scaler.transform(Xn)

        self.home_idx = self.df["home_team"].map(self.team_to_idx).values.astype(np.int64)
        self.away_idx = self.df["away_team"].map(self.team_to_idx).values.astype(np.int64)

        self.train = train
        if train:
            self.y_home = self.df["home_goals"].astype(float).values
            self.y_away = self.df["away_goals"].astype(float).values

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        item = {
            "home_idx": torch.tensor(self.home_idx[i], dtype=torch.long),
            "away_idx": torch.tensor(self.away_idx[i], dtype=torch.long),
            "Xn": torch.tensor(self.Xn[i], dtype=torch.float32),
        }
        if self.train:
            item["y_home"] = torch.tensor(self.y_home[i], dtype=torch.float32)
            item["y_away"] = torch.tensor(self.y_away[i], dtype=torch.float32)
        return item


# ----------------------------
# Model (results-only)
# ----------------------------

class ScoreModel(nn.Module):
    def __init__(self, num_teams: int, num_numeric_features: int, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.team_emb = nn.Embedding(num_teams, cfg.team_emb_dim)
        self.numeric_tower = nn.Sequential(
            nn.Linear(num_numeric_features, cfg.numeric_hidden),
            nn.ReLU(),
            nn.Dropout(cfg.dropout),
        )
        self.combined = nn.Sequential(
            nn.Linear(cfg.team_emb_dim * 2 + cfg.numeric_hidden, cfg.combined_hidden),
            nn.ReLU(),
            nn.Dropout(cfg.dropout),
        )
        self.out_home = nn.Linear(cfg.combined_hidden, 1)
        self.out_away = nn.Linear(cfg.combined_hidden, 1)

    def forward(self, home_idx, away_idx, Xn):
        he = self.team_emb(home_idx)
        ae = self.team_emb(away_idx)
        xn = self.numeric_tower(Xn)
        h = self.combined(torch.cat([he, ae, xn], dim=1))
        return self.out_home(h).squeeze(1), self.out_away(h).squeeze(1)


# ----------------------------
# Training / Eval
# ----------------------------

def poisson_nll_loss(log_rate, target):
    return torch.nn.functional.poisson_nll_loss(log_rate, target, log_input=True, full=True)


def evaluate_loss(model: ScoreModel, loader: DataLoader, cfg: Config) -> float:
    device = cfg.device
    model.eval()
    total = 0.0
    with torch.no_grad():
        for b in loader:
            lgh, lga = model(b["home_idx"].to(device), b["away_idx"].to(device), b["Xn"].to(device))
            yh, ya = b["y_home"].to(device), b["y_away"].to(device)
            loss = poisson_nll_loss(lgh, yh) + poisson_nll_loss(lga, ya)
            total += loss.item() * len(yh)
    return total / len(loader.dataset)


def train_model(model: ScoreModel, train_loader: DataLoader, val_loader: DataLoader, cfg: Config):
    device = cfg.device
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    best_val = float('inf')
    best = None

    for epoch in range(cfg.epochs):
        model.train()
        total = 0.0
        for b in train_loader:
            opt.zero_grad()
            lgh, lga = model(b["home_idx"].to(device), b["away_idx"].to(device), b["Xn"].to(device))
            yh, ya = b["y_home"].to(device), b["y_away"].to(device)
            loss = poisson_nll_loss(lgh, yh) + poisson_nll_loss(lga, ya)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            total += loss.item() * len(yh)
        tr = total / len(train_loader.dataset)
        va = evaluate_loss(model, val_loader, cfg)
        print(f"Epoch {epoch+1}/{cfg.epochs}  train={tr:.4f}  val={va:.4f}")
        if va < best_val:
            best_val = va
            best = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if best is not None:
        model.load_state_dict(best)
    return model


# ----------------------------
# Orchestration
# ----------------------------

def time_split(df: pd.DataFrame, cutoff: Optional[str]=None):
    if cutoff is not None:
        cut = parse_date(cutoff)
        train = df[df.date < cut]
        val = df[df.date >= cut]
    else:
        df_s = df.sort_values("date")
        idx = int(len(df_s) * 0.9)
        cut = df_s.iloc[idx].date
        train = df[df.date < cut]
        val = df[df.date >= cut]
    return train.reset_index(drop=True), val.reset_index(drop=True)


def build_training_frames(matches_path: str, cfg: Config, artifacts_dir: str, val_cutoff: Optional[str], normalize_names: bool):
    os.makedirs(artifacts_dir, exist_ok=True)
    matches = load_matches(matches_path, normalize_names=normalize_names)
    feats = compute_team_rolling_features(matches, cfg)
    train_df, val_df = time_split(feats, val_cutoff)

    team_to_idx = make_team_index(feats)
    with open(os.path.join(artifacts_dir, "team_to_idx.json"), "w", encoding="utf-8") as f:
        json.dump(team_to_idx, f)

    train_ds = MatchDataset(train_df, team_to_idx, scaler=None, train=True, cfg=cfg)
    val_ds = MatchDataset(val_df, team_to_idx, scaler=train_ds.scaler, train=True, cfg=cfg)

    joblib.dump(train_ds.scaler, os.path.join(artifacts_dir, "scaler.joblib"))
    return train_ds, val_ds, team_to_idx


def train_command(args):
    cfg = Config()
    train_ds, val_ds, team_to_idx = build_training_frames(
        args.matches, cfg, args.artifacts, args.val_cutoff, normalize_names=args.normalize_names
    )

    num_teams = len(team_to_idx)
    num_numeric_features = len(train_ds.feat_cols)
    model = ScoreModel(num_teams, num_numeric_features, cfg)

    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False)

    model = train_model(model, train_loader, val_loader, cfg)

    torch.save(model.state_dict(), os.path.join(args.artifacts, "model.pt"))
    meta = {"feat_cols": train_ds.feat_cols, "cfg": dataclasses.asdict(cfg), "normalize_names": args.normalize_names}
    with open(os.path.join(args.artifacts, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print("Training complete. Artifacts saved to:", args.artifacts)


# ----------------------------
# Prediction on fixtures
# ----------------------------

def load_artifacts(artifacts_dir: str):
    with open(os.path.join(artifacts_dir, "team_to_idx.json"), "r", encoding="utf-8") as f:
        team_to_idx = json.load(f)
    scaler: StandardScaler = joblib.load(os.path.join(artifacts_dir, "scaler.joblib"))
    with open(os.path.join(artifacts_dir, "meta.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)
    cfg = Config(**meta.get("cfg", {}))
    return team_to_idx, scaler, meta, cfg


def prepare_fixture_features(fixtures: pd.DataFrame, matches: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    # Append fixtures (with NaN goals) to compute as-of rolling features correctly
    fx = fixtures.copy()
    fx["home_goals"] = np.nan
    fx["away_goals"] = np.nan
    all_df = pd.concat([matches, fx], ignore_index=True).sort_values("date")
    all_df = compute_team_rolling_features(all_df, cfg)
    out = all_df[all_df["home_goals"].isna()].copy().reset_index(drop=True)
    return out


class InferenceDataset(Dataset):
    """
    Drops fixtures whose teams aren't in team_to_idx (default), with a clear warning.
    Use --strict-fixtures to fail fast instead.
    """
    def __init__(self, df, team_to_idx, scaler, feat_cols, strict: bool=False):
        self.df_original_len = len(df)
        self.df = df.reset_index(drop=True)
        self.team_to_idx = team_to_idx
        self.feat_cols = feat_cols

        # Map teams -> indices with NA support
        map_home = self.df["home_team"].map(self.team_to_idx)
        map_away = self.df["away_team"].map(self.team_to_idx)

        mask = map_home.notna() & map_away.notna()
        dropped = int((~mask).sum())
        if dropped > 0:
            bad = self.df.loc[~mask, ["date","home_team","away_team"]]
            unknown = sorted(set(bad["home_team"]).union(set(bad["away_team"])) - set(self.team_to_idx))
            msg = (f"[predict] Found {dropped} fixture(s) with unknown team(s). "
                   f"Unknown teams: {unknown}")
            if strict:
                raise ValueError(msg + " (strict mode)")
            else:
                print(msg + " — dropping these rows.")
        self.df = self.df[mask].reset_index(drop=True)
        map_home = map_home[mask]
        map_away = map_away[mask]

        Xn = self.df[self.feat_cols].astype(float).fillna(0.0).values
        self.Xn = scaler.transform(Xn)

        # Safe int arrays
        self.home_idx = map_home.astype(int).to_numpy(dtype=np.int64)
        self.away_idx = map_away.astype(int).to_numpy(dtype=np.int64)

        # Final sanity check against embedding size
        n = len(self.team_to_idx)
        if (self.home_idx.size and (self.home_idx.max(initial=-1) >= n or self.home_idx.min(initial=0) < 0)) \
           or (self.away_idx.size and (self.away_idx.max(initial=-1) >= n or self.away_idx.min(initial=0) < 0)):
            raise ValueError("[predict] Team index out of range after mapping — check team_to_idx/artifacts.")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        return {
            "home_idx": torch.tensor(self.home_idx[i], dtype=torch.long),
            "away_idx": torch.tensor(self.away_idx[i], dtype=torch.long),
            "Xn": torch.tensor(self.Xn[i], dtype=torch.float32),
        }


def predict_command(args):
    matches = load_matches(args.matches, normalize_names=args.normalize_names)
    fixtures = pd.read_csv(args.fixtures)
    for c in ["date","home_team","away_team"]:
        if c not in fixtures.columns:
            raise ValueError(f"fixtures.csv missing required column: {c}")
    fixtures["date"] = fixtures["date"].apply(parse_date)
    fixtures = maybe_normalize_teams(fixtures, args.normalize_names)

    team_to_idx, scaler, meta, cfg = load_artifacts(args.artifacts)

    # If artifacts were trained with different normalization, respect that
    if bool(meta.get("normalize_names", False)) != bool(args.normalize_names):
        print("[warn] --normalize-names flag differs from training artifacts. "
              "For best results, use the same setting used at train time.")

    feat_df = prepare_fixture_features(fixtures, matches, cfg)

    feat_cols = meta.get("feat_cols", list(BASE_NUMERIC_FEATURES))
    ds = InferenceDataset(feat_df, team_to_idx, scaler, feat_cols, strict=args.strict_fixtures)

    # If everything was dropped, produce an empty CSV with headers and exit gracefully
    if len(ds) == 0:
        empty_cols = ["date","home_team","away_team","expected_home_goals","expected_away_goals",
                      "most_probable_home_goals","most_probable_away_goals","most_probable_score_prob"]
        pd.DataFrame(columns=empty_cols).to_csv(args.out, index=False)
        print("[predict] No valid fixtures to score (all had unknown teams). Saved empty file:", args.out)
        return

    loader = DataLoader(ds, batch_size=512, shuffle=False)

    num_teams = len(team_to_idx)
    model = ScoreModel(num_teams, len(feat_cols), cfg)
    model.load_state_dict(torch.load(os.path.join(args.artifacts, "model.pt"), map_location=cfg.device))
    model.to(cfg.device)
    model.eval()

    lam_h, lam_a = [], []
    with torch.no_grad():
        for b in loader:
            lgh, lga = model(b["home_idx"].to(cfg.device), b["away_idx"].to(cfg.device), b["Xn"].to(cfg.device))
            lam_h.extend(torch.exp(lgh).cpu().numpy())
            lam_a.extend(torch.exp(lga).cpu().numpy())

    def poisson_argmax(lambda_home: float, lambda_away: float, K: int):
        # Most probable (h,a) under independent Poissons up to K
        def pmf(k, lam):
            return (lam**k) * math.exp(-lam) / math.factorial(k)
        best = (0,0,0.0)
        for h in range(K+1):
            ph = pmf(h, lambda_home)
            for a in range(K+1):
                p = ph * pmf(a, lambda_away)
                if p > best[2]:
                    best = (h,a,p)
        return best

    rows = []
    for i, row in ds.df.iterrows():
        lh, la = float(lam_h[i]), float(lam_a[i])
        h, a, p = poisson_argmax(lh, la, cfg.max_scoreline)
        rows.append({
            "date": row["date"].date().isoformat(),
            "home_team": row["home_team"],
            "away_team": row["away_team"],
            "expected_home_goals": round(lh, 2),
            "expected_away_goals": round(la, 2),
            "most_probable_home_goals": h,
            "most_probable_away_goals": a,
            "most_probable_score_prob": round(p, 4),
        })

    out = pd.DataFrame(rows)
    out.to_csv(args.out, index=False)
    kept = len(ds)
    dropped = ds.df_original_len - kept if hasattr(ds, "df_original_len") else 0
    msg_extra = f" (dropped {dropped} unknown-fixture rows)" if dropped else ""
    print(f"Saved predictions to {args.out} with {kept} fixtures{msg_extra}.")


# ----------------------------
# CLI
# ----------------------------

def main():
    parser = argparse.ArgumentParser("Results-Only Football Score Predictor (PyTorch)")
    sub = parser.add_subparsers(dest="cmd")

    # Train
    p_tr = sub.add_parser("train", help="Train the model")
    p_tr.add_argument("--matches", required=True)
    p_tr.add_argument("--artifacts", required=True)
    p_tr.add_argument("--val_cutoff", default=None, help="YYYY-MM-DD")
    p_tr.add_argument("--normalize-names", action="store_true",
                      help="Normalize team names (lowercase/strip) in training and save that setting in artifacts.")

    # Predict
    p_pr = sub.add_parser("predict", help="Predict upcoming fixtures")
    p_pr.add_argument("--fixtures", required=True)
    p_pr.add_argument("--matches", required=True)
    p_pr.add_argument("--artifacts", required=True)
    p_pr.add_argument("--out", required=True)
    p_pr.add_argument("--normalize-names", action="store_true",
                      help="Apply the same team-name normalization used at train time (recommended).")
    p_pr.add_argument("--strict-fixtures", action="store_true",
                      help="Fail if any fixture contains an unknown team instead of dropping it.")

    args = parser.parse_args()
    if args.cmd == "train":
        train_command(args)
    elif args.cmd == "predict":
        predict_command(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
