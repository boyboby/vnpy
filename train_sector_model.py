#!/usr/bin/env python3
"""Semiconductor SECTOR-TIMING model for the HBM / storage-chip universe.

Honest finding from ablation (walk-forward, 316 semi stocks, ~77k rows):
  * Intra-sector RANKING (which semi beats its peers) cannot be improved — directional
    accuracy ~50%; within a tightly-correlated sector, cross-sectional dispersion is mostly
    noise. The general pool model (ranks vs the whole 2253 market) is the right ranking tool.
  * Sector TIMING works: predicting a semi stock's ABSOLUTE forward return is materially
    improved by sector-regime features (sector mean momentum, breadth). On 20d, RankIC
    0.011 -> 0.050 and directional (return>0) 0.487 -> 0.519.

So this model fills a capability the general (cross-sectional-excess) model lacks: an absolute
return / sector-timing call for semiconductors. Target = ABSOLUTE forward return; features =
base FEATURES + sector-regime features. Classifier emits P(absolute return > 0).

Saved to models_sector/:
  xgb/lgb/scaler_{5,10,20}d.joblib       absolute-return regressor
  dir_xgb/dir_lgb/dir_scaler_{5,10,20}d  P(return>0) classifier
  feature_cols_sector.joblib             FEATURES + SECTOR_FEATURES
  meta_sector.json                       includes the base-vs-+sector ablation
"""

import hashlib
import json
import time
import warnings
from datetime import datetime
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import spearmanr
from sklearn.preprocessing import StandardScaler

from multi_horizon_predict import FEATURES, HORIZONS, calc_features, to_cache_code
from train_multi_target import purged_date_folds, recency_weights

warnings.filterwarnings("ignore")

MODEL_DIR = Path("models_sector")
UNIVERSE_FILE = Path("sector_semi_universe.json")
CACHE_DIR = Path("cache")
BSE_CACHE_DIR = CACHE_DIR / "bse"
MIN_SECTOR_NAMES = 15

# Sector-regime features (computed per date across the semiconductor universe). These are the
# ablation winners — they capture whether the SECTOR is trending/broad, which drives the absolute
# move of every (highly correlated) member.
SECTOR_FEATURES = [
    "sec_mom_mean_5",    # sector-mean 5d momentum (short-term sector trend)
    "sec_mom_mean_20",   # sector-mean 20d momentum (medium-term sector trend)
    "sec_breadth_up",    # fraction of sector up today (participation/breadth)
    "sec_rel_20",        # own 20d momentum minus sector mean (relative position in sector)
]
ALL_FEATURES = FEATURES + SECTOR_FEATURES

XGB = dict(n_estimators=400, max_depth=4, learning_rate=0.025, subsample=0.80,
           colsample_bytree=0.75, reg_alpha=1.0, reg_lambda=4.0, min_child_weight=15,
           objective="reg:pseudohubererror", random_state=42, n_jobs=-1, verbosity=0)
LGB = dict(n_estimators=400, max_depth=4, learning_rate=0.025, subsample=0.80,
           colsample_bytree=0.75, reg_alpha=1.0, reg_lambda=4.0, min_child_samples=40,
           objective="huber", random_state=42, n_jobs=-1, verbose=-1)
CLS_XGB = dict(n_estimators=400, max_depth=4, learning_rate=0.025, subsample=0.8,
               colsample_bytree=0.8, reg_alpha=1.0, reg_lambda=4.0, min_child_weight=20,
               objective="binary:logistic", eval_metric="logloss", random_state=42,
               n_jobs=-1, verbosity=0)
CLS_LGB = dict(n_estimators=400, max_depth=4, learning_rate=0.025, subsample=0.8,
               colsample_bytree=0.8, reg_alpha=1.0, reg_lambda=4.0, min_child_samples=40,
               objective="binary", random_state=42, n_jobs=-1, verbose=-1)


def load_one(code):
    if code.startswith(("8", "92")):
        p = BSE_CACHE_DIR / f"{code}.json"
        if p.exists():
            try:
                payload = json.loads(p.read_text())
                data = payload["data"] if isinstance(payload, dict) and "data" in payload else payload
                df = pd.DataFrame(data)
                if len(df) >= 120:
                    df["date"] = pd.to_datetime(df["date"]); df["code"] = code
                    return df
            except Exception:
                return None
    for months in (12, 6):
        key = f"{to_cache_code(code)}_{months}m"
        p = CACHE_DIR / (hashlib.md5(key.encode()).hexdigest() + ".json")
        if not p.exists():
            continue
        try:
            df = pd.DataFrame(json.loads(p.read_text())["data"])
            if len(df) >= 120:
                df["date"] = pd.to_datetime(df["date"]); df["code"] = code
                return df
        except Exception:
            continue
    return None


def add_sector_features(featured):
    g = featured.groupby("date")
    featured["sec_mom_mean_5"] = g["mom_5"].transform("mean")
    featured["sec_mom_mean_20"] = g["mom_20"].transform("mean")
    featured["sec_breadth_up"] = g["ret_1d"].transform(lambda s: (s > 0).mean())
    featured["sec_rel_20"] = featured["mom_20"] - featured["sec_mom_mean_20"]
    return featured


def rank_ic_by_date(frame, actual, predicted):
    s = frame[["date"]].copy(); s["a"] = actual; s["p"] = predicted
    vals = []
    for _, gg in s.groupby("date"):
        if len(gg) < 10:
            continue
        v = spearmanr(gg["a"], gg["p"]).statistic
        if np.isfinite(v):
            vals.append(v)
    return float(np.mean(vals)) if vals else float("nan")


def directional_by_conf(oof, quantiles=(0.0, 0.5, 0.7, 0.8, 0.9)):
    rep = {}
    for q in quantiles:
        hits = tot = 0
        for _, gg in oof.groupby("date"):
            if len(gg) < 10:
                continue
            conf = (gg["prob"] - 0.5).abs()
            sel = gg[conf >= conf.quantile(q)]
            hits += int(((sel["prob"] > 0.5).astype(int) == sel["label"]).sum())
            tot += len(sel)
        rep[f"top_{round((1 - q) * 100)}pct"] = {"acc": hits / tot if tot else None, "n": tot}
    return rep


def main():
    started = time.time()
    MODEL_DIR.mkdir(exist_ok=True)
    universe = json.loads(UNIVERSE_FILE.read_text(encoding="utf-8"))
    codes = sorted(universe)
    print(f"Loading {len(codes)} semiconductor stocks...")
    frames = [df for c in codes if (df := load_one(c)) is not None]
    raw = pd.concat(frames, ignore_index=True)
    for col in ("open", "high", "low", "close", "volume", "amount", "turn"):
        raw[col] = pd.to_numeric(raw[col], errors="coerce")
    print(f"Loaded {raw['code'].nunique()} stocks, {len(raw):,} rows")

    print("Building per-stock + sector-regime features...")
    featured = raw.groupby("code", group_keys=False).apply(calc_features).reset_index(drop=True)
    counts = featured.groupby("date")["code"].transform("count")
    featured = featured[counts >= MIN_SECTOR_NAMES].reset_index(drop=True)
    featured = add_sector_features(featured)

    meta = {
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "universe_size": int(raw["code"].nunique()),
        "rows": len(featured),
        "task": "ABSOLUTE forward return + P(>0) for semiconductors (sector timing)",
        "target_mode": "absolute_return",
        "base_features": FEATURES,
        "sector_features": SECTOR_FEATURES,
        "ablation": {},
        "models": {},
    }

    fitted = {}
    for days in HORIZONS:
        fwd = featured.groupby("code")["close"].shift(-days) / featured["close"] - 1
        featured["t"] = fwd
        featured["label"] = (fwd > 0).astype(int)

        print(f"\n=== {days}d ===")
        ablation = {}
        for tag, feats in (("base", FEATURES), ("+sector", ALL_FEATURES)):
            data = featured.dropna(subset=feats + ["t"]).sort_values(["date", "code"]).reset_index(drop=True)
            x = data[feats].to_numpy(float); y = data["t"].to_numpy(float); yl = data["label"].to_numpy(int)
            ics = []; oof_rows = []
            for tr, va in purged_date_folds(data, days, splits=4):
                sc = StandardScaler().fit(x[tr]); w = recency_weights(data.iloc[tr]["date"])
                xr = xgb.XGBRegressor(**XGB); lr = lgb.LGBMRegressor(**LGB)
                xr.fit(sc.transform(x[tr]), y[tr], sample_weight=w); lr.fit(sc.transform(x[tr]), y[tr], sample_weight=w)
                pred = 0.5 * xr.predict(sc.transform(x[va])) + 0.5 * lr.predict(sc.transform(x[va]))
                ics.append(rank_ic_by_date(data.iloc[va], y[va], pred))
                xc = xgb.XGBClassifier(**CLS_XGB); lc = lgb.LGBMClassifier(**CLS_LGB)
                xc.fit(sc.transform(x[tr]), yl[tr], sample_weight=w); lc.fit(sc.transform(x[tr]), yl[tr], sample_weight=w)
                prob = 0.5 * xc.predict_proba(sc.transform(x[va]))[:, 1] + 0.5 * lc.predict_proba(sc.transform(x[va]))[:, 1]
                f = data.iloc[va][["date"]].copy(); f["label"] = yl[va]; f["prob"] = prob
                oof_rows.append(f)
            oof = pd.concat(oof_rows, ignore_index=True)
            dr = directional_by_conf(oof)
            ablation[tag] = {"rank_ic": float(np.nanmean(ics)),
                             "dir_overall": dr["top_100pct"]["acc"],
                             "dir_top30pct": dr["top_30pct"]["acc"],
                             "dir_top10pct": dr["top_10pct"]["acc"]}
            print(f"  {tag:<8} RankIC={ablation[tag]['rank_ic']:+.4f}  "
                  f"dir={ablation[tag]['dir_overall']:.3f}  "
                  f"top30%={ablation[tag]['dir_top30pct']:.3f}  top10%={ablation[tag]['dir_top10pct']:.3f}")
        meta["ablation"][f"{days}d"] = ablation
        gain = ablation["+sector"]["rank_ic"] - ablation["base"]["rank_ic"]
        print(f"  RankIC gain from sector features: {gain:+.4f}")

        # final fit with sector features on all data
        data = featured.dropna(subset=ALL_FEATURES + ["t"]).sort_values(["date", "code"]).reset_index(drop=True)
        x = data[ALL_FEATURES].to_numpy(float); y = data["t"].to_numpy(float); yl = data["label"].to_numpy(int)
        sc = StandardScaler().fit(x); w = recency_weights(data["date"])
        xr = xgb.XGBRegressor(**XGB); lr = lgb.LGBMRegressor(**LGB)
        xr.fit(sc.transform(x), y, sample_weight=w); lr.fit(sc.transform(x), y, sample_weight=w)
        xc = xgb.XGBClassifier(**CLS_XGB); lc = lgb.LGBMClassifier(**CLS_LGB)
        xc.fit(sc.transform(x), yl, sample_weight=w); lc.fit(sc.transform(x), yl, sample_weight=w)
        fitted[days] = dict(xr=xr, lr=lr, sc=sc, xc=xc, lc=lc)
        meta["models"][f"{days}d"] = {
            "samples": len(data),
            "cv_rank_ic": ablation["+sector"]["rank_ic"],
            "cv_dir_overall": ablation["+sector"]["dir_overall"],
            "cv_dir_top30pct": ablation["+sector"]["dir_top30pct"],
        }

    for days, m in fitted.items():
        joblib.dump(m["xr"], MODEL_DIR / f"xgb_{days}d.joblib")
        joblib.dump(m["lr"], MODEL_DIR / f"lgb_{days}d.joblib")
        joblib.dump(m["sc"], MODEL_DIR / f"scaler_{days}d.joblib")
        joblib.dump(m["xc"], MODEL_DIR / f"dir_xgb_{days}d.joblib")
        joblib.dump(m["lc"], MODEL_DIR / f"dir_lgb_{days}d.joblib")
        joblib.dump(m["sc"], MODEL_DIR / f"dir_scaler_{days}d.joblib")
    joblib.dump(ALL_FEATURES, MODEL_DIR / "feature_cols_sector.joblib")
    meta["elapsed_seconds"] = round(time.time() - started, 1)
    (MODEL_DIR / "meta_sector.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nDone in {meta['elapsed_seconds']}s -> {MODEL_DIR}/")


if __name__ == "__main__":
    main()
