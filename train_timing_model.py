#!/usr/bin/env python3
"""Short-term SECTOR-RELATIVE TIMING model (relative-strength momentum) for semiconductors.

Goal (user): time entries/exits to capture short-term excess return RELATIVE TO THE SECTOR.

What was rigorously rejected first (all ~50% directional, near coin-flip):
  - intra-sector ranking at 5/10/20d
  - short-term reversal features at 1/2/3/5d
The signal that DOES work (clean, monotonic single-factor evidence): relative-strength MOMENTUM
continuation. Stocks that have outperformed the sector over the past ~10-20d keep beating it
over the next 5d. Quintile spread (Q5-Q1) of future-5d sector-excess by past-20d relative
strength is ~+1.33% per 5d, monotonic across quintiles.

This model targets future 5d (and 3d) INTRA-SECTOR EXCESS return, using relative-strength
features (own return/strength minus the sector mean over several lookbacks) plus a few absolute
context features. Validated walk-forward; we report RankIC, directional accuracy, and the
top-minus-bottom quintile excess spread (the actual rotation payoff).

Saved to models_timing/:
  xgb/lgb/scaler_{3,5}d.joblib + meta_timing.json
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

from multi_horizon_predict import calc_features, to_cache_code
from train_multi_target import purged_date_folds, recency_weights

warnings.filterwarnings("ignore")

MODEL_DIR = Path("models_timing")
UNIVERSE_FILE = Path("sector_semi_universe.json")
CACHE_DIR = Path("cache")
BSE_CACHE_DIR = CACHE_DIR / "bse"
HORIZONS = (3, 5)
MIN_NAMES = 20

# Relative-strength / momentum features (own minus sector mean, several lookbacks) + context.
TIMING_FEATURES = [
    "rs_3", "rs_5", "rs_10", "rs_20",     # past-N relative-to-sector cumulative return
    "rs_rank_20", "rs_rank_10",           # percentile rank of past-N relative strength in sector
    "rel_ma5", "rel_ma10",                # relative position vs sector MA-distance
    "rel_vol_20",                          # relative realized vol vs sector (risk context)
    "rel_turn",                            # relative turnover (attention)
    "abs_mom_20", "abs_vol_20", "rsi_14",  # absolute context
]

XGB = dict(n_estimators=350, max_depth=4, learning_rate=0.03, subsample=0.8,
           colsample_bytree=0.8, reg_alpha=1.0, reg_lambda=4.0, min_child_weight=15,
           objective="reg:pseudohubererror", random_state=42, n_jobs=-1, verbosity=0)
LGB = dict(n_estimators=350, max_depth=4, learning_rate=0.03, subsample=0.8,
           colsample_bytree=0.8, reg_alpha=1.0, reg_lambda=4.0, min_child_samples=40,
           objective="huber", random_state=42, n_jobs=-1, verbose=-1)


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


def build_features(raw):
    """Per-stock base features + cross-sectional relative-strength features."""
    feat = raw.groupby("code", group_keys=False).apply(calc_features).reset_index(drop=True)
    counts = feat.groupby("date")["code"].transform("count")
    feat = feat[counts >= MIN_NAMES].reset_index(drop=True)
    feat = feat.sort_values(["code", "date"])
    # daily relative-to-sector return
    feat["sec_ret1"] = feat.groupby("date")["ret_1d"].transform("mean")
    feat["rel1"] = feat["ret_1d"] - feat["sec_ret1"]
    for n in (3, 5, 10, 20):
        feat[f"rs_{n}"] = feat.groupby("code")["rel1"].transform(lambda s: s.rolling(n).sum())
    g = feat.groupby("date")
    feat["rs_rank_20"] = g["rs_20"].rank(pct=True)
    feat["rs_rank_10"] = g["rs_10"].rank(pct=True)
    feat["rel_ma5"] = feat["ma_ratio_5"] - g["ma_ratio_5"].transform("mean")
    feat["rel_ma10"] = feat["ma_ratio_10"] - g["ma_ratio_10"].transform("mean")
    feat["rel_vol_20"] = feat["vol_20d"] - g["vol_20d"].transform("mean")
    feat["rel_turn"] = feat["turn_ratio"] - g["turn_ratio"].transform("mean")
    feat["abs_mom_20"] = feat["mom_20"]
    feat["abs_vol_20"] = feat["vol_20d"]
    return feat


def metrics_by_date(frame, actual, predicted):
    s = frame[["date"]].copy(); s["a"] = actual; s["p"] = predicted
    ics, spreads, hit, tot = [], [], 0, 0
    for _, gg in s.groupby("date"):
        if len(gg) < MIN_NAMES:
            continue
        ic = spearmanr(gg["a"], gg["p"]).statistic
        if np.isfinite(ic):
            ics.append(ic)
        q = gg["p"].quantile([0.2, 0.8])
        top = gg[gg["p"] >= q.iloc[1]]["a"].mean()
        bot = gg[gg["p"] <= q.iloc[0]]["a"].mean()
        if np.isfinite(top) and np.isfinite(bot):
            spreads.append(top - bot)
        hit += int(((gg["p"] > 0) == (gg["a"] > 0)).sum()); tot += len(gg)
    return (float(np.mean(ics)) if ics else float("nan"),
            float(np.mean(spreads)) if spreads else float("nan"),
            hit / tot if tot else float("nan"))


def main():
    started = time.time()
    MODEL_DIR.mkdir(exist_ok=True)
    codes = sorted(json.loads(UNIVERSE_FILE.read_text(encoding="utf-8")))
    print(f"Loading {len(codes)} semiconductor stocks...")
    raw = pd.concat([df for c in codes if (df := load_one(c)) is not None], ignore_index=True)
    for col in ("open", "high", "low", "close", "volume", "amount", "turn"):
        raw[col] = pd.to_numeric(raw[col], errors="coerce")
    print(f"Loaded {raw['code'].nunique()} stocks, {len(raw):,} rows. Building features...")
    feat = build_features(raw)

    meta = {"trained_at": datetime.now().isoformat(timespec="seconds"),
            "universe_size": int(raw["code"].nunique()),
            "task": "future {3,5}d intra-sector EXCESS return (relative-strength rotation timing)",
            "features": TIMING_FEATURES, "horizons": list(HORIZONS), "models": {}}

    fitted = {}
    for h in HORIZONS:
        fwd = feat.groupby("code")["close"].shift(-h) / feat["close"] - 1
        feat["t"] = fwd - fwd.groupby(feat["date"]).transform("mean")  # intra-sector excess
        data = feat.dropna(subset=TIMING_FEATURES + ["t"]).sort_values(["date", "code"]).reset_index(drop=True)
        x = data[TIMING_FEATURES].to_numpy(float); y = data["t"].to_numpy(float)
        print(f"\n=== {h}d intra-sector excess ({len(data):,} rows) ===")
        ics, sps, accs = [], [], []
        for tr, va in purged_date_folds(data, h, splits=4):
            sc = StandardScaler().fit(x[tr]); w = recency_weights(data.iloc[tr]["date"])
            xr = xgb.XGBRegressor(**XGB); lr = lgb.LGBMRegressor(**LGB)
            xr.fit(sc.transform(x[tr]), y[tr], sample_weight=w); lr.fit(sc.transform(x[tr]), y[tr], sample_weight=w)
            pred = 0.5 * xr.predict(sc.transform(x[va])) + 0.5 * lr.predict(sc.transform(x[va]))
            ic, sp, acc = metrics_by_date(data.iloc[va], y[va], pred)
            ics.append(ic); sps.append(sp); accs.append(acc)
        print(f"  CV RankIC={np.nanmean(ics):+.4f}  多空价差(top20-bot20)={np.nanmean(sps)*100:+.2f}%/{h}d  方向准确率={np.nanmean(accs):.3f}")
        meta["models"][f"{h}d"] = {"cv_rank_ic": float(np.nanmean(ics)),
                                   "cv_longshort_spread": float(np.nanmean(sps)),
                                   "cv_directional": float(np.nanmean(accs)), "samples": len(data)}
        sc = StandardScaler().fit(x); w = recency_weights(data["date"])
        xr = xgb.XGBRegressor(**XGB); lr = lgb.LGBMRegressor(**LGB)
        xr.fit(sc.transform(x), y, sample_weight=w); lr.fit(sc.transform(x), y, sample_weight=w)
        fitted[h] = (xr, lr, sc)

    for h, (xr, lr, sc) in fitted.items():
        joblib.dump(xr, MODEL_DIR / f"xgb_{h}d.joblib")
        joblib.dump(lr, MODEL_DIR / f"lgb_{h}d.joblib")
        joblib.dump(sc, MODEL_DIR / f"scaler_{h}d.joblib")
    joblib.dump(TIMING_FEATURES, MODEL_DIR / "feature_cols_timing.joblib")
    meta["elapsed_seconds"] = round(time.time() - started, 1)
    (MODEL_DIR / "meta_timing.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nDone in {meta['elapsed_seconds']}s -> {MODEL_DIR}/")


if __name__ == "__main__":
    main()
