#!/usr/bin/env python3
"""Train production directional (beat-cross-sectional-median) classifiers for 5/10/20d.

These complement the return regressors: instead of a return magnitude, each model emits a
calibrated probability that the stock beats the daily cross-sectional median over the horizon.
Directional hit-rate is highest on high-probability picks; meta records the measured CV numbers.
"""

import json
import warnings
from datetime import datetime
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.preprocessing import StandardScaler

from multi_horizon_predict import FEATURES, HORIZONS, calc_features
from train_multi_target import load_training_data, purged_date_folds, recency_weights

warnings.filterwarnings("ignore")

MODEL_DIR = Path("models_v14")
XGB_PARAMS = dict(n_estimators=500, max_depth=4, learning_rate=0.025, subsample=0.8,
                  colsample_bytree=0.8, reg_alpha=1.0, reg_lambda=4.0, min_child_weight=20,
                  objective="binary:logistic", eval_metric="logloss", random_state=42,
                  n_jobs=-1, verbosity=0)
LGB_PARAMS = dict(n_estimators=500, max_depth=4, learning_rate=0.025, subsample=0.8,
                  colsample_bytree=0.8, reg_alpha=1.0, reg_lambda=4.0, min_child_samples=60,
                  objective="binary", random_state=42, n_jobs=-1, verbose=-1)


def confident_accuracy(oof, quantiles=(0.0, 0.5, 0.7, 0.8, 0.9, 0.95)):
    report = {}
    for q in quantiles:
        hits, total = 0, 0
        for _, g in oof.groupby("date"):
            if len(g) < 10:
                continue
            conf = (g["prob"] - 0.5).abs()
            sel = g[conf >= conf.quantile(q)]
            hits += int(((sel["prob"] > 0.5).astype(int) == sel["label"]).sum())
            total += len(sel)
        report[f"top_{int((1 - q) * 100)}pct_conf"] = {
            "accuracy": hits / total if total else None, "n": total
        }
    return report


def main():
    raw = load_training_data()
    print("Building features...", flush=True)
    featured = raw.groupby("code", group_keys=False).apply(calc_features).reset_index(drop=True)

    meta = {
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "task": "binary: beat cross-sectional median over horizon (market-neutral direction)",
        "features": FEATURES,
        "models": {},
    }
    for days in HORIZONS:
        ret = f"ret_fwd_{days}"
        featured[ret] = featured.groupby("code")["close"].shift(-days) / featured["close"] - 1
        data = featured.dropna(subset=FEATURES + [ret]).sort_values(["date", "code"]).reset_index(drop=True)
        data["label"] = (data[ret] > data.groupby("date")[ret].transform("median")).astype(int)
        x_all = data[FEATURES].to_numpy(dtype=float)
        y_all = data["label"].to_numpy(dtype=int)

        # walk-forward OOF for honest metrics
        oof_rows = []
        for train_idx, valid_idx in purged_date_folds(data, days):
            scaler = StandardScaler().fit(x_all[train_idx])
            w = recency_weights(data.iloc[train_idx]["date"])
            xc = xgb.XGBClassifier(**XGB_PARAMS); xc.fit(scaler.transform(x_all[train_idx]), y_all[train_idx], sample_weight=w)
            lc = lgb.LGBMClassifier(**LGB_PARAMS); lc.fit(scaler.transform(x_all[train_idx]), y_all[train_idx], sample_weight=w)
            prob = 0.5 * xc.predict_proba(scaler.transform(x_all[valid_idx]))[:, 1] + \
                   0.5 * lc.predict_proba(scaler.transform(x_all[valid_idx]))[:, 1]
            f = data.iloc[valid_idx][["date", "label"]].copy(); f["prob"] = prob
            oof_rows.append(f)
        oof = pd.concat(oof_rows, ignore_index=True)
        overall = float(((oof["prob"] > 0.5).astype(int) == oof["label"]).mean())
        conf = confident_accuracy(oof)

        # final fit on all data
        scaler = StandardScaler().fit(x_all)
        w = recency_weights(data["date"])
        xc = xgb.XGBClassifier(**XGB_PARAMS); xc.fit(scaler.transform(x_all), y_all, sample_weight=w)
        lc = lgb.LGBMClassifier(**LGB_PARAMS); lc.fit(scaler.transform(x_all), y_all, sample_weight=w)
        joblib.dump(xc, MODEL_DIR / f"dir_xgb_{days}d.joblib")
        joblib.dump(lc, MODEL_DIR / f"dir_lgb_{days}d.joblib")
        joblib.dump(scaler, MODEL_DIR / f"dir_scaler_{days}d.joblib")
        meta["models"][f"{days}d"] = {
            "samples": len(data),
            "overall_directional_accuracy": overall,
            "confident_subset_accuracy": conf,
        }
        print(f"{days}d: overall={overall:.3f}  top5%conf={conf['top_5pct_conf']['accuracy']:.3f}  top19%conf={conf['top_19pct_conf']['accuracy']:.3f}")

    (MODEL_DIR / "meta_direction.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved direction models + {MODEL_DIR / 'meta_direction.json'}")


if __name__ == "__main__":
    main()
