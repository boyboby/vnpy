#!/usr/bin/env python3
"""Train momentum-regime models for high-momentum stocks (mom_20 >= THRESHOLD).

Unlike the pool model (cross-sectional excess return, all stocks), these models are trained
exclusively on windows where a stock is already in a strong upward run. The question answered
is "does momentum continue?" not "does this stock beat the cross-sectional median?"

For each horizon (5/10/20d), trains:
  - XGBoost + LightGBM regressor: expected absolute forward return
  - XGBoost + LightGBM classifier: P(forward return > 0), i.e. P(momentum continues)

CV metric that matters here: directional accuracy (is our P(up) > 50% → stock actually up?)
We report this on the momentum hold-out subset, stratified by confidence.

Saved to models_momentum/:
  xgb_{5,10,20}d.joblib        regressor
  lgb_{5,10,20}d.joblib        regressor
  scaler_{5,10,20}d.joblib     scaler for regressor
  dir_xgb_{5,10,20}d.joblib   P(up) classifier
  dir_lgb_{5,10,20}d.joblib   P(up) classifier
  dir_scaler_{5,10,20}d.joblib scaler for classifier
  meta_momentum.json
"""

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

from multi_horizon_predict import FEATURES, HORIZONS, calc_features
from train_multi_target import load_training_data, purged_date_folds, recency_weights

warnings.filterwarnings("ignore")

MODEL_DIR = Path("models_momentum")
MOMENTUM_THRESHOLD = 0.20   # 20%+ 20-day return = high-momentum regime

# Regressor: huber loss, robust to the fat tails in momentum stocks
REG_XGB = dict(
    n_estimators=500, max_depth=4, learning_rate=0.02,
    subsample=0.80, colsample_bytree=0.75,
    reg_alpha=0.5, reg_lambda=2.0, min_child_weight=8,
    objective="reg:pseudohubererror", random_state=42, n_jobs=-1, verbosity=0,
)
REG_LGB = dict(
    n_estimators=500, max_depth=4, learning_rate=0.02,
    subsample=0.80, colsample_bytree=0.75,
    reg_alpha=0.5, reg_lambda=2.0, min_child_samples=25,
    objective="huber", random_state=42, n_jobs=-1, verbose=-1,
)
# Classifier: P(absolute return > 0)
CLS_XGB = dict(
    n_estimators=400, max_depth=4, learning_rate=0.02,
    subsample=0.80, colsample_bytree=0.75,
    reg_alpha=1.0, reg_lambda=3.0, min_child_weight=10,
    objective="binary:logistic", eval_metric="logloss",
    random_state=42, n_jobs=-1, verbosity=0,
)
CLS_LGB = dict(
    n_estimators=400, max_depth=4, learning_rate=0.02,
    subsample=0.80, colsample_bytree=0.75,
    reg_alpha=1.0, reg_lambda=3.0, min_child_samples=30,
    objective="binary", random_state=42, n_jobs=-1, verbose=-1,
)


def rank_ic(frame, actual, predicted):
    scored = frame[["date"]].copy()
    scored["actual"] = actual
    scored["predicted"] = predicted
    values = []
    for _, g in scored.groupby("date"):
        if len(g) < 5:
            continue
        ic = spearmanr(g["actual"], g["predicted"]).statistic
        if np.isfinite(ic):
            values.append(ic)
    return float(np.mean(values)) if values else float("nan")


def directional_accuracy_by_confidence(oof_df, quantiles=(0.5, 0.7, 0.8, 0.9)):
    """Precision at each confidence threshold (|P(up) - 0.5| >= quantile of confidence distribution)."""
    oof_df = oof_df.copy()
    oof_df["confidence"] = (oof_df["prob"] - 0.5).abs()
    oof_df["pred_up"] = (oof_df["prob"] > 0.5).astype(int)
    oof_df["correct"] = (oof_df["pred_up"] == oof_df["label"]).astype(int)
    overall = float(oof_df["correct"].mean())
    report = {"overall": {"accuracy": overall, "n": len(oof_df)}}
    for q in quantiles:
        threshold = oof_df["confidence"].quantile(q)
        subset = oof_df[oof_df["confidence"] >= threshold]
        report[f"top_{int((1 - q) * 100)}pct_conf"] = {
            "accuracy": float(subset["correct"].mean()) if len(subset) else None,
            "n": len(subset),
        }
    return report


def main():
    started = time.time()
    MODEL_DIR.mkdir(exist_ok=True)

    # --- load and featurize full dataset (same as train_multi_target) ---
    raw = load_training_data()
    print("Building features on full dataset...", flush=True)
    full = raw.groupby("code", group_keys=False).apply(calc_features).reset_index(drop=True)

    # compute forward returns on the full dataset BEFORE filtering
    # (shift(-N) within each code group is well-defined on the full time series)
    for days in HORIZONS:
        full[f"fwd_{days}d"] = full.groupby("code")["close"].shift(-days) / full["close"] - 1

    # --- filter to high-momentum windows ---
    mask = (full["mom_20"] >= MOMENTUM_THRESHOLD) & full["mom_20"].notna()
    momentum = full[mask].copy().reset_index(drop=True)
    print(
        f"Momentum subset (mom_20 >= {MOMENTUM_THRESHOLD:.0%}): "
        f"{len(momentum):,} rows from {momentum['code'].nunique()} stocks "
        f"({len(momentum) / len(full):.1%} of full dataset)"
    )

    meta = {
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "momentum_threshold": MOMENTUM_THRESHOLD,
        "task": (
            "Predict absolute forward return (and P(>0)) for stocks already in a "
            "high-momentum regime. NOT cross-sectional ranking — answers 'does this "
            "stock keep going up?' rather than 'does it beat the market?'"
        ),
        "features": FEATURES,
        "training_rows": len(momentum),
        "training_stocks": int(momentum["code"].nunique()),
        "models": {},
    }

    for days in HORIZONS:
        fwd_col = f"fwd_{days}d"
        required = FEATURES + [fwd_col]
        data = (
            momentum.dropna(subset=required)
            .sort_values(["date", "code"])
            .reset_index(drop=True)
        )
        # label: 1 if absolute return > 0 (momentum continues)
        data["label"] = (data[fwd_col] > 0).astype(int)
        x_all = data[FEATURES].to_numpy(dtype=float)
        y_reg = data[fwd_col].to_numpy(dtype=float)
        y_cls = data["label"].to_numpy(dtype=int)
        pos_rate = float(y_cls.mean())

        print(f"\n--- {days}d horizon  ({len(data):,} rows, {pos_rate:.1%} positive) ---")

        # walk-forward OOF (use 3 folds — smaller dataset)
        oof_cls_rows = []
        reg_ic_folds = []
        for fold, (train_idx, valid_idx) in enumerate(purged_date_folds(data, days, splits=3), 1):
            w = recency_weights(data.iloc[train_idx]["date"])

            # regressor
            reg_scaler = StandardScaler().fit(x_all[train_idx])
            xr = xgb.XGBRegressor(**REG_XGB)
            lr = lgb.LGBMRegressor(**REG_LGB)
            xr.fit(reg_scaler.transform(x_all[train_idx]), y_reg[train_idx], sample_weight=w)
            lr.fit(reg_scaler.transform(x_all[train_idx]), y_reg[train_idx], sample_weight=w)
            reg_pred = 0.5 * xr.predict(reg_scaler.transform(x_all[valid_idx])) + \
                       0.5 * lr.predict(reg_scaler.transform(x_all[valid_idx]))
            ic = rank_ic(data.iloc[valid_idx], y_reg[valid_idx], reg_pred)
            reg_ic_folds.append(ic)

            # classifier
            cls_scaler = StandardScaler().fit(x_all[train_idx])
            xc = xgb.XGBClassifier(**CLS_XGB)
            lc = lgb.LGBMClassifier(**CLS_LGB)
            xc.fit(cls_scaler.transform(x_all[train_idx]), y_cls[train_idx], sample_weight=w)
            lc.fit(cls_scaler.transform(x_all[train_idx]), y_cls[train_idx], sample_weight=w)
            prob = 0.5 * xc.predict_proba(cls_scaler.transform(x_all[valid_idx]))[:, 1] + \
                   0.5 * lc.predict_proba(cls_scaler.transform(x_all[valid_idx]))[:, 1]
            fold_df = data.iloc[valid_idx][["date", "label"]].copy()
            fold_df["prob"] = prob
            oof_cls_rows.append(fold_df)
            print(f"  fold {fold}: RankIC={ic:+.4f}  dir={float((prob > 0.5).mean() == (y_cls[valid_idx] == 1).mean()):.3f}")

        oof_cls = pd.concat(oof_cls_rows, ignore_index=True)
        dir_report = directional_accuracy_by_confidence(oof_cls)
        mean_ic = float(np.nanmean(reg_ic_folds))
        print(
            f"  CV RankIC={mean_ic:+.4f}  "
            f"dir_overall={dir_report['overall']['accuracy']:.3f}  "
            f"top30%conf={dir_report.get('top_30pct_conf', {}).get('accuracy', float('nan')):.3f}  "
            f"top20%conf={dir_report.get('top_20pct_conf', {}).get('accuracy', float('nan')):.3f}"
        )

        # --- final fit on all momentum data ---
        w_all = recency_weights(data["date"])

        reg_scaler = StandardScaler().fit(x_all)
        xr = xgb.XGBRegressor(**REG_XGB)
        lr = lgb.LGBMRegressor(**REG_LGB)
        xr.fit(reg_scaler.transform(x_all), y_reg, sample_weight=w_all)
        lr.fit(reg_scaler.transform(x_all), y_reg, sample_weight=w_all)

        cls_scaler = StandardScaler().fit(x_all)
        xc = xgb.XGBClassifier(**CLS_XGB)
        lc = lgb.LGBMClassifier(**CLS_LGB)
        xc.fit(cls_scaler.transform(x_all), y_cls, sample_weight=w_all)
        lc.fit(cls_scaler.transform(x_all), y_cls, sample_weight=w_all)

        joblib.dump(xr, MODEL_DIR / f"xgb_{days}d.joblib")
        joblib.dump(lr, MODEL_DIR / f"lgb_{days}d.joblib")
        joblib.dump(reg_scaler, MODEL_DIR / f"scaler_{days}d.joblib")
        joblib.dump(xc, MODEL_DIR / f"dir_xgb_{days}d.joblib")
        joblib.dump(lc, MODEL_DIR / f"dir_lgb_{days}d.joblib")
        joblib.dump(cls_scaler, MODEL_DIR / f"dir_scaler_{days}d.joblib")

        meta["models"][f"{days}d"] = {
            "samples": len(data),
            "positive_rate": pos_rate,
            "mean_cv_rank_ic": mean_ic,
            "cv_rank_ic_by_fold": reg_ic_folds,
            "directional_accuracy": dir_report,
        }

    meta["elapsed_seconds"] = round(time.time() - started, 1)
    (MODEL_DIR / "meta_momentum.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\nDone in {meta['elapsed_seconds']}s  →  {MODEL_DIR}/")


if __name__ == "__main__":
    main()
