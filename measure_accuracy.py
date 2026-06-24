#!/usr/bin/env python3
"""Measure directional / selective accuracy of the multi-horizon models via walk-forward CV.

Defines several honest "accuracy" notions and reports how each behaves as a function of
selectivity (only acting on the most confident predictions), so we can see what 80% requires.
"""

import json
import warnings

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from multi_horizon_predict import FEATURES, HORIZONS
from train_multi_target import (
    CANDIDATES,
    clipped_target,
    load_training_data,
    make_models,
    purged_date_folds,
    recency_weights,
)
from multi_horizon_predict import calc_features

warnings.filterwarnings("ignore")


def collect_oof(data, x_all, y_all, horizon, config):
    """Out-of-fold predictions + realized returns across purged walk-forward folds."""
    rows = []
    for train_idx, valid_idx in purged_date_folds(data, horizon):
        scaler = StandardScaler().fit(x_all[train_idx])
        x_train = scaler.transform(x_all[train_idx])
        x_valid = scaler.transform(x_all[valid_idx])
        y_train, _ = clipped_target(y_all[train_idx])
        weights = recency_weights(data.iloc[train_idx]["date"])
        xgb_model, lgb_model = make_models(config)
        xgb_model.fit(x_train, y_train, sample_weight=weights, verbose=False)
        lgb_model.fit(x_train, y_train, sample_weight=weights)
        pred = 0.5 * xgb_model.predict(x_valid) + 0.5 * lgb_model.predict(x_valid)
        frame = data.iloc[valid_idx][["date"]].copy()
        frame["pred"] = pred
        frame["actual"] = y_all[valid_idx]
        rows.append(frame)
    return pd.concat(rows, ignore_index=True)


def cross_sectional_median_label(oof):
    """Binary: did the stock beat the cross-sectional median that day? (market-neutral)"""
    oof = oof.copy()
    oof["actual_med"] = oof.groupby("date")["actual"].transform("median")
    oof["pred_med"] = oof.groupby("date")["pred"].transform("median")
    oof["actual_up"] = (oof["actual"] > oof["actual_med"]).astype(int)
    oof["pred_up"] = (oof["pred"] > oof["pred_med"]).astype(int)
    return oof


def selective_accuracy(oof, label_col, score_col, quantiles=(0.0, 0.5, 0.7, 0.8, 0.9, 0.95)):
    """For each daily top/bottom-X% by |score|, fraction where predicted direction matches realized."""
    report = {}
    for q in quantiles:
        hits, total = 0, 0
        for _, g in oof.groupby("date"):
            if len(g) < 10:
                continue
            cut = g[score_col].abs().quantile(q)
            sel = g[g[score_col].abs() >= cut]
            pred_sign = np.sign(sel["pred"])
            actual_sign = np.sign(sel[label_col])
            hits += int((pred_sign == actual_sign).sum())
            total += len(sel)
        report[f"top_{int((1-q)*100)}pct"] = (hits / total if total else float("nan"), total)
    return report


def topk_precision(oof, k_frac=(0.05, 0.10, 0.20)):
    """Precision: among each day's highest-predicted k%, fraction with positive realized return."""
    report = {}
    for k in k_frac:
        wins, total = 0, 0
        for _, g in oof.groupby("date"):
            if len(g) < 20:
                continue
            n = max(1, int(len(g) * k))
            top = g.nlargest(n, "pred")
            wins += int((top["actual"] > 0).sum())
            total += len(top)
        report[f"top_{int(k*100)}pct_positive"] = (wins / total if total else float("nan"), total)
    return report


def main():
    raw = load_training_data()
    print("Building features...", flush=True)
    featured = raw.groupby("code", group_keys=False).apply(calc_features).reset_index(drop=True)

    summary = {}
    for days in HORIZONS:
        target = f"target_{days}d"
        featured[target] = featured.groupby("code")["close"].shift(-days) / featured["close"] - 1
        data = featured.dropna(subset=FEATURES + [target]).sort_values(["date", "code"]).reset_index(drop=True)
        x_all = data[FEATURES].to_numpy(dtype=float)
        y_all = data[target].to_numpy(dtype=float)
        config = CANDIDATES["shallow"]
        oof = collect_oof(data, x_all, y_all, days, config)
        oof = cross_sectional_median_label(oof)

        raw_dir = float((np.sign(oof["pred"]) == np.sign(oof["actual"])).mean())
        market_neutral = selective_accuracy(oof, "actual", "pred")
        beat_median = float((oof["pred_up"] == oof["actual_up"]).mean())
        topk = topk_precision(oof)

        summary[f"{days}d"] = {
            "raw_directional_accuracy": raw_dir,
            "beat_median_accuracy": beat_median,
            "selective_directional_accuracy": {k: v[0] for k, v in market_neutral.items()},
            "topk_positive_precision": {k: v[0] for k, v in topk.items()},
        }
        print(f"\n=== {days}d horizon (n={len(oof):,}) ===")
        print(f"  raw directional accuracy (sign of return): {raw_dir:.3f}")
        print(f"  beat-cross-sectional-median accuracy:      {beat_median:.3f}")
        print("  selective directional accuracy (|pred| top X% each day):")
        for k, (acc, n) in market_neutral.items():
            print(f"    {k:>10}: {acc:.3f}  (n={n:,})")
        print("  top-K precision (positive realized return):")
        for k, (acc, n) in topk.items():
            print(f"    {k:>20}: {acc:.3f}  (n={n:,})")

    with open("output/accuracy_baseline.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("\nSaved: output/accuracy_baseline.json")


if __name__ == "__main__":
    main()
