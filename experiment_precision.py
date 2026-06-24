#!/usr/bin/env python3
"""How high can directional PRECISION go on the most selective, highest-conviction picks?

Walk-forward OOF for all 3 horizons, merged by (date, code). Measures directional precision as
selectivity tightens, and the effect of requiring cross-horizon agreement (5/10/20d same call).
Reports UP-call and DOWN-call precision separately (UP precision = usable buy signal).
"""

import json
import warnings

import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from sklearn.preprocessing import StandardScaler

from multi_horizon_predict import FEATURES, HORIZONS, calc_features
from train_multi_target import load_training_data, purged_date_folds, recency_weights

warnings.filterwarnings("ignore")

XGB = dict(n_estimators=500, max_depth=4, learning_rate=0.025, subsample=0.8, colsample_bytree=0.8,
           reg_alpha=1.0, reg_lambda=4.0, min_child_weight=20, objective="binary:logistic",
           eval_metric="logloss", random_state=42, n_jobs=-1, verbosity=0)
LGB = dict(n_estimators=500, max_depth=4, learning_rate=0.025, subsample=0.8, colsample_bytree=0.8,
           reg_alpha=1.0, reg_lambda=4.0, min_child_samples=60, objective="binary",
           random_state=42, n_jobs=-1, verbose=-1)


def oof_for_horizon(featured, days):
    ret = f"r{days}"
    featured[ret] = featured.groupby("code")["close"].shift(-days) / featured["close"] - 1
    data = featured.dropna(subset=FEATURES + [ret]).sort_values(["date", "code"]).reset_index(drop=True)
    data["label"] = (data[ret] > data.groupby("date")[ret].transform("median")).astype(int)
    x = data[FEATURES].to_numpy(dtype=float)
    y = data["label"].to_numpy(dtype=int)
    rows = []
    for tr, va in purged_date_folds(data, days):
        sc = StandardScaler().fit(x[tr])
        w = recency_weights(data.iloc[tr]["date"])
        xc = xgb.XGBClassifier(**XGB); xc.fit(sc.transform(x[tr]), y[tr], sample_weight=w)
        lc = lgb.LGBMClassifier(**LGB); lc.fit(sc.transform(x[tr]), y[tr], sample_weight=w)
        p = 0.5 * xc.predict_proba(sc.transform(x[va]))[:, 1] + 0.5 * lc.predict_proba(sc.transform(x[va]))[:, 1]
        f = data.iloc[va][["date", "code", "label"]].copy(); f[f"p{days}"] = p; f[f"y{days}"] = data.iloc[va]["label"].values
        rows.append(f[["date", "code", f"p{days}", f"y{days}"]])
    return pd.concat(rows, ignore_index=True)


def precision_curve(g, prob_col, label_col, fracs=(0.05, 0.02, 0.01, 0.005)):
    out = {}
    for fr in fracs:
        wins = tot = 0
        for _, day in g.groupby("date"):
            if len(day) < 20:
                continue
            conf = (day[prob_col] - 0.5).abs()
            sel = day[conf >= conf.quantile(1 - fr)]
            pred = (sel[prob_col] > 0.5).astype(int)
            wins += int((pred == sel[label_col]).sum()); tot += len(sel)
        out[f"top_{fr*100:g}pct"] = (wins / tot if tot else float("nan"), tot)
    return out


def main():
    raw = load_training_data()
    print("Building features...", flush=True)
    featured = raw.groupby("code", group_keys=False).apply(calc_features).reset_index(drop=True)

    merged = None
    for days in HORIZONS:
        o = oof_for_horizon(featured.copy(), days)
        merged = o if merged is None else merged.merge(o, on=["date", "code"], how="inner")
    # blended conviction = mean prob across horizons; agreement = all 3 same side of 0.5
    pcols = [f"p{d}" for d in HORIZONS]
    merged["p_blend"] = merged[pcols].mean(axis=1)
    merged["label"] = merged["y5"]  # evaluate against 5d beat-median (shortest, most actionable)
    merged["agree"] = ((merged[pcols] > 0.5).sum(axis=1).isin([0, 3]))

    print(f"\nMerged OOF rows: {len(merged):,}")
    print("\n[A] Single-horizon 5d classifier — precision vs selectivity:")
    for k, (acc, n) in precision_curve(merged, "p5", "label").items():
        print(f"    {k:>10}: {acc:.3f}  (n={n:,})")

    print("\n[B] Blended 3-horizon conviction — precision vs selectivity:")
    for k, (acc, n) in precision_curve(merged, "p_blend", "label").items():
        print(f"    {k:>10}: {acc:.3f}  (n={n:,})")

    print("\n[C] Blended + require 5/10/20d agreement — precision vs selectivity:")
    agreed = merged[merged["agree"]].copy()
    print(f"    (agreement subset = {len(agreed):,} / {len(merged):,} = {len(agreed)/len(merged):.1%})")
    for k, (acc, n) in precision_curve(agreed, "p_blend", "label").items():
        print(f"    {k:>10}: {acc:.3f}  (n={n:,})")

    # UP vs DOWN call precision on the agreement+blend top-1% picks
    print("\n[D] UP vs DOWN precision (agreement subset, top-1% conviction/day):")
    for side, mask in [("UP", agreed["p_blend"] > 0.5), ("DOWN", agreed["p_blend"] <= 0.5)]:
        sub = agreed[mask]
        wins = tot = 0
        for _, day in sub.groupby("date"):
            if len(day) < 5:
                continue
            conf = (day["p_blend"] - 0.5).abs()
            sel = day[conf >= conf.quantile(0.99)] if len(day) > 100 else day.nlargest(max(1, len(day)//20), "p_blend") if side == "UP" else day.nsmallest(max(1, len(day)//20), "p_blend")
            pred = (sel["p_blend"] > 0.5).astype(int)
            wins += int((pred == sel["label"]).sum()); tot += len(sel)
        print(f"    {side:>4}: {wins/tot if tot else float('nan'):.3f}  (n={tot:,})")

    summary = {
        "single_5d": {k: v[0] for k, v in precision_curve(merged, "p5", "label").items()},
        "blended": {k: v[0] for k, v in precision_curve(merged, "p_blend", "label").items()},
        "blended_agreement": {k: v[0] for k, v in precision_curve(agreed, "p_blend", "label").items()},
        "agreement_coverage": len(agreed) / len(merged),
    }
    with open("output/precision_curve.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("\nSaved: output/precision_curve.json")


if __name__ == "__main__":
    main()
