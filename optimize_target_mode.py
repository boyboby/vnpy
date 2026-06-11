#!/usr/bin/env python3
"""Select absolute-return or cross-sectional-excess targets on an untouched holdout."""

import json
import shutil
import time
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from multi_horizon_predict import FEATURES, HORIZONS, calc_features
from train_multi_target import (
    CANDIDATES,
    MODEL_DIR,
    clipped_target,
    load_training_data,
    make_models,
    rank_ic_by_date,
    recency_weights,
    top_decile_excess_by_date,
)

TARGET_MODES = ("absolute_return", "cross_sectional_excess")
HOLDOUT_FRACTION = 0.20


def target_values(data, mode):
    absolute = data["absolute_target"].to_numpy(dtype=float)
    if mode == "absolute_return":
        return absolute
    daily_median = data.groupby("date")["absolute_target"].transform("median").to_numpy(dtype=float)
    return absolute - daily_median


def evaluate(frame, actual, prediction):
    metrics = {
        "daily_rank_ic": rank_ic_by_date(frame, actual, prediction),
        "top_decile_excess_return": top_decile_excess_by_date(frame, actual, prediction),
    }
    metrics["holdout_selection_score"] = (
        metrics["daily_rank_ic"]
        + metrics["top_decile_excess_return"] / np.sqrt(frame["date"].nunique())
    )
    return metrics


def train_pair(x_train, y_train, dates, config):
    scaler = StandardScaler().fit(x_train)
    scaled = scaler.transform(x_train)
    clipped, clip = clipped_target(y_train)
    weights = recency_weights(dates)
    xgb_model, lgb_model = make_models(config)
    xgb_model.fit(scaled, clipped, sample_weight=weights, verbose=False)
    lgb_model.fit(scaled, clipped, sample_weight=weights)
    return xgb_model, lgb_model, scaler, clip


def backup_current_models():
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup = MODEL_DIR / f"backup_target_mode_{stamp}"
    backup.mkdir(parents=True, exist_ok=True)
    for days in HORIZONS:
        for kind in ("xgb", "lgb", "scaler"):
            source = MODEL_DIR / f"{kind}_{days}d.joblib"
            shutil.copy2(source, backup / source.name)
    for name in ("feature_cols_multi_horizon.joblib", "meta_multi_horizon.json"):
        shutil.copy2(MODEL_DIR / name, backup / name)
    return str(backup)


def main():
    started = time.time()
    raw = load_training_data()
    print("Building features for untouched-holdout target experiment...", flush=True)
    featured = raw.groupby("code", group_keys=False).apply(calc_features).reset_index(drop=True)
    metadata_path = MODEL_DIR / "meta_multi_horizon.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    selected_models = {}

    for days in HORIZONS:
        print(f"\nEvaluating target modes for {days}d", flush=True)
        frame = featured.copy()
        frame["absolute_target"] = frame.groupby("code")["close"].shift(-days) / frame["close"] - 1
        data = frame.dropna(subset=FEATURES + ["absolute_target"]).sort_values(["date", "code"]).reset_index(drop=True)
        dates = np.array(sorted(data["date"].unique()))
        holdout_start_index = int(len(dates) * (1 - HOLDOUT_FRACTION))
        holdout_start = dates[holdout_start_index]
        train_end_index = max(0, holdout_start_index - days)
        train_dates = set(dates[:train_end_index])
        holdout_dates = set(dates[holdout_start_index:])
        train_mask = data["date"].isin(train_dates).to_numpy()
        holdout_mask = data["date"].isin(holdout_dates).to_numpy()
        x_all = data[FEATURES].to_numpy(dtype=float)
        actual_holdout = data.loc[holdout_mask, "absolute_target"].to_numpy(dtype=float)
        config_name = metadata["models"][f"{days}d"]["selected_candidate"]
        config = CANDIDATES[config_name]
        xgb_weight = float(metadata["models"][f"{days}d"].get("xgb_weight", 0.5))
        results = {}

        for mode in TARGET_MODES:
            y_all = target_values(data, mode)
            xgb_model, lgb_model, scaler, clip = train_pair(
                x_all[train_mask], y_all[train_mask], data.loc[train_mask, "date"], config
            )
            scaled_holdout = scaler.transform(x_all[holdout_mask])
            prediction = (
                xgb_weight * xgb_model.predict(scaled_holdout)
                + (1 - xgb_weight) * lgb_model.predict(scaled_holdout)
            )
            metrics = evaluate(data.loc[holdout_mask], actual_holdout, prediction)
            metrics.update({
                "clip": clip,
                "train_end": str(pd.Timestamp(dates[train_end_index - 1]).date()),
                "holdout_start": str(pd.Timestamp(holdout_start).date()),
                "holdout_end": str(pd.Timestamp(dates[-1]).date()),
            })
            results[mode] = metrics
            print(
                f"  {mode:<24} holdout RankIC={metrics['daily_rank_ic']:+.4f}, "
                f"top-decile excess={metrics['top_decile_excess_return']:+.4f}"
            )

        selected_mode = max(
            TARGET_MODES,
            key=lambda mode: results[mode]["holdout_selection_score"],
        )
        print(f"  selected target: {selected_mode}")
        y_final = target_values(data, selected_mode)
        xgb_model, lgb_model, scaler, clip = train_pair(x_all, y_final, data["date"], config)
        selected_models[days] = (xgb_model, lgb_model, scaler)
        model_meta = metadata["models"][f"{days}d"]
        model_meta["target_mode"] = selected_mode
        model_meta["target_mode_holdout"] = results
        model_meta["target_mode_selected_at"] = datetime.now().isoformat(timespec="seconds")
        model_meta["final_clip"] = clip

    metadata["target_mode_validation"] = "untouched final 20% dates with horizon-length purge"
    metadata["target_mode_backup"] = backup_current_models()
    metadata["objective"] = "rank stocks by future return; target mode selected on untouched holdout"
    for days, (xgb_model, lgb_model, scaler) in selected_models.items():
        joblib.dump(xgb_model, MODEL_DIR / f"xgb_{days}d.joblib")
        joblib.dump(lgb_model, MODEL_DIR / f"lgb_{days}d.joblib")
        joblib.dump(scaler, MODEL_DIR / f"scaler_{days}d.joblib")
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nTarget-mode optimization complete in {time.time() - started:.1f}s")


if __name__ == "__main__":
    main()
