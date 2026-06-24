#!/usr/bin/env python3
"""Train and select robust 5/10/20-day stock-ranking regression models."""

import hashlib
import json
import shutil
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
from sklearn.metrics import mean_absolute_error
from sklearn.preprocessing import StandardScaler

from multi_horizon_predict import FEATURES, HORIZONS, calc_features, normalize_code, to_cache_code

warnings.filterwarnings("ignore")

MODEL_DIR = Path("models_v14")
CANDIDATES = {
    "baseline": {
        "xgb": dict(n_estimators=300, max_depth=6, learning_rate=0.03, subsample=0.75,
                    colsample_bytree=0.75, reg_alpha=0.5, reg_lambda=1.0, min_child_weight=5),
        "lgb": dict(n_estimators=300, max_depth=6, learning_rate=0.03, subsample=0.75,
                    colsample_bytree=0.75, reg_alpha=0.5, reg_lambda=1.0, min_child_samples=20),
    },
    "regularized": {
        "xgb": dict(n_estimators=450, max_depth=4, learning_rate=0.025, subsample=0.80,
                    colsample_bytree=0.75, reg_alpha=1.0, reg_lambda=4.0, min_child_weight=15),
        "lgb": dict(n_estimators=450, max_depth=4, learning_rate=0.025, subsample=0.80,
                    colsample_bytree=0.75, reg_alpha=1.0, reg_lambda=4.0, min_child_samples=60),
    },
    "shallow": {
        "xgb": dict(n_estimators=550, max_depth=3, learning_rate=0.02, subsample=0.85,
                    colsample_bytree=0.80, reg_alpha=1.5, reg_lambda=6.0, min_child_weight=25),
        "lgb": dict(n_estimators=550, max_depth=3, learning_rate=0.02, subsample=0.85,
                    colsample_bytree=0.80, reg_alpha=1.5, reg_lambda=6.0, min_child_samples=90),
    },
}


def load_training_data():
    with open("full_stock_pool.txt", encoding="utf-8") as f:
        stocks = sorted({normalize_code(line) for line in f if line.strip()})
    rows = []
    for index, code in enumerate(stocks, 1):
        for months in (12, 6):
            key = f"{to_cache_code(code)}_{months}m"
            path = Path("cache") / (hashlib.md5(key.encode()).hexdigest() + ".json")
            if not path.exists():
                continue
            try:
                frame = pd.DataFrame(json.loads(path.read_text())["data"])
                if len(frame) < 80:
                    continue
                frame["date"] = pd.to_datetime(frame["date"])
                frame["code"] = code
                rows.append(frame)
                break
            except Exception:
                continue
        if index % 250 == 0:
            print(f"  scanned {index}/{len(stocks)} stocks, loaded {len(rows)}", flush=True)
    if not rows:
        raise RuntimeError("No cached training data found")
    data = pd.concat(rows, ignore_index=True)
    for col in ("open", "high", "low", "close", "volume", "amount", "turn"):
        if col in data:
            data[col] = pd.to_numeric(data[col], errors="coerce")
    print(f"Loaded {data['code'].nunique()} stocks and {len(data):,} rows")
    return data.sort_values(["code", "date"]).reset_index(drop=True)


def purged_date_folds(data, horizon, splits=4):
    """Expanding date folds with a purge equal to the forward-return horizon."""
    dates = np.array(sorted(data["date"].unique()))
    block = max(1, len(dates) // (splits + 1))
    for fold in range(splits):
        valid_start = block * (fold + 1)
        valid_end = block * (fold + 2) if fold < splits - 1 else len(dates)
        train_end = max(0, valid_start - horizon)
        train_dates = set(dates[:train_end])
        valid_dates = set(dates[valid_start:valid_end])
        train_idx = np.flatnonzero(data["date"].isin(train_dates).to_numpy())
        valid_idx = np.flatnonzero(data["date"].isin(valid_dates).to_numpy())
        if len(train_idx) and len(valid_idx):
            yield train_idx, valid_idx


def rank_ic_by_date(frame, actual, predicted):
    scored = frame[["date"]].copy()
    scored["actual"] = actual
    scored["predicted"] = predicted
    values = []
    for _, group in scored.groupby("date"):
        if len(group) < 10:
            continue
        ic = spearmanr(group["actual"], group["predicted"]).statistic
        if np.isfinite(ic):
            values.append(ic)
    return float(np.mean(values)) if values else float("nan")


def top_decile_excess_by_date(frame, actual, predicted):
    scored = frame[["date"]].copy()
    scored["actual"] = actual
    scored["predicted"] = predicted
    values = []
    for _, group in scored.groupby("date"):
        if len(group) < 20:
            continue
        cutoff = group["predicted"].quantile(0.9)
        values.append(group.loc[group["predicted"] >= cutoff, "actual"].mean() - group["actual"].mean())
    return float(np.mean(values)) if values else float("nan")


def recency_weights(dates):
    age = (dates.max() - dates).dt.days.to_numpy(dtype=float)
    return np.exp(-np.log(2) * age / 180.0)


def make_models(config):
    xgb_model = xgb.XGBRegressor(
        **config["xgb"], objective="reg:pseudohubererror", random_state=42, n_jobs=-1, verbosity=0
    )
    lgb_model = lgb.LGBMRegressor(
        **config["lgb"], objective="huber", random_state=42, n_jobs=-1, verbose=-1
    )
    return xgb_model, lgb_model


def clipped_target(values):
    low, high = np.quantile(values, [0.01, 0.99])
    return np.clip(values, low, high), (float(low), float(high))


def summarize_metrics(metrics, horizon):
    rank_ics = np.array([item["daily_rank_ic"] for item in metrics], dtype=float)
    top_returns = np.array([item["top_decile_excess_return"] for item in metrics], dtype=float)
    mean_ic = float(np.nanmean(rank_ics))
    mean_top = float(np.nanmean(top_returns))
    positive_folds = int(np.sum(rank_ics > 0))
    robust_score = (
        mean_ic
        + mean_top / np.sqrt(horizon)
        + positive_folds * 0.0025
        - float(np.nanstd(rank_ics)) * 0.25
    )
    return {
        "cv": metrics,
        "mean_cv_daily_rank_ic": mean_ic,
        "std_cv_daily_rank_ic": float(np.nanstd(rank_ics)),
        "mean_top_decile_excess_return": mean_top,
        "positive_ic_folds": positive_folds,
        "robust_selection_score": robust_score,
    }


def evaluate_candidate(data, x_all, y_all, horizon, config):
    fold_predictions = []
    for fold, (train_idx, valid_idx) in enumerate(purged_date_folds(data, horizon), 1):
        scaler = StandardScaler().fit(x_all[train_idx])
        x_train = scaler.transform(x_all[train_idx])
        x_valid = scaler.transform(x_all[valid_idx])
        y_train, clip = clipped_target(y_all[train_idx])
        weights = recency_weights(data.iloc[train_idx]["date"])
        xgb_model, lgb_model = make_models(config)
        xgb_model.fit(x_train, y_train, sample_weight=weights, verbose=False)
        lgb_model.fit(x_train, y_train, sample_weight=weights)
        fold_predictions.append({
            "fold": fold,
            "train_end": str(data.iloc[train_idx]["date"].max().date()),
            "valid_start": str(data.iloc[valid_idx]["date"].min().date()),
            "valid_end": str(data.iloc[valid_idx]["date"].max().date()),
            "clip": clip,
            "frame": data.iloc[valid_idx],
            "actual": y_all[valid_idx],
            "xgb_prediction": xgb_model.predict(x_valid),
            "lgb_prediction": lgb_model.predict(x_valid),
        })

    blends = {}
    for xgb_weight in np.linspace(0, 1, 5):
        metrics = []
        for item in fold_predictions:
            prediction = (
                xgb_weight * item["xgb_prediction"]
                + (1 - xgb_weight) * item["lgb_prediction"]
            )
            metrics.append({
                "fold": item["fold"],
                "train_end": item["train_end"],
                "valid_start": item["valid_start"],
                "valid_end": item["valid_end"],
                "clip": item["clip"],
                "mae": float(mean_absolute_error(item["actual"], prediction)),
                "daily_rank_ic": rank_ic_by_date(item["frame"], item["actual"], prediction),
                "top_decile_excess_return": top_decile_excess_by_date(
                    item["frame"], item["actual"], prediction
                ),
            })
        blends[f"{xgb_weight:.2f}"] = summarize_metrics(metrics, horizon)
    selected_weight = max(blends, key=lambda weight: blends[weight]["robust_selection_score"])
    result = dict(blends[selected_weight])
    result["xgb_weight"] = float(selected_weight)
    result["blend_comparison"] = blends
    return result


def backup_current_models():
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup = MODEL_DIR / f"backup_multi_horizon_{stamp}"
    files = [
        *(MODEL_DIR / f"{kind}_{days}d.joblib" for days in HORIZONS for kind in ("xgb", "lgb", "scaler")),
        MODEL_DIR / "feature_cols_multi_horizon.joblib",
        MODEL_DIR / "meta_multi_horizon.json",
    ]
    existing = [path for path in files if path.exists()]
    if existing:
        backup.mkdir(parents=True, exist_ok=True)
        for path in existing:
            shutil.copy2(path, backup / path.name)
        print(f"Backed up incumbent models to {backup}")
    return str(backup) if existing else None


def main():
    started = time.time()
    MODEL_DIR.mkdir(exist_ok=True)
    raw = load_training_data()
    print("Building stationary technical features...", flush=True)
    featured = raw.groupby("code", group_keys=False).apply(calc_features).reset_index(drop=True)
    print(f"Feature matrix ready: {len(featured):,} rows x {len(FEATURES)} features", flush=True)
    metadata = {
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "objective": "rank stocks by future absolute return",
        "validation": "expanding walk-forward with horizon-length purge",
        "sample_weighting": "180-calendar-day half-life",
        "target_winsorization": "training-fold 1st/99th percentiles",
        "horizons": list(HORIZONS),
        "features": FEATURES,
        "candidates": list(CANDIDATES),
        "models": {},
    }
    trained = {}

    for days in HORIZONS:
        print(f"\nSelecting future {days}-trading-day return model")
        target = f"target_{days}d"
        forward = featured.groupby("code")["close"].shift(-days) / featured["close"] - 1
        # Cross-sectional excess return: demean per day to strip the market factor and train the
        # model on relative strength (ablation: mean CV RankIC 0.0545 -> 0.0683, 20d 0.026 -> 0.067).
        featured[target] = forward - forward.groupby(featured["date"]).transform("mean")
        data = featured.dropna(subset=FEATURES + [target]).sort_values(["date", "code"]).reset_index(drop=True)
        x_all = data[FEATURES].to_numpy(dtype=float)
        y_all = data[target].to_numpy(dtype=float)
        candidate_results = {}
        for name, config in CANDIDATES.items():
            candidate_results[name] = evaluate_candidate(data, x_all, y_all, days, config)
            result = candidate_results[name]
            print(
                f"  {name:<11} RankIC={result['mean_cv_daily_rank_ic']:+.4f}, "
                f"top-decile excess={result['mean_top_decile_excess_return']:+.4f}, "
                f"positive folds={result['positive_ic_folds']}/4, "
                f"xgb weight={result['xgb_weight']:.2f}"
            )

        selected = max(
            candidate_results,
            key=lambda name: candidate_results[name]["robust_selection_score"],
        )
        print(f"  selected: {selected}")
        scaler = StandardScaler().fit(x_all)
        x_scaled = scaler.transform(x_all)
        y_train, final_clip = clipped_target(y_all)
        weights = recency_weights(data["date"])
        xgb_model, lgb_model = make_models(CANDIDATES[selected])
        xgb_model.fit(x_scaled, y_train, sample_weight=weights, verbose=False)
        lgb_model.fit(x_scaled, y_train, sample_weight=weights)
        trained[days] = (xgb_model, lgb_model, scaler)
        selected_result = candidate_results[selected]
        metadata["models"][f"{days}d"] = {
            "selected_candidate": selected,
            "target_mode": "cross_sectional_excess",
            "xgb_weight": selected_result["xgb_weight"],
            "samples": len(data),
            "stocks": int(data["code"].nunique()),
            "target_mean": float(y_all.mean()),
            "target_std": float(y_all.std()),
            "final_clip": final_clip,
            "cv": selected_result["cv"],
            "mean_cv_mae": float(np.nanmean([x["mae"] for x in selected_result["cv"]])),
            "mean_cv_daily_rank_ic": selected_result["mean_cv_daily_rank_ic"],
            "std_cv_daily_rank_ic": selected_result["std_cv_daily_rank_ic"],
            "mean_top_decile_excess_return": selected_result["mean_top_decile_excess_return"],
            "positive_ic_folds": selected_result["positive_ic_folds"],
            "robust_selection_score": selected_result["robust_selection_score"],
            "candidate_comparison": candidate_results,
        }

    metadata["incumbent_backup"] = backup_current_models()
    for days, (xgb_model, lgb_model, scaler) in trained.items():
        joblib.dump(xgb_model, MODEL_DIR / f"xgb_{days}d.joblib")
        joblib.dump(lgb_model, MODEL_DIR / f"lgb_{days}d.joblib")
        joblib.dump(scaler, MODEL_DIR / f"scaler_{days}d.joblib")
    joblib.dump(FEATURES, MODEL_DIR / "feature_cols_multi_horizon.joblib")
    (MODEL_DIR / "meta_multi_horizon.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\nTraining complete in {time.time() - started:.1f}s")


if __name__ == "__main__":
    main()
