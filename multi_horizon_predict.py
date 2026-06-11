#!/usr/bin/env python3
"""Predict future 5/10/20-trading-day returns for the full growth-market pool."""

import argparse
import hashlib
import json
import os
import time
import warnings
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sentiment_overlay import apply_sentiment, load_sentiment_context, sentiment_for

warnings.filterwarnings("ignore")

HORIZONS = (5, 10, 20)
HOLDINGS = ("688549", "688783", "920971")
MODEL_DIR = Path("models_v14")
CACHE_DIR = Path("cache")
BSE_CACHE_DIR = CACHE_DIR / "bse"

FEATURES = [
    "ret_1d", "ret_5d", "ret_10d", "ret_20d",
    "ma_ratio_5", "ma_ratio_10", "ma_ratio_20", "ma_ratio_30",
    "vol_5d", "vol_10d", "vol_20d",
    "rsi_6", "rsi_14",
    "macd", "macd_signal", "macd_hist",
    "bb_position", "bb_width",
    "vol_ma_5", "vol_ma_20",
    "mom_5", "mom_10", "mom_20",
    "hl_ratio", "hl_ma5", "accel_5", "turn_ratio", "turn_ma20",
    "gap", "close_position", "atr_14", "volume_cv_20",
    "return_skew_20", "return_kurt_20", "amount_ratio_20",
]


def normalize_code(code):
    return str(code).strip().split("\t")[0].replace("sh.", "").replace("sz.", "")


def market_name(code):
    if code.startswith("30"):
        return "创业板"
    if code.startswith("688"):
        return "科创板"
    return "北交所"


def to_cache_code(code):
    if code.startswith("30"):
        return f"sz.{code}"
    return f"sh.{code}"


def is_target_market(code):
    return code.startswith(("30", "688", "8", "92"))


def refresh_stock_pool():
    """Refresh ChiNext/STAR/BSE pool and remove ST stocks using live names."""
    try:
        import akshare as ak

        print("Refreshing stock pool from live A-share list...")
        spot = ak.stock_zh_a_spot_em()
        pool = []
        for _, row in spot.iterrows():
            code = normalize_code(row["代码"])
            name = str(row.get("名称", "")).strip()
            if is_target_market(code) and "ST" not in name.upper():
                pool.append((code, name))
        if pool:
            pool.sort()
            with open("full_stock_pool.txt", "w", encoding="utf-8") as f:
                for code, _ in pool:
                    f.write(f"{to_cache_code(code)}\n")
            with open("stock_pool_names.json", "w", encoding="utf-8") as f:
                json.dump(dict(pool), f, ensure_ascii=False, indent=2)
            print(f"Stock pool refreshed: {len(pool)} stocks")
            return [code for code, _ in pool], dict(pool)
    except Exception as exc:
        print(f"Live pool refresh failed, using local pool: {exc}")

    names = {}
    names_path = Path("stock_pool_names.json")
    if names_path.exists():
        names = json.loads(names_path.read_text(encoding="utf-8"))
    with open("full_stock_pool.txt", encoding="utf-8") as f:
        codes = sorted({
            normalize_code(line) for line in f
            if line.strip() and is_target_market(normalize_code(line)) and "ST" not in line.upper()
        })
    return codes, names


def maintain_holdings():
    with open("holdings.txt", "w", encoding="utf-8") as f:
        for code in HOLDINGS:
            f.write(f"{to_cache_code(code)}\n")


def calc_features(df):
    df = df.copy().sort_values("date")
    for col in ("open", "high", "low", "close", "volume", "turn"):
        if col in df:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    c = df["close"]
    df["ret_1d"] = c.pct_change()
    df["ret_5d"] = c.pct_change(5)
    df["ret_10d"] = c.pct_change(10)
    df["ret_20d"] = c.pct_change(20)
    for period in (5, 10, 20, 30):
        df[f"ma_ratio_{period}"] = c / (c.rolling(period).mean() + 1e-10)
    df["vol_5d"] = df["ret_1d"].rolling(5).std()
    df["vol_10d"] = df["ret_1d"].rolling(10).std()
    df["vol_20d"] = df["ret_1d"].rolling(20).std()
    for period in (6, 14):
        delta = c.diff()
        gain = delta.clip(lower=0).rolling(period).mean()
        loss = (-delta.clip(upper=0)).rolling(period).mean()
        df[f"rsi_{period}"] = 100 - 100 / (1 + gain / (loss + 1e-10))
    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    df["macd"] = (ema12 - ema26) / (c + 1e-10)
    df["macd_signal"] = df["macd"].ewm(span=9, adjust=False).mean()
    df["macd_hist"] = df["macd"] - df["macd_signal"]
    bb_mid = c.rolling(20).mean()
    bb_std = c.rolling(20).std()
    df["bb_position"] = (c - bb_mid) / (2 * bb_std + 1e-10)
    df["bb_width"] = 2 * bb_std / (bb_mid + 1e-10)
    df["vol_ma_5"] = df["volume"] / (df["volume"].rolling(5).mean() + 1)
    df["vol_ma_20"] = df["volume"] / (df["volume"].rolling(20).mean() + 1)
    df["mom_5"] = c / c.shift(5) - 1
    df["mom_10"] = c / c.shift(10) - 1
    df["mom_20"] = c / c.shift(20) - 1
    df["hl_ratio"] = (df["high"] - df["low"]) / (c + 1e-10)
    df["hl_ma5"] = df["hl_ratio"].rolling(5).mean()
    df["accel_5"] = df["ret_5d"] - df["ret_5d"].shift(5)
    previous_close = c.shift(1)
    df["gap"] = df["open"] / (previous_close + 1e-10) - 1
    df["close_position"] = (c - df["low"]) / (df["high"] - df["low"] + 1e-10)
    true_range = pd.concat([
        df["high"] - df["low"],
        (df["high"] - previous_close).abs(),
        (df["low"] - previous_close).abs(),
    ], axis=1).max(axis=1)
    df["atr_14"] = true_range.rolling(14).mean() / (c + 1e-10)
    df["volume_cv_20"] = df["volume"].rolling(20).std() / (df["volume"].rolling(20).mean() + 1)
    df["return_skew_20"] = df["ret_1d"].rolling(20).skew()
    df["return_kurt_20"] = df["ret_1d"].rolling(20).kurt()
    if "amount" in df and df["amount"].notna().any():
        amount = pd.to_numeric(df["amount"], errors="coerce")
        df["amount_ratio_20"] = amount / (amount.rolling(20).mean() + 1)
    else:
        df["amount_ratio_20"] = df["vol_ma_20"]
    if "turn" in df and df["turn"].notna().any():
        df["turn_ratio"] = df["turn"] / (df["turn"].rolling(5).mean() + 1e-10)
        df["turn_ma20"] = df["turn"] / (df["turn"].rolling(20).mean() + 1e-10)
    else:
        df["turn_ratio"] = df["vol_ma_20"]
        df["turn_ma20"] = df["vol_ma_20"]
    return df


def load_standard_cache(code):
    for months in (12, 6):
        key = f"{to_cache_code(code)}_{months}m"
        path = CACHE_DIR / (hashlib.md5(key.encode()).hexdigest() + ".json")
        if not path.exists():
            continue
        try:
            payload = json.loads(path.read_text())
            df = pd.DataFrame(payload["data"])
            df["date"] = pd.to_datetime(df["date"])
            if len(df) >= 40:
                return df
        except Exception:
            continue
    return None


def load_bse_cache(code):
    path = BSE_CACHE_DIR / f"{code}.json"
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text())
        df = pd.DataFrame(payload["data"] if isinstance(payload, dict) and "data" in payload else payload)
        df = df.rename(columns={
            "日期": "date", "开盘": "open", "收盘": "close", "最高": "high",
            "最低": "low", "成交量": "volume", "换手率": "turn",
        })
        df["date"] = pd.to_datetime(df["date"])
        return df
    except Exception:
        return None


def load_history(code):
    if code.startswith(("8", "92")):
        bse_data = load_bse_cache(code)
        return bse_data if bse_data is not None else load_standard_cache(code)
    return load_standard_cache(code)


def load_models():
    models = {}
    meta_path = MODEL_DIR / "meta_multi_horizon.json"
    metadata = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    for days in HORIZONS:
        model_meta = metadata.get("models", {}).get(f"{days}d", {})
        models[days] = {
            "xgb": joblib.load(MODEL_DIR / f"xgb_{days}d.joblib"),
            "lgb": joblib.load(MODEL_DIR / f"lgb_{days}d.joblib"),
            "scaler": joblib.load(MODEL_DIR / f"scaler_{days}d.joblib"),
            "xgb_weight": float(model_meta.get("xgb_weight", 0.5)),
            "target_mode": model_meta.get("target_mode", "absolute_return"),
        }
    return models


def load_horizon_weights():
    default = {5: 0.25, 10: 0.35, 20: 0.40}
    meta_path = MODEL_DIR / "meta_multi_horizon.json"
    if not meta_path.exists():
        return default
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    positive_ic = {
        days: max(0.0, metadata["models"][f"{days}d"]["mean_cv_daily_rank_ic"])
        for days in HORIZONS
    }
    total = sum(positive_ic.values())
    return {days: positive_ic[days] / total for days in HORIZONS} if total > 0 else default


def predict_one(code, models, names, horizon_weights, sentiment_context=None, sector=None):
    df = load_history(code)
    if df is None or len(df) < 40:
        return None
    df = calc_features(df)
    latest = df.iloc[-1]
    values = latest[FEATURES].to_numpy(dtype=float).reshape(1, -1)
    if not np.isfinite(values).all():
        return None
    predictions = {}
    sentiment = sentiment_for(code, sentiment_context or load_sentiment_context(), sector)
    for days, model in models.items():
        scaled = model["scaler"].transform(values)
        xgb_pred = float(model["xgb"].predict(scaled)[0])
        lgb_pred = float(model["lgb"].predict(scaled)[0])
        xgb_weight = model.get("xgb_weight", 0.5)
        raw_ensemble = xgb_weight * xgb_pred + (1 - xgb_weight) * lgb_pred
        adjusted_ensemble, sentiment_adjustment = apply_sentiment(raw_ensemble, days, sentiment)
        predictions[f"{days}d"] = {
            "xgb": xgb_pred,
            "lgb": lgb_pred,
            "xgb_weight": xgb_weight,
            "target_mode": model.get("target_mode", "absolute_return"),
            "raw_ensemble": raw_ensemble,
            "sentiment_adjustment": sentiment_adjustment,
            "ensemble": adjusted_ensemble,
        }
    composite = sum(
        predictions[f"{days}d"]["ensemble"] * horizon_weights[days]
        for days in HORIZONS
    )
    return {
        "code": code,
        "name": names.get(code, ""),
        "market": market_name(code),
        "date": str(pd.Timestamp(latest["date"]).date()),
        "close": float(latest["close"]),
        "predictions": predictions,
        "sentiment": sentiment,
        "composite_return": composite,
        "rsi_14": float(latest["rsi_14"]),
    }


def pct(value):
    return f"{value * 100:+.2f}%"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-refresh-pool", action="store_true")
    parser.add_argument("--limit", type=int, default=0, help="Limit pool size for smoke tests")
    args = parser.parse_args()

    started = time.time()
    maintain_holdings()
    if args.no_refresh_pool:
        names_path = Path("stock_pool_names.json")
        names = json.loads(names_path.read_text(encoding="utf-8")) if names_path.exists() else {}
        with open("full_stock_pool.txt", encoding="utf-8") as f:
            codes = sorted({normalize_code(line) for line in f if line.strip() and is_target_market(normalize_code(line))})
    else:
        codes, names = refresh_stock_pool()
    if args.limit:
        codes = codes[:args.limit]

    Path("predict_stock_pool.txt").write_text("\n".join(codes) + "\n", encoding="utf-8")
    models = load_models()
    horizon_weights = load_horizon_weights()
    sentiment_context = load_sentiment_context()
    print(f"Predicting {len(codes)} pool stocks and {len(HOLDINGS)} holdings...")
    print(f"Validation RankIC weights: {horizon_weights}")

    results = []
    for index, code in enumerate(codes, 1):
        result = predict_one(code, models, names, horizon_weights, sentiment_context)
        if result:
            results.append(result)
        if index % 250 == 0:
            print(f"  {index}/{len(codes)} processed, {len(results)} predicted")
    results.sort(key=lambda item: item["composite_return"], reverse=True)

    holdings_results = []
    for code in HOLDINGS:
        result = predict_one(code, models, names, horizon_weights, sentiment_context)
        if result:
            holdings_results.append(result)
    holdings_results.sort(key=lambda item: item["composite_return"], reverse=True)

    output = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "objective": "future 5/10/20 trading-day model-selected absolute/excess return scores",
        "target_modes": {
            f"{days}d": models[days].get("target_mode", "absolute_return")
            for days in HORIZONS
        },
        "pool_definition": "ChiNext + STAR Market + Beijing Stock Exchange, excluding ST",
        "pool_size": len(codes),
        "predicted_count": len(results),
        "horizon_weights": horizon_weights,
        "sentiment_parameters": {
            "source": "sentiment_scores.json",
            "generated_at": sentiment_context.get("generated_at"),
        },
        "holdings": holdings_results,
        "ranked_pool": results,
    }
    Path("output").mkdir(exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = Path("output") / f"multi_horizon_prediction_{timestamp}.json"
    output_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\nTOP 20 by weighted 5/10/20-day expected return")
    for rank, item in enumerate(results[:20], 1):
        pred = item["predictions"]
        print(
            f"{rank:2d}. [{item['market']}] {item['code']} {item['name']:<8} "
            f"5d {pct(pred['5d']['ensemble'])} 10d {pct(pred['10d']['ensemble'])} "
            f"20d {pct(pred['20d']['ensemble'])} composite {pct(item['composite_return'])}"
        )

    print("\nHoldings")
    for item in holdings_results:
        pred = item["predictions"]
        print(
            f"{item['code']} {item['name']}: 5d {pct(pred['5d']['ensemble'])}, "
            f"10d {pct(pred['10d']['ensemble'])}, 20d {pct(pred['20d']['ensemble'])}, "
            f"composite {pct(item['composite_return'])}"
        )
    print(f"\nSaved: {output_path} ({time.time() - started:.1f}s)")


if __name__ == "__main__":
    main()
