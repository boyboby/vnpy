#!/usr/bin/env python3
"""Predict future 5/10/20 trading-day returns for the current holdings."""

import json
from datetime import datetime
from pathlib import Path

from multi_horizon_predict import HOLDINGS, load_horizon_weights, load_models, pct, predict_one
from sentiment_overlay import load_sentiment_context

HOLDING_NAMES = {
    "300302": "同有科技",
    "688262": "国芯科技",
    "300975": "商络电子",
}


def main():
    models = load_models()
    weights = load_horizon_weights()
    sentiment_context = load_sentiment_context()
    results = [
        result
        for code in HOLDINGS
        if (result := predict_one(code, models, HOLDING_NAMES, weights, sentiment_context)) is not None
    ]
    results.sort(key=lambda item: item["composite_return"], reverse=True)

    output = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "objective": "future 5/10/20 trading-day model-selected absolute/excess return scores",
        "target_modes": {
            f"{days}d": models[days].get("target_mode", "absolute_return")
            for days in models
        },
        "horizon_weights": weights,
        "sentiment_parameters": {
            "source": "sentiment_scores.json",
            "generated_at": sentiment_context.get("generated_at"),
        },
        "holdings": results,
    }
    Path("output").mkdir(exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = Path("output") / f"holdings_prediction_{timestamp}.json"
    output_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Validation RankIC weights: {weights}")
    for item in results:
        pred = item["predictions"]
        print(
            f"{item['code']} {item['name']} date={item['date']} close={item['close']:.2f}: "
            f"5d {pct(pred['5d']['ensemble'])}, 10d {pct(pred['10d']['ensemble'])}, "
            f"20d {pct(pred['20d']['ensemble'])}, composite {pct(item['composite_return'])}"
        )
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
