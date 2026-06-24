#!/usr/bin/env python3
"""Predict 5/10/20-trading-day returns for Eastmoney HBM concept BK1152."""

import json
from datetime import datetime
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

from multi_horizon_predict import (
    load_direction_models,
    load_horizon_weights,
    load_models,
    load_momentum_models,
    market_name,
    pct,
    predict_one,
)
from sentiment_overlay import load_sentiment_context

CONCEPT_FILE = Path("concept_高带宽内存.txt")
NAMES_FILE = Path("concept_高带宽内存_names.json")
OUTPUT_DIR = Path("output")
EASTMONEY_URL = "https://push2.eastmoney.com/api/qt/clist/get"
UT = "bd1d9ddb04089700cf9c27f6f7426281"


def fetch_hbm_members():
    params = {
        "pn": 1,
        "pz": 200,
        "po": 1,
        "np": 1,
        "ut": UT,
        "fltt": 2,
        "invt": 2,
        "fid": "f3",
        "fs": "b:BK1152+f:!50",
        "fields": "f12,f14",
    }
    try:
        with urlopen(f"{EASTMONEY_URL}?{urlencode(params)}", timeout=30) as response:
            payload = json.loads(response.read().decode("utf-8"))
        members = {
            str(item["f12"]): str(item["f14"])
            for item in payload["data"]["diff"]
            if "ST" not in str(item["f14"]).upper()
        }
        CONCEPT_FILE.write_text("\n".join(sorted(members)) + "\n", encoding="utf-8")
        NAMES_FILE.write_text(json.dumps(members, ensure_ascii=False, indent=2), encoding="utf-8")
        return members, "live Eastmoney BK1152"
    except Exception as exc:
        if NAMES_FILE.exists():
            return json.loads(NAMES_FILE.read_text(encoding="utf-8")), f"local fallback ({exc})"
        codes = [line.strip() for line in CONCEPT_FILE.read_text(encoding="utf-8").splitlines() if line.strip()]
        return {code: "" for code in codes}, f"local fallback ({exc})"


def main():
    members, source = fetch_hbm_members()
    target_members = {
        code: name
        for code, name in members.items()
        if code.startswith(("30", "688", "8", "92"))
    }
    models = load_models()
    direction_models = load_direction_models()
    momentum_models = load_momentum_models()
    weights = load_horizon_weights()
    sentiment_context = load_sentiment_context()
    results = []
    for code, name in target_members.items():
        result = predict_one(
            code, models, target_members, weights, sentiment_context, sector="高带宽内存(HBM)",
            direction_models=direction_models, momentum_models=momentum_models,
        )
        if result:
            results.append(result)
    results.sort(key=lambda item: item["composite_return"], reverse=True)

    output = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "concept": "高带宽内存(HBM)",
        "board": "Eastmoney BK1152",
        "source": source,
        "constituent_count": len(members),
        "target_market_count": len(target_members),
        "predicted_count": len(results),
        "horizon_weights": weights,
        "target_modes": {
            f"{days}d": models[days].get("target_mode", "absolute_return")
            for days in models
        },
        "sentiment_parameters": {
            "source": "sentiment_scores.json",
            "generated_at": sentiment_context.get("generated_at"),
            "sector": "高带宽内存(HBM)",
        },
        "ranked_results": results,
    }
    OUTPUT_DIR.mkdir(exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = OUTPUT_DIR / f"hbm_multi_horizon_prediction_{timestamp}.json"
    output_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")

    mainboard = {
        code: name for code, name in members.items()
        if code not in target_members
    }
    print(f"HBM members: {len(members)}  (可预测: {len(target_members)}  主板/无数据: {len(mainboard)})")
    print(f"Source: {source}")
    print(f"Validation RankIC weights: {weights}")
    print()
    for rank, item in enumerate(results, 1):
        pred = item["predictions"]
        direction = ""
        if "prob_beat_median" in item:
            agree = "✓3H" if item.get("horizon_agreement") else "   "
            direction = f" | {item['direction_call']:<4} {agree} P={item['prob_beat_median']:.3f}"
        flags = f" ⚠{','.join(item['regime_risk'])}" if item.get("regime_risk") else ""
        print(
            f"{rank:2d}. [{market_name(item['code'])}] {item['code']} {item['name']:<8} "
            f"收={item['close']:.2f}  "
            f"5d {pct(pred['5d']['ensemble'])} "
            f"10d {pct(pred['10d']['ensemble'])} "
            f"20d {pct(pred['20d']['ensemble'])} "
            f"composite {pct(item['composite_return'])}{direction}{flags}"
        )
        if "momentum_model" in item:
            mm = item["momentum_model"]
            h = mm["horizons"]
            print(
                f"      └─动量模型: "
                f"5d P(续涨)={h['5d']['prob_up']:.2f} {pct(h['5d']['expected_return'])}  "
                f"10d P={h['10d']['prob_up']:.2f} {pct(h['10d']['expected_return'])}  "
                f"20d P={h['20d']['prob_up']:.2f} {pct(h['20d']['expected_return'])}  "
                f"→ [{mm['call']}] 综合P={mm['prob_up']:.2f}"
            )
    if mainboard:
        print(f"\n── 主板成员（不在模型覆盖范围，仅供参考）──")
        for code, name in sorted(mainboard.items()):
            print(f"    {code} {name}")
    print(f"\nSaved: {output_path}")


if __name__ == "__main__":
    main()
