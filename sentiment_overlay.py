#!/usr/bin/env python3
"""Apply confidence- and time-decayed sentiment parameters to model predictions."""

import json
import math
from datetime import datetime
from pathlib import Path

SENTIMENT_PATH = Path("sentiment_scores.json")
HORIZON_SENSITIVITY = {5: 0.025, 10: 0.018, 20: 0.010}
LEVEL_WEIGHTS = {"stock": 0.55, "sector": 0.25, "market": 0.20}
HALF_LIFE_HOURS = 72.0


def _bounded(value, low=-1.0, high=1.0):
    return max(low, min(high, float(value)))


def load_sentiment_context(path=SENTIMENT_PATH):
    if not path.exists():
        return {
            "generated_at": None,
            "market": {"score": 0.0, "confidence": 0.0},
            "sectors": {},
            "stocks": {},
        }
    return json.loads(path.read_text(encoding="utf-8"))


def _freshness(context):
    generated_at = context.get("generated_at")
    if not generated_at:
        return 0.0
    try:
        age_hours = max(0.0, (datetime.now() - datetime.fromisoformat(generated_at)).total_seconds() / 3600)
        return math.exp(-math.log(2) * age_hours / HALF_LIFE_HOURS)
    except Exception:
        return 0.0


def _component(payload):
    payload = payload or {}
    return _bounded(payload.get("score", 0.0)), _bounded(payload.get("confidence", 0.0), 0.0, 1.0)


def sentiment_for(code, context, sector=None):
    components = {
        "stock": _component(context.get("stocks", {}).get(code)),
        "sector": _component(context.get("sectors", {}).get(sector)) if sector else (0.0, 0.0),
        "market": _component(context.get("market")),
    }
    freshness = _freshness(context)
    weighted_score = 0.0
    effective_weight = 0.0
    detail = {}
    for level, (score, confidence) in components.items():
        weight = LEVEL_WEIGHTS[level] * confidence
        weighted_score += score * weight
        effective_weight += weight
        detail[level] = {"score": score, "confidence": confidence}
    score = weighted_score / effective_weight if effective_weight else 0.0
    confidence = min(1.0, effective_weight / sum(LEVEL_WEIGHTS.values())) * freshness
    return {
        "score": _bounded(score),
        "confidence": confidence,
        "freshness": freshness,
        "sector": sector,
        "components": detail,
    }


def apply_sentiment(raw_prediction, days, sentiment):
    adjustment = (
        HORIZON_SENSITIVITY[days]
        * sentiment["score"]
        * sentiment["confidence"]
    )
    return raw_prediction + adjustment, adjustment
