#!/usr/bin/env python3
"""HTTP API wrapping the stock prediction app — two endpoints:

  GET /predict/stock?q=<名称或代码>        预测单只股票
  GET /predict/concept?name=<概念名>        预测概念全部成分股
  GET /health                              健康检查

Every request refreshes data to the latest trading day before predicting.
Run: uvicorn api_server:app --host 0.0.0.0 --port 8000
"""

import os
from datetime import datetime

from fastapi import FastAPI, HTTPException, Query, Security
from fastapi.security import APIKeyHeader

from predict_app import (
    TARGET_PREFIXES, get_session, latest_trading_day, ensure_data, predict_codes,
    find_concept, fetch_concept_members, resolve_stock, stock_name_for,
)
from multi_horizon_predict import market_name

# API key auth: required on prediction endpoints when API_KEY env var is set (/health stays open).
API_KEY = os.environ.get("API_KEY", "")
_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def require_key(key: str = Security(_api_key_header)):
    if API_KEY and key != API_KEY:
        raise HTTPException(status_code=401, detail="invalid or missing X-API-Key")
    return True


app = FastAPI(title="股票预测 API", version="1.0",
              description="多周期收益 + 方向分类预测。百分比为相对当日全池均值的超额收益预期。")


@app.get("/health")
def health():
    return {"status": "ok", "time": datetime.now().isoformat(timespec="seconds")}


@app.get("/predict/stock")
def predict_stock(q: str = Query(..., description="股票名称或6位代码"),
                  end_date: str | None = Query(None, description="数据截止日 YYYYMMDD，默认最新交易日"),
                  _=Security(require_key)):
    session = get_session()
    code, name_or_matches = resolve_stock(session, q)
    if code is None:
        if name_or_matches:
            return {"ambiguous": True, "candidates": [{"code": c, "name": n} for c, n in name_or_matches]}
        raise HTTPException(404, f"未找到股票：{q}")
    name = name_or_matches if isinstance(name_or_matches, str) else stock_name_for(session, code)
    covered = code.startswith(TARGET_PREFIXES)
    latest = end_date or latest_trading_day(session)
    latest_dates = ensure_data(session, [code], latest)
    if not latest_dates.get(code):
        raise HTTPException(502, "数据获取失败，请稍后重试")
    results = predict_codes([code], {code: name})
    if not results:
        raise HTTPException(422, "数据不足，无法预测（需至少约40个交易日）")
    item = results[0]
    return {
        "requested": q,
        "data_date": item["date"],
        "latest_trading_day": datetime.strptime(latest, "%Y%m%d").strftime("%Y-%m-%d"),
        "fresh": item["date"].replace("-", "") >= latest,
        "covered_by_model": covered,
        "note": None if covered else "模型仅训练于创业板/科创板/北交所，对该股为外推预测，仅供参考",
        "metric": "百分比为相对当日全池均值的超额收益预期；P=跑赢大盘概率",
        "result": item,
    }


@app.get("/predict/concept")
def predict_concept(name: str = Query(..., description="概念名称，如 高带宽内存 / 人工智能"),
                    end_date: str | None = Query(None, description="数据截止日 YYYYMMDD，默认最新交易日"),
                    _=Security(require_key)):
    session = get_session()
    hit, suggestions = find_concept(session, name)
    if hit is None:
        if suggestions:
            return {"ambiguous": True, "candidates": [{"code": c, "name": n} for c, n in suggestions]}
        raise HTTPException(404, f"未找到概念：{name}")
    board_code, board_name = hit
    members = fetch_concept_members(session, board_code)
    target = {c: n for c, n in members.items() if c.startswith(TARGET_PREFIXES)}
    skipped = sorted(set(members) - set(target))
    latest = end_date or latest_trading_day(session)
    latest_dates = ensure_data(session, list(target), latest)
    stale = sorted(c for c in target if latest_dates.get(c, "").replace("-", "") < latest)
    results = predict_codes(list(target), target)
    return {
        "concept": board_name,
        "board": board_code,
        "latest_trading_day": datetime.strptime(latest, "%Y%m%d").strftime("%Y-%m-%d"),
        "constituent_count": len(members),
        "covered_count": len(target),
        "predicted_count": len(results),
        "skipped_non_covered": skipped,
        "stale_codes": stale,
        "metric": "百分比为相对当日全池均值的超额收益预期；P=跑赢大盘概率，horizon_agreement=5/10/20日方向一致",
        "results": results,
    }
