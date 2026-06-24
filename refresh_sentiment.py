#!/usr/bin/env python3
"""Automatically refresh market, HBM-sector, and stock sentiment parameters."""

import asyncio
import json
import math
import re
import time
from datetime import datetime
from pathlib import Path

import httpx
import numpy as np

from multi_horizon_predict import calc_features, load_history
from sentiment_overlay import SENTIMENT_PATH

CONCEPT_FILE = Path("concept_高带宽内存.txt")
NAMES_FILE = Path("concept_高带宽内存_names.json")
SECTOR_NAME = "高带宽内存(HBM)"
HEADERS = {"User-Agent": "Mozilla/5.0", "Referer": "https://finance.eastmoney.com"}
BULLISH = ("利好", "上涨", "大涨", "涨停", "突破", "新高", "增长", "超预期", "增持", "回购", "盈利", "景气", "复苏", "反弹", "净流入", "中标", "订单")
BEARISH = ("利空", "下跌", "大跌", "跌停", "破位", "新低", "下滑", "不及预期", "减持", "亏损", "下调", "疲软", "抛售", "净流出", "制裁", "处罚", "立案", "风险")


def bounded(value):
    return max(-1.0, min(1.0, float(value)))


def confidence_from_count(count, full=8):
    return min(1.0, math.sqrt(max(0, count) / full))


def price_sentiment(code):
    frame = load_history(code)
    if frame is None or len(frame) < 25:
        return None
    featured = calc_features(frame)
    latest = featured.iloc[-1]
    score = bounded(
        0.40 * np.tanh(float(latest["ret_1d"]) / 0.03)
        + 0.35 * np.tanh(float(latest["ret_5d"]) / 0.08)
        + 0.15 * np.tanh((float(latest["vol_ma_20"]) - 1) / 0.8)
        + 0.10 * np.tanh((float(latest["close_position"]) - 0.5) / 0.3)
    )
    return {
        "score": score,
        "ret_1d": float(latest["ret_1d"]),
        "ret_5d": float(latest["ret_5d"]),
        "volume_ratio_20": float(latest["vol_ma_20"]),
        "date": str(latest["date"].date()),
    }


def text_sentiment(text):
    positive = sum(word in text for word in BULLISH)
    negative = sum(word in text for word in BEARISH)
    return bounded((positive - negative) / max(1, positive + negative))


def news_summary(items):
    valid = [item for item in items if item["sentiment"] != 0]
    score = float(np.mean([item["sentiment"] for item in valid])) if valid else 0.0
    return {
        "score": bounded(score),
        "count": len(items),
        "directional_count": len(valid),
        "headlines": [
            item for item in sorted(items, key=lambda item: abs(item["sentiment"]), reverse=True)[:3]
        ],
    }


async def fetch_stock_news(client, code, name):
    callback = f"jQuery_news_{int(time.time() * 1000)}"
    params = {
        "cb": callback,
        "param": json.dumps({
            "uid": "", "keyword": name or code, "type": ["cmsArticleWebOld"],
            "client": "web", "clientType": "web", "clientVersion": "curr",
            "param": {"cmsArticleWebOld": {"searchScope": "default", "sort": "default", "pageIndex": 1, "pageSize": 10}},
        }),
    }
    items = []
    try:
        response = await client.get("https://search-api-web.eastmoney.com/search/jsonp", params=params, headers=HEADERS)
        match = re.search(re.escape(callback) + r"\((.*)\)", response.text, re.DOTALL)
        payload = json.loads(match.group(1)) if match else {}
        rows = payload.get("result", {}).get("cmsArticleWebOld", {}).get("list", [])
        for row in rows:
            title = row.get("title", "").replace("<em>", "").replace("</em>", "")
            items.append({"title": title, "sentiment": text_sentiment(title), "source": row.get("mediaName", "")})
    except Exception:
        pass
    return code, news_summary(items)


async def fetch_market_news(client):
    items = []
    try:
        url = "https://newsapi.eastmoney.com/kuaixun/v1/getlist_102_ajaxResult_50_1_.html"
        response = await client.get(url, headers=HEADERS)
        match = re.search(r"var ajaxResult=(\{.*\})", response.text, re.DOTALL)
        rows = json.loads(match.group(1)).get("LivesList", []) if match else []
        for row in rows:
            title = row.get("title", "") or row.get("digest", "")
            items.append({"title": title, "sentiment": text_sentiment(title), "source": "东方财富"})
    except Exception:
        pass
    summary = news_summary(items)
    return {"score": summary["score"], "total_news": summary["count"], "top_sentiment_movers": summary["headlines"]}


async def fetch_market_data(client):
    try:
        response = await client.get("https://qt.gtimg.cn/q=sh000300,sz399006", headers={"Referer": "https://stockapp.finance.qq.com"})
        response.encoding = "gbk"
        changes = []
        indices = {}
        for line in response.text.split(";"):
            match = re.search(r'"([^"]+)"', line)
            if not match:
                continue
            parts = match.group(1).split("~")
            if len(parts) > 32:
                changes.append(float(parts[32]))
                indices[parts[2]] = {"name": parts[1], "change_pct": float(parts[32])}
        average_change = float(np.mean(changes)) if changes else 0.0
        return {"score": 50 + 15 * np.tanh(average_change / 1.5), "indices": indices}
    except Exception:
        return {"score": 50, "indices": {}}


async def main():
    names = json.loads(NAMES_FILE.read_text(encoding="utf-8"))
    codes = [line.strip() for line in CONCEPT_FILE.read_text(encoding="utf-8").splitlines() if line.strip()]
    async with httpx.AsyncClient(timeout=15.0) as client:
        market_news_task = fetch_market_news(client)
        market_data_task = fetch_market_data(client)
        stock_tasks = [fetch_stock_news(client, code, names.get(code, "")) for code in codes]
        market_news, market_data, stock_news_rows = await asyncio.gather(
            market_news_task, market_data_task, asyncio.gather(*stock_tasks)
        )
    stock_news = dict(stock_news_rows)

    market_news_score = bounded(float(market_news.get("score", 0)))
    market_price_score = bounded((float(market_data.get("score", 50)) - 50) / 30)
    market_score = bounded(0.55 * market_news_score + 0.45 * market_price_score)
    market_confidence = min(
        1.0,
        0.55 * confidence_from_count(market_news.get("total_news", 0), 40)
        + 0.45 * (1.0 if market_data.get("indices") else 0.25),
    )

    prices = {code: price_sentiment(code) for code in codes}
    available_prices = [item for item in prices.values() if item]
    sector_price_score = float(np.mean([item["score"] for item in available_prices])) if available_prices else 0.0
    sector_news_items = []
    for code in codes:
        sector_news_items.extend(stock_news[code]["headlines"])
    directional_sector_news = [item["sentiment"] for item in sector_news_items if item["sentiment"] != 0]
    sector_news_score = float(np.mean(directional_sector_news)) if directional_sector_news else 0.0
    sector_score = bounded(0.65 * sector_price_score + 0.35 * sector_news_score)
    sector_confidence = min(
        1.0,
        0.65 * len(available_prices) / max(1, len(codes))
        + 0.35 * confidence_from_count(len(directional_sector_news), 12),
    )

    stocks = {}
    for code in codes:
        news = stock_news[code]
        price = prices[code]
        news_confidence = confidence_from_count(news["directional_count"], 4)
        price_confidence = 1.0 if price else 0.0
        denominator = 0.55 * news_confidence + 0.45 * price_confidence
        score = (
            (0.55 * news["score"] * news_confidence + 0.45 * (price or {}).get("score", 0) * price_confidence)
            / denominator
            if denominator
            else 0.0
        )
        stocks[code] = {
            "score": bounded(score),
            "confidence": min(1.0, denominator),
            "evidence": {"news": news, "price": price},
        }

    context = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "method": "multi-source news polarity + price/volume sentiment proxies",
        "market": {
            "score": market_score,
            "confidence": market_confidence,
            "evidence": {"news": market_news, "market_data": market_data},
        },
        "sectors": {
            SECTOR_NAME: {
                "score": sector_score,
                "confidence": sector_confidence,
                "evidence": {
                    "price_score": sector_price_score,
                    "news_score": sector_news_score,
                    "price_coverage": len(available_prices),
                    "constituent_count": len(codes),
                },
            }
        },
        "stocks": stocks,
    }
    SENTIMENT_PATH.write_text(json.dumps(context, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Market sentiment: {market_score:+.3f} confidence={market_confidence:.3f}")
    print(f"HBM sentiment: {sector_score:+.3f} confidence={sector_confidence:.3f}")
    for code in sorted(stocks, key=lambda item: stocks[item]["score"], reverse=True)[:5]:
        print(f"  bullish {code} {names.get(code, '')}: {stocks[code]['score']:+.3f} ({stocks[code]['confidence']:.3f})")
    for code in sorted(stocks, key=lambda item: stocks[item]["score"])[:5]:
        print(f"  bearish {code} {names.get(code, '')}: {stocks[code]['score']:+.3f} ({stocks[code]['confidence']:.3f})")
    print(f"Saved: {SENTIMENT_PATH}")


if __name__ == "__main__":
    asyncio.run(main())
