#!/usr/bin/env python3
"""Append today's official close snapshot to holding-stock model caches."""

import hashlib
import json
from datetime import datetime
from pathlib import Path

import akshare as ak
import pandas as pd

HOLDINGS = ("688549", "688783", "920971")
CACHE_DIR = Path("cache")
BSE_CACHE_DIR = CACHE_DIR / "bse"
SNAPSHOT_PATH = Path("holdings_close_snapshot_20260610.json")


def to_cache_code(code):
    return f"sz.{code}" if code.startswith("30") else f"sh.{code}"


def cache_path(code, months):
    key = f"{to_cache_code(code)}_{months}m"
    return CACHE_DIR / (hashlib.md5(key.encode()).hexdigest() + ".json")


def load_records(code, months):
    path = cache_path(code, months)
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload, payload["data"]


def load_spot():
    try:
        return ak.stock_zh_a_spot(), "sina"
    except Exception as exc:
        print(f"Sina spot failed ({exc}); falling back to Eastmoney.")
        try:
            return ak.stock_zh_a_spot_em(), "eastmoney"
        except Exception as fallback_exc:
            print(f"Eastmoney spot failed ({fallback_exc}); using verified close snapshot.")
            return pd.DataFrame(json.loads(SNAPSHOT_PATH.read_text(encoding="utf-8"))), "verified_snapshot"


def main():
    today = datetime.now().strftime("%Y-%m-%d")
    spot, source = load_spot()
    print(f"Realtime source: {source}")
    spot["plain_code"] = spot["代码"].astype(str).str.replace(r"^(sh|sz|bj)", "", regex=True)
    selected = spot[spot["plain_code"].isin(HOLDINGS)].set_index("plain_code")
    if len(selected) != len(HOLDINGS):
        missing = sorted(set(HOLDINGS) - set(selected.index))
        raise RuntimeError(f"Missing realtime closes: {missing}")

    output = []
    for code in HOLDINGS:
        quote = selected.loc[code]
        for months in (6, 12):
            payload, records = load_records(code, months)
            previous = records[-1]
            previous_volume = float(previous.get("volume", 0) or 0)
            previous_turn = float(previous.get("turn", 0) or 0)
            volume = float(quote["成交量"])
            estimated_turn = previous_turn * volume / previous_volume if previous_volume else previous_turn
            row = {
                "date": today,
                "code": to_cache_code(code),
                "open": float(quote["今开"]),
                "close": float(quote["最新价"]),
                "high": float(quote["最高"]),
                "low": float(quote["最低"]),
                "volume": volume,
                "amount": float(quote["成交额"]),
                "pctChg": float(quote["涨跌幅"]),
                "turn": estimated_turn,
            }
            records = [item for item in records if str(item["date"])[:10] != today]
            records.append(row)
            payload["cached_at"] = datetime.now().isoformat()
            payload["data"] = records
            cache_path(code, months).write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        if code.startswith(("8", "92")):
            _, records = load_records(code, 12)
            (BSE_CACHE_DIR / f"{code}.json").write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")
        output.append({
            "code": code,
            "name": str(quote["名称"]),
            "date": today,
            "close": float(quote["最新价"]),
            "pct_change": float(quote["涨跌幅"]),
        })
        print(f"{code} {quote['名称']}: {today} close={quote['最新价']} change={quote['涨跌幅']}%")

    Path("output").mkdir(exist_ok=True)
    path = Path("output") / f"holdings_close_update_{today.replace('-', '')}.json"
    path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
