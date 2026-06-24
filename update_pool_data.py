#!/usr/bin/env python3
"""Update daily bars for the full prediction pool (ChiNext/STAR/BSE) through a requested trading date."""

import argparse
import hashlib
import json
import re
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import requests

BASE_URL = "https://push2his.eastmoney.com/api/qt/stock/kline/get"
TENCENT_URL = "https://qt.gtimg.cn/q="
UT = "bd1d9ddb04089700cf9c27f6f7426281"
POOL_FILE = Path("full_stock_pool.txt")
CACHE_DIR = Path("cache")
BSE_CACHE_DIR = CACHE_DIR / "bse"

thread_local = threading.local()


def normalize_code(code):
    return str(code).strip().split("\t")[0].replace("sh.", "").replace("sz.", "")


def to_cache_code(code):
    return f"sz.{code}" if code.startswith("30") else f"sh.{code}"


def secid(code):
    return f"1.{code}" if code.startswith("6") else f"0.{code}"


def tencent_code(code):
    if code.startswith(("8", "92")):
        return f"bj{code}"
    return f"sh{code}" if code.startswith("6") else f"sz{code}"


def get_session():
    if not hasattr(thread_local, "session"):
        session = requests.Session()
        session.trust_env = False
        session.headers.update({
            "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36",
            "Referer": "https://quote.eastmoney.com/",
        })
        thread_local.session = session
    return thread_local.session


def fetch_tencent_closes(codes, requested_date):
    quotes = {}
    session = get_session()
    for start in range(0, len(codes), 80):
        batch = codes[start:start + 80]
        response = session.get(TENCENT_URL + ",".join(tencent_code(code) for code in batch), timeout=30)
        response.raise_for_status()
        response.encoding = "gbk"
        for line in response.text.split(";"):
            match = re.search(r'"([^"]+)"', line)
            if not match:
                continue
            parts = match.group(1).split("~")
            if len(parts) < 50 or parts[30][:8] != requested_date:
                continue
            code = parts[2]
            volume_multiplier = 100 if code.startswith(("0", "3", "8", "92")) else 1
            quotes[code] = {
                "date": datetime.strptime(requested_date, "%Y%m%d").strftime("%Y-%m-%d"),
                "code": to_cache_code(code),
                "open": float(parts[5]),
                "close": float(parts[3]),
                "high": float(parts[33]),
                "low": float(parts[34]),
                "volume": float(parts[6]) * volume_multiplier,
                "amount": float(parts[37]) * 10000,
                "pctChg": float(parts[32]),
                "turn": float(parts[38]),
            }
    return quotes


def append_close(records, quote):
    if not quote:
        return records
    latest = records[-1]
    if latest["date"] == quote["date"]:
        return records[:-1] + [quote]
    if latest["date"] > quote["date"]:
        return records
    previous_close = quote["close"] / (1 + quote["pctChg"] / 100) if quote["pctChg"] != -100 else 0
    adjustment = float(latest["close"]) / previous_close if previous_close else 1.0
    adjusted = dict(quote)
    for field in ("open", "close", "high", "low"):
        adjusted[field] *= adjustment
    return records + [adjusted]


def fetch_history(code, start_date, end_date, retries=3):
    params = {
        "secid": secid(code),
        "fields1": "f1,f2,f3,f4,f5,f6",
        "fields2": "f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61",
        "klt": "101",
        "fqt": "1",
        "beg": start_date,
        "end": end_date,
        "ut": UT,
    }
    session = get_session()
    for attempt in range(retries):
        try:
            response = session.get(BASE_URL, params=params, timeout=30)
            response.raise_for_status()
            payload = response.json()
            klines = (payload.get("data") or {}).get("klines") or []
            if not klines:
                raise RuntimeError("empty kline response")
            records = []
            for line in klines:
                values = line.split(",")
                records.append({
                    "date": values[0],
                    "code": to_cache_code(code),
                    "open": float(values[1]),
                    "close": float(values[2]),
                    "high": float(values[3]),
                    "low": float(values[4]),
                    "volume": float(values[5]),
                    "amount": float(values[6]),
                    "pctChg": float(values[8]),
                    "turn": float(values[10]),
                })
            return records
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(1.5 ** attempt)


def save_standard_cache(code, records):
    for months in (6, 12):
        cache_key = f"{to_cache_code(code)}_{months}m"
        path = CACHE_DIR / (hashlib.md5(cache_key.encode()).hexdigest() + ".json")
        cutoff = pd.Timestamp(records[-1]["date"]) - pd.Timedelta(days=months * 31)
        selected = [row for row in records if pd.Timestamp(row["date"]) >= cutoff]
        payload = {
            "cache_key": cache_key,
            "cached_at": datetime.now().isoformat(),
            "data": selected,
        }
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def load_cached_records(code):
    """Load existing cache (12m then 6m). Returns list or None."""
    for months in (12, 6):
        key = f"{to_cache_code(code)}_{months}m"
        path = CACHE_DIR / (hashlib.md5(key.encode()).hexdigest() + ".json")
        if not path.exists():
            continue
        try:
            payload = json.loads(path.read_text())
            records = payload.get("data") or payload  # handle both formats
            if isinstance(records, list) and records:
                return records
        except Exception:
            continue
    if code.startswith(("8", "92")):
        bse_path = BSE_CACHE_DIR / f"{code}.json"
        if bse_path.exists():
            try:
                records = json.loads(bse_path.read_text())
                if isinstance(records, list) and records:
                    return records
            except Exception:
                pass
    return None


def fetch_sina_history(code, start_date, end_date):
    import akshare as ak
    prefix = "bj" if code.startswith(("8", "92")) else ("sh" if code.startswith("6") else "sz")
    frame = ak.stock_zh_a_daily(
        symbol=f"{prefix}{code}", start_date=start_date, end_date=end_date, adjust="qfq"
    )
    if frame is None or frame.empty:
        raise RuntimeError("empty Sina response")
    frame = frame.copy()
    frame["pctChg"] = frame["close"].pct_change().fillna(0) * 100
    records = []
    for _, row in frame.iterrows():
        volume = float(row["volume"])
        close = float(row["close"])
        records.append({
            "date": pd.Timestamp(row["date"]).strftime("%Y-%m-%d"),
            "code": to_cache_code(code),
            "open": float(row["open"]),
            "close": close,
            "high": float(row["high"]),
            "low": float(row["low"]),
            "volume": volume,
            "amount": volume * close,
            "pctChg": float(row["pctChg"]),
            "turn": float(row.get("turnover", 0.0)) * 100.0,
        })
    return records


def update_one(code, start_date, end_date, close_quotes):
    source = "?"
    records = None

    # tier 1: Eastmoney full history
    try:
        records = fetch_history(code, start_date, end_date)
        source = "eastmoney"
    except Exception:
        pass

    # tier 2: Sina full history
    if records is None:
        try:
            records = fetch_sina_history(code, start_date, end_date)
            source = "sina"
        except Exception:
            pass

    # tier 3: existing cache + Tencent close overlay (handles "update today only")
    if records is None:
        records = load_cached_records(code)
        if records is not None:
            source = "cache_only"
        else:
            raise RuntimeError("all sources failed and no local cache")

    original_latest = records[-1]["date"]
    quote = close_quotes.get(code)
    if quote and records[-1]["date"].replace("-", "") < end_date:
        records = append_close(records, quote)
        if records[-1]["date"] != original_latest:
            source += "+tencent"

    save_standard_cache(code, records)
    if code.startswith(("8", "92")):
        (BSE_CACHE_DIR / f"{code}.json").write_text(
            json.dumps(records, ensure_ascii=False), encoding="utf-8"
        )
    return {"code": code, "status": "ok", "latest_date": records[-1]["date"], "rows": len(records), "source": source}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--end-date", default=datetime.now().strftime("%Y%m%d"))
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    end = datetime.strptime(args.end_date, "%Y%m%d")
    start = (end - timedelta(days=400)).strftime("%Y%m%d")
    codes = sorted({
        normalize_code(line)
        for line in POOL_FILE.read_text(encoding="utf-8").splitlines()
        if line.strip()
    })
    print(f"Updating {len(codes)} stocks through {end:%Y-%m-%d} ...")

    CACHE_DIR.mkdir(exist_ok=True)
    BSE_CACHE_DIR.mkdir(exist_ok=True)
    try:
        close_quotes = fetch_tencent_closes(codes, args.end_date)
        print(f"Tencent close snapshots: {len(close_quotes)}/{len(codes)}")
    except Exception as exc:
        close_quotes = {}
        print(f"Tencent close snapshots unavailable: {exc}")

    results = []
    started = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(update_one, code, start, args.end_date, close_quotes): code
            for code in codes
        }
        for index, future in enumerate(as_completed(futures), 1):
            code = futures[future]
            try:
                results.append(future.result())
            except Exception as exc:
                results.append({"code": code, "status": "failed", "error": str(exc)})
            if index % 250 == 0 or index == len(codes):
                ok = sum(item["status"] == "ok" for item in results)
                print(f"  {index}/{len(codes)} done, {ok} ok, {time.time() - started:.0f}s elapsed")

    distribution = Counter(item["latest_date"] for item in results if item["status"] == "ok")
    summary = {
        "requested_end_date": end.strftime("%Y-%m-%d"),
        "updated_at": datetime.now().isoformat(timespec="seconds"),
        "pool_size": len(codes),
        "success_count": sum(item["status"] == "ok" for item in results),
        "failed_count": sum(item["status"] == "failed" for item in results),
        "latest_date_distribution": dict(distribution.most_common()),
        "failures": [item for item in results if item["status"] == "failed"],
    }
    Path("output").mkdir(exist_ok=True)
    output_path = Path("output") / f"pool_data_update_{args.end_date}.json"
    output_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Latest-date distribution: {dict(distribution.most_common(5))}")
    print(f"Failed: {summary['failed_count']}")
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
