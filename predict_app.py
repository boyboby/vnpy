#!/usr/bin/env python3
"""Mini prediction app — two functions:

  1) concept  : enter a concept name (e.g. 高带宽内存 / 人工智能) -> predict all its constituents
  2) stock    : enter a stock name or code (e.g. 香农芯创 / 300475) -> predict that single stock

Reuses the production multi-horizon return models + directional (beat-median) classifiers.
Predicted percentages are CROSS-SECTIONAL EXCESS returns (vs the daily pool mean), not absolute.

Usage:
  python3 predict_app.py                      # interactive menu
  python3 predict_app.py concept 高带宽内存
  python3 predict_app.py stock 300475
  python3 predict_app.py stock 香农芯创
"""

import argparse
import json
import re
import sys
import time
from datetime import datetime, timedelta
from urllib.parse import urlencode

from update_pool_data import fetch_history, get_session, save_standard_cache, append_close, \
    fetch_tencent_closes, to_cache_code as pool_cache_code
from update_hbm_data import fetch_sina_history
from multi_horizon_predict import (
    HORIZONS, BSE_CACHE_DIR, CACHE_DIR,
    load_models, load_direction_models, load_horizon_weights, predict_one, pct, market_name,
)
from sentiment_overlay import load_sentiment_context

UT = "bd1d9ddb04089700cf9c27f6f7426281"
CLIST_HOSTS = ["https://push2.eastmoney.com", "https://push2delay.eastmoney.com"]
SUGGEST_URL = "https://searchadapter.eastmoney.com/api/suggest/get"
SUGGEST_TOKEN = "D43BF722C8E33BDC906FB84D85E326E8"
SMARTBOX_URL = "https://smartbox.gtimg.cn/s3/?v=2&t=gp&q="
TARGET_PREFIXES = ("30", "688", "8", "92")  # markets the models were trained on


def _get(session, url, retries=5):
    for attempt in range(retries):
        try:
            response = session.get(url, timeout=25)
            response.raise_for_status()
            return response
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(1.5 * (attempt + 1))


# ---------------------------------------------------------------- concept lookup
def find_concept(session, name):
    """Resolve a concept name to an Eastmoney board code (BKxxxx) via the suggest endpoint."""
    params = {"input": name, "type": "14", "token": SUGGEST_TOKEN, "count": 10}
    data = _get(session, f"{SUGGEST_URL}?{urlencode(params)}").json()
    items = (data.get("QuotationCodeTable") or {}).get("Data") or []
    boards = [(x["Code"], x["Name"]) for x in items if str(x.get("Code", "")).startswith("BK")]
    if not boards:
        return None, []
    exact = [b for b in boards if b[1] == name]
    if exact:
        return exact[0], []
    if len(boards) == 1:
        return boards[0], []
    return None, boards


def fetch_concept_members(session, board_code):
    """Fetch board constituents; tries the live host then the delay mirror (rate-limit resilient)."""
    params = {"pn": 1, "pz": 500, "po": 1, "np": 1, "ut": UT, "fltt": 2, "invt": 2,
              "fid": "f3", "fs": f"b:{board_code}+f:!50", "fields": "f12,f14"}
    query = urlencode(params)
    last_error = None
    for host in CLIST_HOSTS:
        try:
            payload = _get(session, f"{host}/api/qt/clist/get?{query}", retries=3).json()
            members = {}
            for item in (payload.get("data") or {}).get("diff") or []:
                name = str(item["f14"])
                if "ST" not in name.upper():
                    members[str(item["f12"])] = name
            if members:
                return members
        except Exception as exc:
            last_error = exc
    if last_error:
        raise last_error
    return {}


# ---------------------------------------------------------------- stock lookup
def _decode_name(raw):
    """Smartbox returns names as literal \\uXXXX escapes; turn them back into characters."""
    try:
        return json.loads(f'"{raw}"')
    except Exception:
        return raw


def resolve_stock(session, query):
    query = query.strip()
    if re.fullmatch(r"\d{6}", query):
        name = stock_name_for(session, query)
        return query, name
    response = _get(session, SMARTBOX_URL + query)
    response.encoding = "gbk"
    matches = []
    for part in response.text.split("^"):
        fields = part.strip().strip('v_hint="').strip('"').split("~")
        if len(fields) >= 3 and re.fullmatch(r"\d{6}", fields[1]):
            matches.append((fields[1], _decode_name(fields[2])))
    if not matches:
        return None, []
    exact = [m for m in matches if m[1] == query]
    if exact:
        return exact[0][0], exact[0][1]
    if len(matches) == 1:
        return matches[0][0], matches[0][1]
    return None, matches[:10]


def stock_name_for(session, code):
    try:
        prefix = "bj" if code.startswith(("8", "92", "4")) else ("sh" if code.startswith(("6", "9")) else "sz")
        response = _get(session, f"https://qt.gtimg.cn/q={prefix}{code}")
        response.encoding = "gbk"
        match = re.search(r'"([^"]+)"', response.text)
        if match:
            return match.group(1).split("~")[1]
    except Exception:
        pass
    return ""


# ---------------------------------------------------------------- data + predict
def latest_trading_day(session):
    """Most recent trading day (YYYYMMDD) from the SSE Composite index quote."""
    try:
        response = _get(session, "https://qt.gtimg.cn/q=sh000001")
        response.encoding = "gbk"
        match = re.search(r'"([^"]+)"', response.text)
        if match:
            stamp = match.group(1).split("~")[30][:8]
            if re.fullmatch(r"\d{8}", stamp):
                return stamp
    except Exception:
        pass
    return datetime.now().strftime("%Y%m%d")


def ensure_data(session, codes, end_date):
    start = (datetime.strptime(end_date, "%Y%m%d") - timedelta(days=400)).strftime("%Y%m%d")
    # Optional intraday overlay only for the *current* trading day; never replace a finalized
    # qfq bar (doing so corrupts the latest-bar features and destabilizes the prediction).
    closes = {}
    if end_date == datetime.now().strftime("%Y%m%d"):
        try:
            closes = fetch_tencent_closes(codes, end_date)
        except Exception:
            closes = {}
    latest_dates = {}
    for index, code in enumerate(codes, 1):
        try:
            try:
                records = fetch_history(code, start, end_date)
            except Exception:
                records = fetch_sina_history(code, start, end_date)  # Sina fallback when Eastmoney drops
            if records[-1]["date"].replace("-", "") < end_date:
                records = append_close(records, closes.get(code))  # only when history lags today
            save_standard_cache(code, records)
            if code.startswith(("8", "92")):
                BSE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
                (BSE_CACHE_DIR / f"{code}.json").write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")
            latest_dates[code] = records[-1]["date"]
        except Exception:
            pass
        if len(codes) > 20 and index % 25 == 0:
            print(f"    数据更新 {index}/{len(codes)} ...", flush=True)
    return latest_dates


def predict_codes(codes, names):
    models = load_models()
    direction_models = load_direction_models()
    weights = load_horizon_weights()
    sentiment = load_sentiment_context()
    results = []
    for code in codes:
        result = predict_one(code, models, names, weights, sentiment, direction_models=direction_models)
        if result:
            results.append(result)
    results.sort(key=lambda item: item["composite_return"], reverse=True)
    return results


def print_results(results, title, skipped=None):
    print(f"\n{'='*92}\n{title}\n{'='*92}")
    if not results:
        print("无可预测结果（数据不足或全部超出模型适用范围）。")
        return
    print("说明：百分比为相对当日全池均值的『超额收益』预期；P=跑赢大盘概率，✓3H=5/10/20日方向一致。\n")
    header = f"{'#':>3} {'市场':<5}{'代码':<8}{'名称':<10}{'5日':>8}{'10日':>8}{'20日':>8}{'综合':>9}  {'方向':<14}"
    print(header)
    print("-" * 92)
    for rank, item in enumerate(results, 1):
        pred = item["predictions"]
        direction = ""
        if "prob_beat_median" in item:
            agree = "✓3H" if item.get("horizon_agreement") else "   "
            direction = f"{item['direction_call']:<4}{agree} P={item['prob_beat_median']:.3f}"
        print(f"{rank:>3} {item['market']:<5}{item['code']:<8}{item['name']:<10}"
              f"{pct(pred['5d']['ensemble']):>8}{pct(pred['10d']['ensemble']):>8}"
              f"{pct(pred['20d']['ensemble']):>8}{pct(item['composite_return']):>9}  {direction}")
    if skipped:
        print(f"\n跳过 {len(skipped)} 只非创业板/科创板/北交所标的（模型未覆盖）：{', '.join(sorted(skipped)[:20])}"
              + (" ..." if len(skipped) > 20 else ""))


def save_output(payload, tag):
    from pathlib import Path
    Path("output").mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = Path("output") / f"app_{tag}_{stamp}.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n💾 已保存：{path}")


# ---------------------------------------------------------------- commands
def run_concept(name, end_date):
    session = get_session()
    print(f"🔎 查找概念：{name} ...")
    (board, members_or_suggestions) = (None, None)
    hit, suggestions = find_concept(session, name)
    if hit is None:
        if suggestions:
            print("未精确匹配，相近概念有：")
            for code, board_name in suggestions:
                print(f"  - {board_name} ({code})")
        else:
            print("未找到该概念。")
        return
    board_code, board_name = hit
    print(f"✓ 概念板块：{board_name} ({board_code})")
    members = fetch_concept_members(session, board_code)
    target = {c: n for c, n in members.items() if c.startswith(TARGET_PREFIXES)}
    skipped = set(members) - set(target)
    latest = end_date or latest_trading_day(session)
    print(f"  成分股 {len(members)} 只，模型覆盖 {len(target)} 只")
    print(f"  📅 更新数据到最新交易日 {datetime.strptime(latest, '%Y%m%d').date()} ...")
    latest_dates = ensure_data(session, list(target), latest)
    stale = [c for c in target if latest_dates.get(c, "").replace("-", "") < latest]
    if stale:
        print(f"  ⚠️  {len(stale)} 只未取到最新交易日数据（用其最近可得数据预测）：{', '.join(sorted(stale)[:15])}")
    else:
        print(f"  ✓ 全部 {len(latest_dates)} 只已更新至 {datetime.strptime(latest, '%Y%m%d').date()}")
    results = predict_codes(list(target), target)
    print_results(results, f"概念预测：{board_name} ({board_code})  截至 {results[0]['date'] if results else end_date}", skipped)
    save_output({"type": "concept", "concept": board_name, "board": board_code,
                 "constituent_count": len(members), "predicted": len(results),
                 "skipped": sorted(skipped), "results": results}, "concept")


def run_stock(query, end_date):
    session = get_session()
    print(f"🔎 解析股票：{query} ...")
    code, name_or_matches = resolve_stock(session, query)
    if code is None:
        if name_or_matches:
            print("匹配到多个，请用代码指定：")
            for c, n in name_or_matches:
                print(f"  - {n} ({c})")
        else:
            print("未找到该股票。")
        return
    name = name_or_matches if isinstance(name_or_matches, str) else stock_name_for(session, code)
    print(f"✓ {name} ({code}) [{market_name(code) if code.startswith(TARGET_PREFIXES) else '非覆盖市场'}]")
    if not code.startswith(TARGET_PREFIXES):
        print("⚠️  模型仅在创业板/科创板/北交所训练，对该股为外推预测，仅供参考。")
    latest = end_date or latest_trading_day(session)
    print(f"📅 更新数据到最新交易日 {datetime.strptime(latest, '%Y%m%d').date()} ...")
    latest_dates = ensure_data(session, [code], latest)
    got = latest_dates.get(code, "")
    if not got:
        print("数据获取失败，无法预测（请检查网络或代码）。")
        return
    if got.replace("-", "") < latest:
        print(f"⚠️  仅取到 {got} 数据（未到最新交易日 {datetime.strptime(latest, '%Y%m%d').date()}），用其预测。")
    results = predict_codes([code], {code: name})
    if not results:
        print("数据不足，无法预测（需至少约 40 个交易日）。")
        return
    item = results[0]
    pred = item["predictions"]
    print(f"\n{'='*60}\n  {name} ({code})   数据日期 {item['date']}   收盘 {item['close']:.2f}\n{'='*60}")
    print("  （百分比为相对当日全池均值的超额收益预期）")
    for days in HORIZONS:
        print(f"  {days:>2}日超额收益预期: {pct(pred[f'{days}d']['ensemble'])}")
    print(f"  加权综合:        {pct(item['composite_return'])}")
    if "prob_beat_median" in item:
        agree = "（5/10/20日一致）" if item.get("horizon_agreement") else ""
        print(f"  方向研判:        {item['direction_call']}  跑赢大盘概率 P={item['prob_beat_median']:.3f} {agree}")
        print(f"  方向可信度参考:  高置信看跌CV精确率~70%，看涨~57%")
    save_output({"type": "stock", "code": code, "name": name, "result": item}, "stock")


def interactive():
    end_date = None  # auto-detect latest trading day each run
    while True:
        print("\n" + "=" * 50)
        print("  股票预测小程序")
        print("  1. 按概念预测（输入概念名，如 高带宽内存）")
        print("  2. 按股票预测（输入名称或代码，如 香农芯创 / 300475）")
        print("  0. 退出")
        print("=" * 50)
        choice = input("请选择 [1/2/0]: ").strip()
        if choice == "0":
            break
        if choice == "1":
            run_concept(input("请输入概念名称: ").strip(), end_date)
        elif choice == "2":
            run_stock(input("请输入股票名称或代码: ").strip(), end_date)
        else:
            print("无效选择。")


def main():
    parser = argparse.ArgumentParser(description="股票预测小程序")
    parser.add_argument("mode", nargs="?", choices=["concept", "stock"], help="concept 或 stock")
    parser.add_argument("query", nargs="?", help="概念名 / 股票名 / 代码")
    parser.add_argument("--end-date", default=None,
                        help="手动指定数据截止日 YYYYMMDD；默认自动取最新交易日")
    args = parser.parse_args()

    if not args.mode:
        interactive()
    elif args.mode == "concept":
        run_concept(args.query, args.end_date)
    else:
        run_stock(args.query, args.end_date)


if __name__ == "__main__":
    main()
