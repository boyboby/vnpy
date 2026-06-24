#!/usr/bin/env python3
"""Honest P&L backtest of tradeable short-term strategies on the HBM/storage semi universe.

Goal: maximize MONEY, not prediction accuracy. We compare a small set of PRE-SPECIFIED rule
strategies (no parameter fitting on the test set -> avoids the look-ahead trap that killed the
relative-strength factor) by realized return / Sharpe / max-drawdown / win-rate, net of cost.

Strategies (all long-only, computable from past data only):
  BH    : buy & hold equal-weight sector (benchmark)
  MOM   : hold top-N by past-20d return, rebalance every R days, equal weight
  MOM_T : MOM but only invest when sector regime is up (20d sector momentum > 0), else cash
  MOM_S : MOM_T + per-position trailing stop (exit intraday-proxy on close < peak*(1-stop))
  REV5  : contrarian — hold bottom-N by past-5d return (short-term reversal), rebalance R days

Caveats printed at the end. Transaction cost applied per rebalance turnover.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from multi_horizon_predict import to_cache_code

CACHE_DIR = Path("cache")
BSE_CACHE_DIR = CACHE_DIR / "bse"
UNIVERSE_FILE = Path("sector_semi_universe.json")
COST = 0.0015      # round-trip-ish cost per side (commission+slippage+stamp approximation)
TOP_N = 8          # overridden by --top
REBAL = 3          # rebalance every N trading days (short-term); overridden by --rebal
STOP = 0.08        # trailing stop
LOOKBACK = 20      # momentum lookback window; overridden by --lookback


def load_one(code):
    if code.startswith(("8", "92")):
        p = BSE_CACHE_DIR / f"{code}.json"
        if p.exists():
            try:
                payload = json.loads(p.read_text())
                data = payload["data"] if isinstance(payload, dict) and "data" in payload else payload
                df = pd.DataFrame(data)
                if len(df) >= 120:
                    return df[["date", "close"]].assign(code=code)
            except Exception:
                return None
    for months in (12, 6):
        key = f"{to_cache_code(code)}_{months}m"
        p = CACHE_DIR / (hashlib.md5(key.encode()).hexdigest() + ".json")
        if not p.exists():
            continue
        try:
            df = pd.DataFrame(json.loads(p.read_text())["data"])
            if len(df) >= 120:
                return df[["date", "close"]].assign(code=code)
        except Exception:
            continue
    return None


def perf(daily_returns, dates):
    r = pd.Series(daily_returns, index=dates).dropna()
    if len(r) < 5:
        return None
    cum = (1 + r).prod() - 1
    ann = (1 + r).prod() ** (244 / len(r)) - 1
    sharpe = r.mean() / (r.std() + 1e-9) * np.sqrt(244)
    eq = (1 + r).cumprod()
    mdd = (eq / eq.cummax() - 1).min()
    win = (r > 0).mean()
    return {"cum": cum, "ann": ann, "sharpe": sharpe, "mdd": mdd, "win": win, "days": len(r)}


def main():
    global TOP_N, REBAL, LOOKBACK
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=int, default=TOP_N)
    ap.add_argument("--rebal", type=int, default=REBAL)
    ap.add_argument("--lookback", type=int, default=LOOKBACK)
    a = ap.parse_args()
    TOP_N, REBAL, LOOKBACK = a.top, a.rebal, a.lookback

    codes = sorted(json.loads(UNIVERSE_FILE.read_text(encoding="utf-8")))
    frames = [df for c in codes if (df := load_one(c)) is not None]
    px = pd.concat(frames, ignore_index=True)
    px["date"] = pd.to_datetime(px["date"]); px["close"] = pd.to_numeric(px["close"], errors="coerce")
    wide = px.pivot_table(index="date", columns="code", values="close").sort_index()
    rets = wide.pct_change()
    dates = wide.index
    n = len(dates)
    # sector regime: EW sector index 20d momentum
    sec_idx = (1 + rets.mean(axis=1).fillna(0)).cumprod()
    sec_mom20 = sec_idx / sec_idx.shift(20) - 1

    def run(selector, regime_filter=False, trailing_stop=False, label=""):
        port_ret = np.full(n, np.nan)
        holdings = {}        # code -> entry peak price
        weights = {}         # code -> weight
        for i in range(1, n):
            d_prev = dates[i - 1]
            # realize today's return from yesterday's holdings
            day_r = 0.0
            for c, w in weights.items():
                rr = rets.iloc[i].get(c, np.nan)
                if np.isfinite(rr):
                    day_r += w * rr
                    # update peak
                    pxc = wide.iloc[i].get(c, np.nan)
                    if np.isfinite(pxc):
                        holdings[c] = max(holdings.get(c, pxc), pxc)
            port_ret[i] = day_r

            # trailing stop: drop names that fell > STOP from peak (exit at today close)
            turnover = 0.0
            if trailing_stop and weights:
                for c in list(weights):
                    pxc = wide.iloc[i].get(c, np.nan)
                    if np.isfinite(pxc) and holdings.get(c) and pxc < holdings[c] * (1 - STOP):
                        turnover += weights.pop(c); holdings.pop(c, None)

            # rebalance every REBAL days
            if i % REBAL == 0:
                in_market = True
                if regime_filter:
                    in_market = bool(sec_mom20.iloc[i] > 0) if np.isfinite(sec_mom20.iloc[i]) else True
                if in_market:
                    picks = selector(i)
                    new_w = {c: 1.0 / len(picks) for c in picks} if picks else {}
                else:
                    new_w = {}
                # turnover = sum of abs weight changes
                allc = set(new_w) | set(weights)
                turnover += sum(abs(new_w.get(c, 0) - weights.get(c, 0)) for c in allc)
                # reset peaks for new entries
                for c in new_w:
                    if c not in weights:
                        holdings[c] = wide.iloc[i].get(c, np.nan)
                for c in list(holdings):
                    if c not in new_w:
                        holdings.pop(c, None)
                weights = new_w
                port_ret[i] -= turnover * COST
        return perf(port_ret, dates)

    # selectors (use only past data: momentum over past window ending at i-1)
    def mom20(i):
        if i < LOOKBACK + 1:
            return []
        past = wide.iloc[i - LOOKBACK:i]
        m = (past.iloc[-1] / past.iloc[0] - 1).dropna()
        return list(m.nlargest(TOP_N).index)

    def rev5(i):
        if i < 6:
            return []
        past = wide.iloc[i - 5:i]
        m = (past.iloc[-1] / past.iloc[0] - 1).dropna()
        return list(m.nsmallest(TOP_N).index)

    results = {}
    # buy & hold EW
    bh = perf(rets.mean(axis=1).values, dates)
    results["BH 买入持有(等权)"] = bh
    results["MOM 动量Top8/3日"] = run(mom20, label="MOM")
    results["MOM_T +板块择时过滤"] = run(mom20, regime_filter=True, label="MOM_T")
    results["MOM_S +择时+8%移动止损"] = run(mom20, regime_filter=True, trailing_stop=True, label="MOM_S")
    results["REV5 短期反转Top8/3日"] = run(rev5, label="REV5")

    print(f"回测区间: {dates[0].date()} ~ {dates[-1].date()}  ({n}交易日, {wide.shape[1]}只半导体)")
    print(f"参数: TopN={TOP_N}, 调仓={REBAL}日, 止损={STOP:.0%}, 单边成本={COST:.2%}\n")
    print(f"{'策略':<24}{'累计':>9}{'年化':>9}{'夏普':>7}{'最大回撤':>10}{'日胜率':>8}")
    for name, p in results.items():
        if p:
            print(f"{name:<24}{p['cum']*100:>+8.1f}%{p['ann']*100:>+8.1f}%{p['sharpe']:>7.2f}"
                  f"{p['mdd']*100:>9.1f}%{p['win']*100:>7.1f}%")
    print("\n⚠ 注意: 回测区间半导体整体上涨(牛市偏置)，结果偏乐观；样本仅约1年，"
          "不能外推为未来必然收益。成本已计入。这是相对比较，不是收益承诺。")


if __name__ == "__main__":
    main()
