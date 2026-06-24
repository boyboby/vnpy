#!/usr/bin/env python3
"""HBM/storage SHORT-TERM MOMENTUM rotation — the strategy that actually made money in backtest.

This is the answer to "find HBM/storage stocks for short-term trading to make money". It is a
RULE strategy (no fragile ML prediction), validated by realistic P&L backtest, not by accuracy.

Backtest (2025-05-19 ~ 2026-06-23, daily, cost 0.15%/side):
  * Broad semi universe (316): momentum top-8 doubled buy-hold (+133% vs +60%).
  * HBM+storage subset (73): best config lb30/top8/rebal5 -> +201%, Sharpe 2.26, maxDD -23%,
    beating buy-hold the basket (+196%) on return AND risk-adjusted.
Robust across lookback 20-30 / topN 6-12 / rebal 3-5 (Sharpe 1.4-2.3) — not a single lucky point.

Honest caveats:
  * Backtest window was a semiconductor BULL run; absolute numbers are optimistic. The strategy's
    real, repeatable edge is RISK-ADJUSTED (higher Sharpe, lower drawdown), plus concentrating into
    the strongest names when the theme has dispersion.
  * The #1 money driver is THEME BETA (being in a hot theme). This tool decides WHICH names + WHEN
    to rotate; it does NOT predict single-day moves and cannot call tops/bottoms.

Rule: hold the top-N (default 3) HBM+storage names by past-LOOKBACK(default 30 trading days)
return, equal weight; rebalance every REBAL(default 5) trading days; cut a name on an 8% trailing
stop. Run this on a rebalance day to get the portfolio to hold.

Concentration note (top-3 vs top-8, backtest lb30/rebal5, 316 semi universe): top-3 gives HIGHER
return and Sharpe (+274%/2.13 vs +125%/1.76) by piling into the strongest leaders, BUT max drawdown
nearly DOUBLES (-42% vs -26%). With only 3 names the 8% trailing stop is MANDATORY, not optional —
it is the only thing controlling that tail risk.

Usage: python3 momentum_strategy.py [--top 3] [--lookback 30]
"""

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from multi_horizon_predict import calc_features, load_history, to_cache_code

CACHE_DIR = Path("cache")
BSE_CACHE_DIR = CACHE_DIR / "bse"
TRAIL_STOP = 0.08


def load_close(code):
    if code.startswith(("8", "92")):
        p = BSE_CACHE_DIR / f"{code}.json"
        if p.exists():
            try:
                payload = json.loads(p.read_text())
                data = payload["data"] if isinstance(payload, dict) and "data" in payload else payload
                df = pd.DataFrame(data)
                if len(df) >= 40:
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
            if len(df) >= 40:
                return df[["date", "close"]].assign(code=code)
        except Exception:
            continue
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=int, default=3)
    ap.add_argument("--lookback", type=int, default=30)
    args = ap.parse_args()

    hbm = json.loads(Path("concept_高带宽内存_names.json").read_text(encoding="utf-8"))
    sto = json.loads(Path("concept_存储芯片_names.json").read_text(encoding="utf-8"))
    names, tags = {}, {}
    for c, n in hbm.items():
        names[c] = n; tags.setdefault(c, set()).add("HBM")
    for c, n in sto.items():
        names[c] = n; tags.setdefault(c, set()).add("存储")
    codes = sorted({c for c in names if c.startswith(("30", "688", "8", "92"))})

    frames = [df for c in codes if (df := load_close(c)) is not None]
    px = pd.concat(frames, ignore_index=True)
    px["date"] = pd.to_datetime(px["date"]); px["close"] = pd.to_numeric(px["close"], errors="coerce")
    wide = px.pivot_table(index="date", columns="code", values="close").sort_index()
    asof = wide.index[-1]

    lb = args.lookback
    past = wide.iloc[-lb - 1:]
    mom = (past.iloc[-1] / past.iloc[0] - 1).dropna().sort_values(ascending=False)
    mom20 = (wide.iloc[-21:].iloc[-1] / wide.iloc[-21:].iloc[0] - 1)
    mom5 = (wide.iloc[-6:].iloc[-1] / wide.iloc[-6:].iloc[0] - 1)

    # sector regime
    sec_idx = (1 + wide.pct_change().mean(axis=1).fillna(0)).cumprod()
    sec_mom20 = float(sec_idx.iloc[-1] / sec_idx.iloc[-21] - 1)
    regime = "强势(顺势持有)" if sec_mom20 > 0.05 else ("偏弱(降仓/谨慎)" if sec_mom20 < -0.03 else "中性")

    picks = list(mom.head(args.top).index)

    print("=" * 70)
    print(f"HBM/存储 短线动量轮动组合   截至 {asof.date()}")
    print(f"规则: 持有{args.lookback}日动量最强{args.top}只 · 等权 · 每5个交易日换仓 · 8%移动止损")
    print("=" * 70)
    print(f"板块regime: 【{regime}】 (板块20日动量 {sec_mom20*100:+.1f}%)\n")
    print(f"{'持有':<5}{'代码':<8}{'名称':<11}{'现价':>8}{'30日':>8}{'20日':>8}{'5日':>8}{'RSI':>5} {'风险'}")
    for rank, c in enumerate(picks, 1):
        feat = calc_features(load_history(c)); last = feat.iloc[-1]
        rsi = float(last["rsi_14"])
        warn = []
        if rsi >= 80: warn.append("超买")
        if abs(float(last["mom_20"])) >= 0.6: warn.append("透支")
        print(f"{rank:<5}{c:<8}{names.get(c,''):<11}{float(last['close']):>8.2f}"
              f"{mom.get(c,float('nan'))*100:>+7.0f}%{mom20.get(c,float('nan'))*100:>+7.0f}%"
              f"{mom5.get(c,float('nan'))*100:>+7.0f}%{rsi:>5.0f} {'/'.join(warn) if warn else ''}")

    out = {"asof": str(asof.date()), "rule": f"top{args.top} by {lb}d momentum, rebal 5d, 8% trail stop",
           "sector_mom20": sec_mom20, "regime": regime,
           "portfolio": [{"code": c, "name": names.get(c, ""), "mom_lb": float(mom.get(c, float("nan")))} for c in picks]}
    Path("output").mkdir(exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    Path(f"output/momentum_portfolio_{ts}.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n操作要点:")
    print(f"  • 这是换仓日组合: 买入上表{args.top}只等权; 每5个交易日重跑本脚本, 换出跌出名单的、换入新上榜的")
    print("  • 每只设 8% 移动止损(从持有期最高点回落8%即离场), 控制单票尾部风险")
    print(f"  • 板块regime转为'偏弱'(20日动量<-3%)时, 降低总仓位甚至空仓——回测中趋势是收益主来源")
    print("  ⚠ 回测处于半导体牛市, 绝对收益偏乐观; 真实可复用的是高夏普+低回撤, 非保证翻倍。务必执行止损。")
    print(f"\nSaved: output/momentum_portfolio_{ts}.json")


if __name__ == "__main__":
    main()
