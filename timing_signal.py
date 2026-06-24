#!/usr/bin/env python3
"""Sector-timing ACTION tool (加仓/减仓) for semiconductors, built on the ONLY validated edge.

Honesty first: short-term "which semi beats its peers" is NOT predictable (tested 4 ways, all
~50% OOS — see memory). The one signal that survives walk-forward is sector-level ABSOLUTE
timing (`models_sector/`, ~52-55% directional). So this tool does exactly that and nothing more:

  1. Sector regime  -> overall exposure dial (重仓 / 标准 / 轻仓 / 防守).
  2. Per-stock P(up) from the sector-timing model -> a position action (加仓/持有/减仓/清仓).

It is a RISK / EXPOSURE tool, not a stock picker. The edge is modest; pair with stop-losses.

Usage:
  python3 timing_signal.py                 # current HOLDINGS
  python3 timing_signal.py 688262 300475   # specific codes
"""

import json
import sys
from datetime import datetime
from pathlib import Path

from multi_horizon_predict import HOLDINGS, calc_features, load_history, pct
from predict_sector import (
    compute_sector_context, load_sector_models, predict_sector_timing,
)

UNIVERSE_FILE = Path("sector_semi_universe.json")

# P(up) thresholds -> action. 20d-weighted prob from the sector-timing model.
# Calibrated to the model's modest edge: only act decisively at the tails.
def stock_action(prob, regime_bias):
    """Map weighted P(up) to an action, nudged by sector regime."""
    p = prob + regime_bias  # regime tilts the whole book
    if p >= 0.60:
        return "加仓", "强信号看涨，可加仓"
    if p >= 0.545:
        return "持有偏多", "温和看涨，持有可小幅加"
    if p >= 0.455:
        return "持有/观望", "信号中性，按兵不动"
    if p >= 0.40:
        return "减仓", "偏弱，逢高减仓"
    return "清仓/大幅减", "强信号看跌，规避"


def sector_regime(ctx):
    m20 = ctx["sec_mom_mean_20"]
    breadth = ctx["sec_breadth_up"]
    if m20 > 0.05 and breadth > 0.55:
        return "强势", "重仓", +0.03
    if m20 < -0.03 or breadth < 0.40:
        return "偏弱", "防守(轻仓)", -0.03
    if m20 < 0.0:
        return "中性偏弱", "轻仓", -0.015
    return "中性", "标准仓位", 0.0


def main():
    args = [a for a in sys.argv[1:] if a.isdigit()]
    codes = args if args else list(HOLDINGS)

    sector_models = load_sector_models()
    if not sector_models:
        print("models_sector 未找到，请先运行 train_sector_model.py")
        return

    # names
    names = {}
    for f in ("concept_存储芯片_names.json", "concept_高带宽内存_names.json", "stock_pool_names.json"):
        p = Path(f)
        if p.exists():
            names.update(json.loads(p.read_text(encoding="utf-8")))
    uni = json.loads(UNIVERSE_FILE.read_text(encoding="utf-8")); names.update(uni)

    universe = sorted(uni)
    print(f"计算板块context（{len(universe)}只半导体）...")
    ctx = compute_sector_context(universe)
    regime, exposure, bias = sector_regime(ctx)

    print("=" * 66)
    print(f"半导体板块择时信号   数据日 {ctx['date']}   (基于 models_sector，已验证唯一有效边际)")
    print("=" * 66)
    print(f"板块regime: 【{regime}】  20日均动量 {ctx['sec_mom_mean_20']*100:+.1f}%  "
          f"上涨广度 {ctx['sec_breadth_up']*100:.0f}%")
    print(f"建议总仓位: {exposure}")
    print("-" * 66)

    rows = []
    for code in codes:
        st = predict_sector_timing(code, sector_models, ctx)
        df = load_history(code)
        if st is None or df is None:
            print(f"{code} {names.get(code,'')}: 数据不足，跳过")
            continue
        feat = calc_features(df); last = feat.iloc[-1]
        action, note = stock_action(st["prob_up"], bias)
        rows.append((code, names.get(code, ""), float(last["close"]), st, action, note, last))

    rows.sort(key=lambda r: r[3]["prob_up"], reverse=True)
    for code, name, close, st, action, note, last in rows:
        h = st["horizons"]
        print(f"\n{code} {name}  现价 {close:.2f}")
        print(f"  板块择时 P(上涨): 5d {h['5d']['prob_up']:.2f} | 10d {h['10d']['prob_up']:.2f} | "
              f"20d {h['20d']['prob_up']:.2f}  → 综合 {st['prob_up']:.2f}")
        print(f"  预期绝对收益: 5d {pct(h['5d']['abs_return'])} | 20d {pct(h['20d']['abs_return'])}")
        print(f"  ➤ 动作: 【{action}】 {note}")
        # risk context for stop-loss discipline
        rsi = float(last["rsi_14"]); mom20 = float(last["mom_20"]) * 100
        warn = []
        if rsi >= 78: warn.append(f"RSI {rsi:.0f} 超买")
        if abs(mom20) >= 40: warn.append(f"20日动量 {mom20:+.0f}% 透支")
        if warn:
            print(f"  ⚠ 风控: {'; '.join(warn)}（务必设止损）")

    print("\n" + "=" * 66)
    print("说明: 这是仓位/择时工具，非选股。板块regime定总仓位，个股P(上涨)定动作。")
    print("边际微弱(方向~52-55%)，必须配合止损纪律使用；不预测单日涨跌。")


if __name__ == "__main__":
    main()
