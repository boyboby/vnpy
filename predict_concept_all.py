#!/usr/bin/env python3
"""Predict EVERY stock in the HBM + storage-chip concepts — including main-board names.

Why this exists: predict_sector.py only scores the 创业板/科创板/北交所 members (the boards the
models were trained on) and silently skips ~41 main-board concept stocks (兆易创新/北方华创/
紫光国微/通富微电/长电科技 …). The user wants the WHOLE concept pool scored.

What it does:
  1. Merge the 高带宽内存 + 存储芯片 concept name maps (115 codes).
  2. Ensure each code has fresh daily data to --end-date (fetch main-board via Eastmoney→Sina).
  3. Score each with BOTH the general model (cross-sectional excess / 选股向) and the semiconductor
     sector-timing v2 ensemble (绝对涨跌 P(up)).

HONESTY: models are trained on 创/科/北 only. Main-board (沪/深主板) predictions are EXTRAPOLATION
— same sector, same technical features, but a distribution the model never trained on. They are
flagged 外推 and should be trusted less than the native-board scores.

Usage: python3 predict_concept_all.py [--end-date YYYYMMDD]
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import pandas as pd

from multi_horizon_predict import (
    HORIZONS, load_direction_models, load_history, load_horizon_weights,
    load_models, load_momentum_models, pct, predict_one,
)
from predict_sector import (
    compute_sector_context, load_sector_models, predict_sector_timing,
)
from sentiment_overlay import load_sentiment_context
from update_pool_data import fetch_history, fetch_sina_history, save_standard_cache

UNIVERSE_FILE = Path("sector_semi_universe.json")


def board(code):
    if code.startswith(("300", "301")):
        return "创业板"
    if code.startswith("688"):
        return "科创板"
    if code.startswith(("8", "92", "43", "87")):
        return "北交所"
    if code.startswith(("600", "601", "603", "605")):
        return "沪主板"
    if code.startswith(("000", "001", "002", "003")):
        return "深主板"
    return "其他"


def modelable(code):
    return code.startswith(("30", "688", "8", "92"))


def ensure_data(code, end_date):
    """Ensure `code` has >=40 cached bars FRESH to end_date; fetch (Eastmoney→Sina) if missing/stale.

    update_pool_data only refreshes the 创/科/北 pool, so main-board concept members go stale —
    we re-fetch whenever the cached latest bar is older than end_date.
    """
    df = load_history(code)
    target = pd.Timestamp(end_date)
    if df is not None and len(df) >= 40 and pd.Timestamp(df["date"].iloc[-1]) >= target:
        return True
    for fetch in (lambda: fetch_history(code, "20240101", end_date),
                  lambda: fetch_sina_history(code, "20240101", end_date)):
        try:
            recs = fetch()
            if recs:
                save_standard_cache(code, recs)
                return True
        except Exception:
            continue
    # fall back to whatever stale data we have rather than dropping the name
    return df is not None and len(df) >= 40


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--end-date", default=datetime.now().strftime("%Y%m%d"))
    args = ap.parse_args()

    hbm = json.loads(Path("concept_高带宽内存_names.json").read_text(encoding="utf-8"))
    sto = json.loads(Path("concept_存储芯片_names.json").read_text(encoding="utf-8"))
    names, tags = {}, {}
    for c, n in hbm.items():
        names[c] = n; tags.setdefault(c, set()).add("HBM")
    for c, n in sto.items():
        names[c] = n; tags.setdefault(c, set()).add("存储")
    codes = sorted(names)
    print(f"概念合计 {len(codes)} 只 (HBM {len(hbm)} + 存储 {len(sto)} 去重)")

    # Refresh data: native (创/科/北) codes are kept fresh by update_pool_data, but main-board
    # members are NOT in that pool, so always refresh them (+ any missing native ones) to end_date.
    target = pd.Timestamp(args.end_date)

    def stale(c):
        df = load_history(c)
        return df is None or len(df) < 40 or pd.Timestamp(df["date"].iloc[-1]) < target

    to_fetch = [c for c in codes if (not modelable(c)) or stale(c)]
    if to_fetch:
        print(f"刷新 {len(to_fetch)} 只数据(主板+缺失/过期)到 {args.end_date}...")
        ok = 0
        with ThreadPoolExecutor(max_workers=8) as ex:
            futs = {ex.submit(ensure_data, c, args.end_date): c for c in to_fetch}
            for f in as_completed(futs):
                ok += int(f.result())
        print(f"  刷新成功 {ok}/{len(to_fetch)}")

    models = load_models()
    dir_models = load_direction_models()
    mom_models = load_momentum_models()
    sector_models = load_sector_models()
    weights = load_horizon_weights()
    ctx = load_sentiment_context()

    universe = sorted(json.loads(UNIVERSE_FILE.read_text(encoding="utf-8")))
    print(f"计算板块context（{len(universe)}只半导体）...")
    sector_ctx = compute_sector_context(universe)
    regime = ("强势" if sector_ctx["sec_mom_mean_20"] > 0.05 else
              "偏弱" if sector_ctx["sec_mom_mean_20"] < -0.02 else "中性")
    print(f"板块regime @ {sector_ctx['date']} (n={sector_ctx['n']}): "
          f"20日均动量={sector_ctx['sec_mom_mean_20']*100:+.1f}%  "
          f"上涨广度={sector_ctx['sec_breadth_up']*100:.0f}%  -> {regime}\n")

    results, skipped = [], []
    for c in codes:
        r = predict_one(c, models, names, weights, ctx, sector="存储芯片/HBM",
                        direction_models=dir_models, momentum_models=mom_models)
        if not r:
            skipped.append(c)
            continue
        r["board"] = board(c)
        r["extrapolated"] = not modelable(c)
        r["_concepts"] = "+".join(sorted(tags[c], reverse=True))
        if sector_models:
            r["sector_timing"] = predict_sector_timing(c, sector_models, sector_ctx)
        results.append(r)

    # rank: native-board first by composite, then extrapolated main-board
    results.sort(key=lambda x: (x["extrapolated"], -x["composite_return"]))

    out = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "concepts": ["高带宽内存(BK1152)", "存储芯片(BK1137)"],
        "pool_size": len(codes), "predicted": len(results), "skipped": skipped,
        "sector_regime": {**sector_ctx, "date": str(sector_ctx["date"])},
        "ranked": results,
    }
    Path("output").mkdir(exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    outpath = Path(f"output/concept_all_prediction_{ts}.json")
    outpath.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    def dump(rows, title):
        print(f"\n{title}")
        print(f"{'#':<3}{'代码':<8}{'名称':<11}{'板块':<6}{'收盘':>9}{'综合超额':>9} {'向':<3}"
              f"│ {'板块择时(绝对)'}")
        for i, x in enumerate(rows, 1):
            st = x.get("sector_timing")
            ag = "✓" if x.get("horizon_agreement") else " "
            if st:
                h = st["horizons"]
                stcol = (f"{st['call']} P={st['prob_up']:.2f} "
                         f"5d{pct(h['5d']['abs_return'])} 20d{pct(h['20d']['abs_return'])}")
            else:
                stcol = "-"
            print(f"{i:<3}{x['code']:<8}{x['name']:<11}{x['board']:<6}{x['close']:>9.2f}"
                  f"{pct(x['composite_return']):>9} {x.get('direction_call','?'):<1}{ag} │ {stcol}")

    native = [x for x in results if not x["extrapolated"]]
    extra = [x for x in results if x["extrapolated"]]
    dump(native, f"=== 原生板块(创/科/北) {len(native)}只 — 模型直接训练，可信度高 ===")
    if extra:
        extra.sort(key=lambda x: -x["composite_return"])
        dump(extra, f"=== 主板 {len(extra)}只 — ⚠外推(模型未训练该板块，仅供参考) ===")
    if skipped:
        print(f"\n数据不足跳过 {len(skipped)} 只: {', '.join(skipped)}")
    print(f"\nSaved: {outpath}")
    print("\n说明: 综合超额/向 = 通用模型(选股排名); 板块择时 = 半导体专属v2集成(绝对涨跌P(up))。"
          "主板为外推结果，权重应低于原生板块。")


if __name__ == "__main__":
    main()
