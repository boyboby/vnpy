#!/usr/bin/env python3
"""Combined HBM + storage-chip prediction with the semiconductor SECTOR-TIMING overlay.

Two complementary signals per stock:
  1. General model (cross-sectional excess vs whole pool) -> ranks which semis to pick.
     This is the proven ranking tool (RankIC ~0.07-0.10); intra-sector ranking can't beat it.
  2. Sector-timing model (models_sector/, absolute return + P(>0) with sector-regime features)
     -> answers "is this stock likely to rise in absolute terms?", i.e. sector timing. Validated
     to beat base on the semi universe (20d RankIC 0.011->0.049, dir 0.487->0.520).

Sector-regime features are cross-sectional, so we compute the latest-date sector aggregates
across the full semiconductor universe before predicting each member.
"""

import hashlib
import json
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from multi_horizon_predict import (
    FEATURES, HORIZONS, calc_features, load_direction_models, load_history,
    load_horizon_weights, load_models, load_momentum_models, market_name, pct,
    predict_one, to_cache_code,
)
from sentiment_overlay import load_sentiment_context

SECTOR_MODEL_DIR = Path("models_sector")
UNIVERSE_FILE = Path("sector_semi_universe.json")
SECTOR_FEATURES = ["sec_mom_mean_5", "sec_mom_mean_20", "sec_breadth_up", "sec_rel_20"]


def load_sector_models():
    meta = SECTOR_MODEL_DIR / "meta_sector.json"
    if not meta.exists():
        return None
    m = json.loads(meta.read_text(encoding="utf-8"))
    models = {"meta": m, "format": m.get("format", "v1"),
              "features": joblib.load(SECTOR_MODEL_DIR / "feature_cols_sector.joblib")}
    if models["format"] == "v2":
        for days in HORIZONS:
            models[days] = joblib.load(SECTOR_MODEL_DIR / f"ensemble_{days}d.joblib")
    else:
        for days in HORIZONS:
            models[days] = {
                "xgb": joblib.load(SECTOR_MODEL_DIR / f"xgb_{days}d.joblib"),
                "lgb": joblib.load(SECTOR_MODEL_DIR / f"lgb_{days}d.joblib"),
                "scaler": joblib.load(SECTOR_MODEL_DIR / f"scaler_{days}d.joblib"),
                "dir_xgb": joblib.load(SECTOR_MODEL_DIR / f"dir_xgb_{days}d.joblib"),
                "dir_lgb": joblib.load(SECTOR_MODEL_DIR / f"dir_lgb_{days}d.joblib"),
                "dir_scaler": joblib.load(SECTOR_MODEL_DIR / f"dir_scaler_{days}d.joblib"),
            }
    return models


def compute_sector_context(universe_codes):
    """Latest-date sector aggregates across the semi universe (covers v1 + v2 ext features)."""
    latest_rows = []
    for code in universe_codes:
        df = load_history(code)
        if df is None or len(df) < 40:
            continue
        df = calc_features(df)
        row = df.iloc[-1]
        if pd.isna(row.get("mom_20")) or pd.isna(row.get("mom_5")) or pd.isna(row.get("ret_1d")):
            continue
        latest_rows.append({"code": code, "date": pd.Timestamp(row["date"]).date(),
                            "mom_5": float(row["mom_5"]), "mom_10": float(row.get("mom_10", np.nan)),
                            "mom_20": float(row["mom_20"]), "ret_1d": float(row["ret_1d"]),
                            "vol_20d": float(row.get("vol_20d", np.nan))})
    frame = pd.DataFrame(latest_rows)
    # use the dominant latest date for a coherent cross-section
    dom = frame["date"].mode().iloc[0]
    cs = frame[frame["date"] == dom]
    return {
        "date": dom,
        "n": len(cs),
        "sec_mom_mean_5": float(cs["mom_5"].mean()),
        "sec_mom_mean_10": float(cs["mom_10"].mean()),
        "sec_mom_mean_20": float(cs["mom_20"].mean()),
        "sec_breadth_up": float((cs["ret_1d"] > 0).mean()),
        "sec_breadth_up_20": float((cs["mom_20"] > 0).mean()),
        "sec_vol_20": float(cs["vol_20d"].mean()),
    }


def _build_feature_values(latest, feats, sector_ctx):
    """Assemble the model's feature vector from a stock's latest bar + sector context."""
    base = latest[FEATURES].to_dict()
    mom_5 = float(latest["mom_5"]); mom_20 = float(latest["mom_20"])
    sec = {
        "sec_mom_mean_5": sector_ctx["sec_mom_mean_5"],
        "sec_mom_mean_10": sector_ctx.get("sec_mom_mean_10", np.nan),
        "sec_mom_mean_20": sector_ctx["sec_mom_mean_20"],
        "sec_breadth_up": sector_ctx["sec_breadth_up"],
        "sec_breadth_up_20": sector_ctx.get("sec_breadth_up_20", np.nan),
        "sec_vol_20": sector_ctx.get("sec_vol_20", np.nan),
        "sec_rel_5": mom_5 - sector_ctx["sec_mom_mean_5"],
        "sec_rel_20": mom_20 - sector_ctx["sec_mom_mean_20"],
    }
    base.update(sec)
    return np.array([[base[f] for f in feats]], dtype=float)


def predict_sector_timing(code, sector_models, sector_ctx):
    """Absolute-return + P(up) sector-timing prediction for one semi stock (v1 or v2 ensemble)."""
    df = load_history(code)
    if df is None or len(df) < 40:
        return None
    df = calc_features(df)
    latest = df.iloc[-1]
    feats = sector_models["features"]
    values = _build_feature_values(latest, feats, sector_ctx)
    if not np.isfinite(values).all():
        return None
    out = {}
    for days in HORIZONS:
        m = sector_models[days]
        if sector_models.get("format") == "v2":
            rs = m["scaler"].transform(values)
            ret = sum(w * float(est.predict(rs)[0])
                      for (nm, est), w in zip(m["reg_estimators"], m["reg_weights"]))
            prob = sum(w * float(est.predict_proba(rs)[0, 1])
                       for (nm, est), w in zip(m["cls_estimators"], m["cls_weights"]))
        else:
            rs = m["scaler"].transform(values)
            ret = 0.5 * float(m["xgb"].predict(rs)[0]) + 0.5 * float(m["lgb"].predict(rs)[0])
            ds = m["dir_scaler"].transform(values)
            prob = 0.5 * float(m["dir_xgb"].predict_proba(ds)[0, 1]) + 0.5 * float(m["dir_lgb"].predict_proba(ds)[0, 1])
        out[f"{days}d"] = {"abs_return": ret, "prob_up": prob}
    weights = {5: 0.25, 10: 0.35, 20: 0.40}
    prob_w = sum(out[f"{d}d"]["prob_up"] * weights[d] for d in HORIZONS)
    return {"horizons": out, "prob_up": prob_w, "call": "看涨" if prob_w > 0.5 else "看跌",
            "conviction": abs(prob_w - 0.5) * 2}


def main():
    hbm = json.loads(Path("concept_高带宽内存_names.json").read_text(encoding="utf-8"))
    sto = json.loads(Path("concept_存储芯片_names.json").read_text(encoding="utf-8"))
    names, tags = {}, {}
    for c, n in hbm.items():
        names[c] = n; tags.setdefault(c, set()).add("HBM")
    for c, n in sto.items():
        names[c] = n; tags.setdefault(c, set()).add("存储")
    target = {c: n for c, n in names.items() if c.startswith(("30", "688", "8", "92"))}

    models = load_models()
    dir_models = load_direction_models()
    mom_models = load_momentum_models()
    sector_models = load_sector_models()
    weights = load_horizon_weights()
    ctx = load_sentiment_context()

    universe = sorted(json.loads(UNIVERSE_FILE.read_text(encoding="utf-8")))
    print(f"Computing sector context over {len(universe)} semi stocks...")
    sector_ctx = compute_sector_context(universe)
    regime = ("强势" if sector_ctx["sec_mom_mean_20"] > 0.05 else
              "偏弱" if sector_ctx["sec_mom_mean_20"] < -0.02 else "中性")
    print(f"板块regime @ {sector_ctx['date']} (n={sector_ctx['n']}): "
          f"20日均动量={sector_ctx['sec_mom_mean_20']*100:+.1f}%  "
          f"上涨广度={sector_ctx['sec_breadth_up']*100:.0f}%  -> {regime}\n")

    results = []
    for c, n in target.items():
        r = predict_one(c, models, target, weights, ctx, sector="存储芯片/HBM",
                        direction_models=dir_models, momentum_models=mom_models)
        if not r:
            continue
        r["_concepts"] = "+".join(sorted(tags[c], reverse=True))
        if sector_models:
            r["sector_timing"] = predict_sector_timing(c, sector_models, sector_ctx)
        results.append(r)
    results.sort(key=lambda x: x["composite_return"], reverse=True)

    out = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "concepts": ["高带宽内存(BK1152)", "存储芯片(BK1137)"],
        "sector_regime": {**sector_ctx, "date": str(sector_ctx["date"])},
        "predicted": len(results),
        "ranked": results,
    }
    Path("output").mkdir(exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    Path(f"output/sector_combined_prediction_{ts}.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"{'#':<3}{'代码':<8}{'名称':<11}{'收盘':>8}{'综合超额':>9} {'选股向':<5}"
          f"{'│ 板块择时(绝对)':<16}{'概念'}")
    for i, x in enumerate(results, 1):
        ag = "✓" if x.get("horizon_agreement") else " "
        st = x.get("sector_timing")
        if st:
            h = st["horizons"]
            stcol = (f"{st['call']} P={st['prob_up']:.2f} "
                     f"5d{pct(h['5d']['abs_return'])} 20d{pct(h['20d']['abs_return'])}")
        else:
            stcol = "-"
        print(f"{i:<3}{x['code']:<8}{x['name']:<11}{x['close']:>8.2f}"
              f"{pct(x['composite_return']):>9} {x.get('direction_call','?'):<2}{ag} "
              f"│ {stcol:<14} {x['_concepts']}")
    print(f"\nSaved: output/sector_combined_prediction_{ts}.json")
    print("\n说明: 综合超额/选股向 = 通用模型(板块内排名,选谁); "
          "板块择时 = 半导体专属模型(绝对涨跌,买不买)。两者共振更可靠。")


if __name__ == "__main__":
    main()
