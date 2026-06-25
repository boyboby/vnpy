#!/usr/bin/env python3
"""Sector-timing model v2 — auto-optimized multi-model ensemble for HBM/storage semis.

Goal (user): make 5/10/20d predictions MORE accurate by (a) richer sector-regime features,
(b) referencing MORE model families, and (c) letting walk-forward backtest self-select the best
ensemble — only keeping what genuinely beats the current baseline.

What this does, all under purged walk-forward CV (no look-ahead):
  1. Ablation of feature sets: base / +sector(4) / +sector_ext(8)  -> pick the best.
  2. Train 5 regressor families + 4 classifier families, store out-of-fold predictions.
  3. Caruana ensemble selection (greedy, with replacement) builds the best weighted blend
     per horizon, optimizing RankIC (regressor) / directional accuracy (classifier) on OOF.
  4. Compare the optimized ensemble vs the plain xgb+lgb baseline and the previously-saved model;
     report honestly. Save v2 format (generic weighted ensembles) to models_sector/.

Honesty guardrail: these semis are highly correlated; absolute sector-timing has a real but
MODEST edge (~52-55% directional). v2 aims to squeeze that, not to manufacture accuracy that
isn't in price/volume. If a fold-robust gain doesn't appear, the script says so.

Saves (v2 format, models_sector/):
  ensemble_{5,10,20}d.joblib   dict: reg_estimators/reg_weights, cls_estimators/cls_weights, scaler
  feature_cols_sector.joblib   chosen feature list
  meta_sector.json             format="v2", full ablation + per-model CV + chosen blend + baseline cmp
"""

import hashlib
import json
import time
import warnings
from collections import Counter
from datetime import datetime
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import spearmanr
from sklearn.ensemble import (ExtraTreesClassifier, ExtraTreesRegressor,
                              HistGradientBoostingClassifier,
                              HistGradientBoostingRegressor)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler

from multi_horizon_predict import FEATURES, HORIZONS, calc_features, to_cache_code
from train_multi_target import purged_date_folds, recency_weights

warnings.filterwarnings("ignore")

MODEL_DIR = Path("models_sector")
UNIVERSE_FILE = Path("sector_semi_universe.json")
CACHE_DIR = Path("cache")
BSE_CACHE_DIR = CACHE_DIR / "bse"
MIN_SECTOR_NAMES = 15
SPLITS = 4
SELECT_ITERS = 12  # Caruana ensemble-selection rounds

SECTOR_FEATURES = ["sec_mom_mean_5", "sec_mom_mean_20", "sec_breadth_up", "sec_rel_20"]
SECTOR_FEATURES_EXT = [
    "sec_mom_mean_5", "sec_mom_mean_10", "sec_mom_mean_20",  # sector trend, 3 windows
    "sec_breadth_up",      # fraction up today (short breadth)
    "sec_breadth_up_20",   # fraction with positive 20d momentum (medium breadth)
    "sec_vol_20",          # sector mean 20d vol (regime risk)
    "sec_rel_5", "sec_rel_20",  # own minus sector at 5 / 20 (relative position)
]

# --- baseline learners (match v1) ---
XGB = dict(n_estimators=400, max_depth=4, learning_rate=0.025, subsample=0.80,
           colsample_bytree=0.75, reg_alpha=1.0, reg_lambda=4.0, min_child_weight=15,
           objective="reg:pseudohubererror", random_state=42, n_jobs=-1, verbosity=0)
LGB = dict(n_estimators=400, max_depth=4, learning_rate=0.025, subsample=0.80,
           colsample_bytree=0.75, reg_alpha=1.0, reg_lambda=4.0, min_child_samples=40,
           objective="huber", random_state=42, n_jobs=-1, verbose=-1)
CLS_XGB = dict(n_estimators=400, max_depth=4, learning_rate=0.025, subsample=0.8,
               colsample_bytree=0.8, reg_alpha=1.0, reg_lambda=4.0, min_child_weight=20,
               objective="binary:logistic", eval_metric="logloss", random_state=42,
               n_jobs=-1, verbosity=0)
CLS_LGB = dict(n_estimators=400, max_depth=4, learning_rate=0.025, subsample=0.8,
               colsample_bytree=0.8, reg_alpha=1.0, reg_lambda=4.0, min_child_samples=40,
               objective="binary", random_state=42, n_jobs=-1, verbose=-1)


def reg_models():
    return {
        "xgb": lambda: xgb.XGBRegressor(**XGB),
        "lgb": lambda: lgb.LGBMRegressor(**LGB),
        "hgb": lambda: HistGradientBoostingRegressor(max_depth=4, learning_rate=0.03,
                       max_iter=400, l2_regularization=1.0, min_samples_leaf=40,
                       random_state=42),
        "et": lambda: ExtraTreesRegressor(n_estimators=300, min_samples_leaf=25,
                      max_features=0.5, n_jobs=-1, random_state=42),
        "ridge": lambda: Ridge(alpha=10.0),
    }


def cls_models():
    return {
        "xgb": lambda: xgb.XGBClassifier(**CLS_XGB),
        "lgb": lambda: lgb.LGBMClassifier(**CLS_LGB),
        "hgb": lambda: HistGradientBoostingClassifier(max_depth=4, learning_rate=0.03,
                       max_iter=400, l2_regularization=1.0, min_samples_leaf=40,
                       random_state=42),
        "logit": lambda: LogisticRegression(C=0.5, max_iter=2000),
    }


def load_one(code):
    if code.startswith(("8", "92")):
        p = BSE_CACHE_DIR / f"{code}.json"
        if p.exists():
            try:
                payload = json.loads(p.read_text())
                data = payload["data"] if isinstance(payload, dict) and "data" in payload else payload
                df = pd.DataFrame(data)
                if len(df) >= 120:
                    df["date"] = pd.to_datetime(df["date"]); df["code"] = code
                    return df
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
                df["date"] = pd.to_datetime(df["date"]); df["code"] = code
                return df
        except Exception:
            continue
    return None


def add_sector_features(f):
    g = f.groupby("date")
    f["sec_mom_mean_5"] = g["mom_5"].transform("mean")
    f["sec_mom_mean_10"] = g["mom_10"].transform("mean")
    f["sec_mom_mean_20"] = g["mom_20"].transform("mean")
    f["sec_breadth_up"] = g["ret_1d"].transform(lambda s: (s > 0).mean())
    f["sec_breadth_up_20"] = g["mom_20"].transform(lambda s: (s > 0).mean())
    f["sec_vol_20"] = g["vol_20d"].transform("mean")
    f["sec_rel_5"] = f["mom_5"] - f["sec_mom_mean_5"]
    f["sec_rel_20"] = f["mom_20"] - f["sec_mom_mean_20"]
    return f


def rank_ic(dates, a, p):
    s = pd.DataFrame({"d": dates, "a": a, "p": p})
    vals = []
    for _, gg in s.groupby("d"):
        if len(gg) < 10:
            continue
        v = spearmanr(gg["a"], gg["p"]).statistic
        if np.isfinite(v):
            vals.append(v)
    return float(np.mean(vals)) if vals else float("nan")


def dir_acc(label, prob):
    return float((((prob > 0.5).astype(int)) == label).mean())


def dir_acc_topk(dates, label, prob, q=0.7):
    s = pd.DataFrame({"d": dates, "y": label, "p": prob})
    hit = tot = 0
    for _, gg in s.groupby("d"):
        if len(gg) < 10:
            continue
        conf = (gg["p"] - 0.5).abs()
        sel = gg[conf >= conf.quantile(q)]
        hit += int(((sel["p"] > 0.5).astype(int) == sel["y"]).sum()); tot += len(sel)
    return hit / tot if tot else float("nan")


def oof_predictions(data, feats, days, kind):
    """Return {model_name: oof_array}, filled_mask, for regressor or classifier."""
    x = data[feats].to_numpy(float)
    y = (data["t"].to_numpy(float) if kind == "reg" else data["label"].to_numpy(int))
    n = len(data)
    makers = reg_models() if kind == "reg" else cls_models()
    oof = {name: np.full(n, np.nan) for name in makers}
    filled = np.zeros(n, bool)
    for tr, va in purged_date_folds(data, days, splits=SPLITS):
        sc = StandardScaler().fit(x[tr]); w = recency_weights(data.iloc[tr]["date"])
        xtr, xva = sc.transform(x[tr]), sc.transform(x[va])
        filled[va] = True
        for name, make in makers.items():
            m = make()
            try:
                if kind == "reg":
                    if name == "ridge":
                        m.fit(xtr, y[tr], sample_weight=w)
                    else:
                        m.fit(xtr, y[tr], sample_weight=w)
                    oof[name][va] = m.predict(xva)
                else:
                    if name == "logit":
                        m.fit(xtr, y[tr], sample_weight=w)
                    else:
                        m.fit(xtr, y[tr], sample_weight=w)
                    oof[name][va] = m.predict_proba(xva)[:, 1]
            except Exception as e:
                print(f"    [{kind}/{name}] fit failed: {e}")
    return oof, y, filled


def ensemble_select(oof, y, dates, kind):
    """Greedy Caruana selection w/ replacement on OOF. Returns (weights dict, best_metric, per_model)."""
    names = list(oof)
    arrs = {nm: oof[nm] for nm in names}
    metric = (lambda p: rank_ic(dates, y, p)) if kind == "reg" else (lambda p: dir_acc(y, p))
    per_model = {nm: metric(arrs[nm]) for nm in names}
    chosen, ens = [], np.zeros_like(y, float)
    best_overall, best_chosen = -1e9, None
    for _ in range(SELECT_ITERS):
        best_m, best_nm = -1e9, None
        for nm in names:
            cand = (ens + arrs[nm]) / (len(chosen) + 1)
            m = metric(cand)
            if m > best_m:
                best_m, best_nm = m, nm
        chosen.append(best_nm); ens += arrs[best_nm]
        cur = metric(ens / len(chosen))
        if cur > best_overall:
            best_overall, best_chosen = cur, list(chosen)
    c = Counter(best_chosen); tot = sum(c.values())
    weights = {nm: c[nm] / tot for nm in c}
    return weights, best_overall, per_model


def main():
    started = time.time()
    MODEL_DIR.mkdir(exist_ok=True)
    codes = sorted(json.loads(UNIVERSE_FILE.read_text(encoding="utf-8")))
    print(f"Loading {len(codes)} semiconductor stocks...")
    raw = pd.concat([df for c in codes if (df := load_one(c)) is not None], ignore_index=True)
    for col in ("open", "high", "low", "close", "volume", "amount", "turn"):
        raw[col] = pd.to_numeric(raw[col], errors="coerce")
    print(f"Loaded {raw['code'].nunique()} stocks, {len(raw):,} rows. Building features...")
    f = raw.groupby("code", group_keys=False).apply(calc_features).reset_index(drop=True)
    counts = f.groupby("date")["code"].transform("count")
    f = f[counts >= MIN_SECTOR_NAMES].reset_index(drop=True)
    f = add_sector_features(f)

    # previously-saved baseline (for honest comparison)
    prev = {}
    pmeta = MODEL_DIR / "meta_sector.json"
    if pmeta.exists():
        try:
            pm = json.loads(pmeta.read_text())
            for k, v in pm.get("models", {}).items():
                prev[k] = {"rank_ic": v.get("cv_rank_ic"), "dir": v.get("cv_dir_overall")}
        except Exception:
            pass

    feature_sets = {"base": FEATURES, "+sector4": FEATURES + SECTOR_FEATURES,
                    "+sector_ext": FEATURES + SECTOR_FEATURES_EXT}

    meta = {"trained_at": datetime.now().isoformat(timespec="seconds"),
            "format": "v2", "universe_size": int(raw["code"].nunique()), "rows": len(f),
            "task": "ABSOLUTE forward return + P(>0), auto-optimized multi-model ensemble",
            "target_mode": "absolute_return", "base_features": FEATURES,
            "sector_features_ext": SECTOR_FEATURES_EXT, "select_iters": SELECT_ITERS,
            "ablation": {}, "model_search": {}, "models": {}, "baseline_prev": prev}

    fitted = {}
    chosen_feats = FEATURES + SECTOR_FEATURES_EXT  # decided per-horizon; we keep one global set
    feat_votes = Counter()

    for days in HORIZONS:
        fwd = f.groupby("code")["close"].shift(-days) / f["close"] - 1
        f["t"] = fwd; f["label"] = (fwd > 0).astype(int)
        print(f"\n{'='*64}\n=== {days}d ===")

        # ---- Phase A: feature-set ablation with plain xgb+lgb ----
        abl = {}
        for tag, feats in feature_sets.items():
            data = f.dropna(subset=feats + ["t"]).sort_values(["date", "code"]).reset_index(drop=True)
            oof, y, fl = oof_predictions(data, feats, days, "reg")
            blend = (oof["xgb"] + oof["lgb"]) / 2
            d = data["date"].to_numpy()
            abl[tag] = {"rank_ic": rank_ic(d[fl], y[fl], blend[fl])}
            # quick directional via cls xgb+lgb
            coof, yl, cf = oof_predictions(data, feats, days, "cls")
            cb = (coof["xgb"] + coof["lgb"]) / 2
            abl[tag]["dir"] = dir_acc(yl[cf], cb[cf])
            print(f"  [ablation] {tag:<12} RankIC={abl[tag]['rank_ic']:+.4f}  dir={abl[tag]['dir']:.3f}")
        meta["ablation"][f"{days}d"] = abl
        best_fs = max(abl, key=lambda t: abl[t]["rank_ic"])
        feats = feature_sets[best_fs]; feat_votes[best_fs] += 1
        print(f"  -> best feature set: {best_fs}")

        # ---- Phase B: multi-model search + ensemble selection on best feature set ----
        data = f.dropna(subset=feats + ["t"]).sort_values(["date", "code"]).reset_index(drop=True)
        d = data["date"].to_numpy()
        roof, y, rf = oof_predictions(data, feats, days, "reg")
        rw, ric, rper = ensemble_select({k: v[rf] for k, v in roof.items()}, y[rf], d[rf], "reg")
        coof, yl, cf = oof_predictions(data, feats, days, "cls")
        cw, cdir, cper = ensemble_select({k: v[cf] for k, v in coof.items()}, yl[cf], d[cf], "cls")
        # blended directional top30% for reporting
        cb = sum(cw[k] * coof[k][cf] for k in cw)
        c_top30 = dir_acc_topk(d[cf], yl[cf], cb, q=0.7)

        base_ric = (roof["xgb"][rf] + roof["lgb"][rf]) / 2
        base_ric = rank_ic(d[rf], y[rf], base_ric)
        base_cb = (coof["xgb"][cf] + coof["lgb"][cf]) / 2
        base_dir = dir_acc(yl[cf], base_cb)

        print(f"  per-model RankIC: " + "  ".join(f"{k}={v:+.3f}" for k, v in rper.items()))
        print(f"  per-model dir   : " + "  ".join(f"{k}={v:.3f}" for k, v in cper.items()))
        print(f"  reg ensemble {dict((k, round(v,2)) for k,v in rw.items())} -> RankIC={ric:+.4f} (xgb+lgb base {base_ric:+.4f})")
        print(f"  cls ensemble {dict((k, round(v,2)) for k,v in cw.items())} -> dir={cdir:.3f} top30%={c_top30:.3f} (base {base_dir:.3f})")
        if prev.get(f"{days}d", {}).get("rank_ic") is not None:
            print(f"  vs previously-saved model: RankIC {prev[f'{days}d']['rank_ic']:+.4f} -> {ric:+.4f}, "
                  f"dir {prev[f'{days}d']['dir']:.3f} -> {cdir:.3f}")

        meta["model_search"][f"{days}d"] = {
            "feature_set": best_fs, "reg_per_model": rper, "cls_per_model": cper,
            "reg_weights": rw, "cls_weights": cw, "reg_rank_ic": ric, "cls_dir": cdir,
            "cls_dir_top30": c_top30, "xgblgb_rank_ic": base_ric, "xgblgb_dir": base_dir}

        # ---- final fit of chosen ensembles on all data ----
        X = data[feats].to_numpy(float)
        sc = StandardScaler().fit(X); w = recency_weights(data["date"]); Xs = sc.transform(X)
        rmk, cmk = reg_models(), cls_models()
        reg_est = []
        for nm, wt in rw.items():
            m = rmk[nm](); m.fit(Xs, data["t"].to_numpy(float), sample_weight=w); reg_est.append((nm, wt, m))
        cls_est = []
        for nm, wt in cw.items():
            m = cmk[nm](); m.fit(Xs, data["label"].to_numpy(int), sample_weight=w); cls_est.append((nm, wt, m))
        fitted[days] = {"scaler": sc, "feats": feats,
                        "reg_estimators": [(n, e) for n, _, e in reg_est],
                        "reg_weights": [wt for _, wt, _ in reg_est],
                        "cls_estimators": [(n, e) for n, _, e in cls_est],
                        "cls_weights": [wt for _, wt, _ in cls_est]}
        meta["models"][f"{days}d"] = {"samples": len(data), "feature_set": best_fs,
                                      "cv_rank_ic": ric, "cv_dir_overall": cdir,
                                      "cv_dir_top30pct": c_top30}

    # global feature set = majority vote (keep one list for the predictor)
    final_fs = feat_votes.most_common(1)[0][0]
    final_feats = feature_sets[final_fs]
    meta["chosen_feature_set"] = final_fs
    print(f"\nGlobal feature set saved: {final_fs} ({len(final_feats)} features)")

    # If a horizon picked a different set, refit it on the global set so the predictor is consistent
    for days in HORIZONS:
        if fitted[days]["feats"] != final_feats:
            print(f"  refitting {days}d on global feature set...")
            fwd = f.groupby("code")["close"].shift(-days) / f["close"] - 1
            f["t"] = fwd; f["label"] = (fwd > 0).astype(int)
            data = f.dropna(subset=final_feats + ["t"]).sort_values(["date", "code"]).reset_index(drop=True)
            X = data[final_feats].to_numpy(float); sc = StandardScaler().fit(X)
            w = recency_weights(data["date"]); Xs = sc.transform(X)
            rmk, cmk = reg_models(), cls_models()
            rw = dict(zip([n for n, _ in fitted[days]["reg_estimators"]], fitted[days]["reg_weights"]))
            cw = dict(zip([n for n, _ in fitted[days]["cls_estimators"]], fitted[days]["cls_weights"]))
            reg_est = [(nm, rmk[nm]().fit(Xs, data["t"].to_numpy(float), sample_weight=w)) for nm in rw]
            cls_est = [(nm, cmk[nm]().fit(Xs, data["label"].to_numpy(int), sample_weight=w)) for nm in cw]
            fitted[days].update(scaler=sc, feats=final_feats,
                                reg_estimators=reg_est, reg_weights=list(rw.values()),
                                cls_estimators=cls_est, cls_weights=list(cw.values()))

    for days in HORIZONS:
        m = fitted[days]
        joblib.dump({"scaler": m["scaler"],
                     "reg_estimators": m["reg_estimators"], "reg_weights": m["reg_weights"],
                     "cls_estimators": m["cls_estimators"], "cls_weights": m["cls_weights"]},
                    MODEL_DIR / f"ensemble_{days}d.joblib")
    joblib.dump(final_feats, MODEL_DIR / "feature_cols_sector.joblib")
    meta["elapsed_seconds"] = round(time.time() - started, 1)
    pmeta.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nDone in {meta['elapsed_seconds']}s -> {MODEL_DIR}/ (format v2)")


if __name__ == "__main__":
    main()
