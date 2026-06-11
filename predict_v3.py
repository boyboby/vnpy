#!/usr/bin/env python3
"""v3.0 预测脚本 — 使用截面特征+Stacking模型"""
import json, joblib, numpy as np, pandas as pd, time, os, warnings
warnings.filterwarnings('ignore')
from pathlib import Path
from data_loader import BaostockDataLoader

loader = BaostockDataLoader()
mdir = "models_v14"
feature_cols = joblib.load(f"{mdir}/feature_cols_v3.joblib")
xgb_m = joblib.load(f"{mdir}/xgb_v3.joblib")
lgb_m = joblib.load(f"{mdir}/lgb_v3.joblib")
scaler = joblib.load(f"{mdir}/scaler_v3.joblib")
meta = joblib.load(f"{mdir}/meta_model_v3.joblib")
cat_available = os.path.exists(f"{mdir}/cat_v3.joblib")
if cat_available: cat_m = joblib.load(f"{mdir}/cat_v3.joblib")
print(f"✅ v3.0模型: 截面特征+Stacking | 特征:{len(feature_cols)} | CatBoost:{'✅' if cat_available else '❌'}")

def calc_features(df):
    g = df.copy().sort_values('date')
    c = g['close']; h = g['high']; l = g['low']; v = g['volume']
    g['ret_1d'] = c.pct_change(); g['ret_5d'] = c.pct_change(5)
    g['ret_10d'] = c.pct_change(10); g['ret_20d'] = c.pct_change(20)
    for p in [5,10,20,30]: g[f'ma_ratio_{p}'] = c/(c.rolling(p).mean()+1e-10)
    g['vol_5d'] = g['ret_1d'].rolling(5).std()
    g['vol_10d'] = g['ret_1d'].rolling(10).std()
    g['vol_20d'] = g['ret_1d'].rolling(20).std()
    for p in [6,14]:
        d = c.diff(); gain = d.clip(lower=0).rolling(p).mean(); loss = (-d.clip(upper=0)).rolling(p).mean()
        g[f'rsi_{p}'] = 100-100/(1+gain/(loss+1e-10))
    e12 = c.ewm(12,adjust=False).mean(); e26 = c.ewm(26,adjust=False).mean()
    g['macd'] = e12-e26; g['macd_signal'] = g['macd'].ewm(9,adjust=False).mean()
    g['macd_hist'] = g['macd']-g['macd_signal']
    bb_mid = c.rolling(20).mean(); bb_std = c.rolling(20).std()
    g['bb_position'] = (c-bb_mid)/(2*bb_std+1e-10); g['bb_width'] = 2*bb_std/(bb_mid+1e-10)
    g['vol_ma_5'] = v/(v.rolling(5).mean()+1); g['vol_ma_20'] = v/(v.rolling(20).mean()+1)
    g['mom_5'] = c/c.shift(5)-1; g['mom_10'] = c/c.shift(10)-1
    g['accel'] = g['ret_5d']-g['ret_5d'].shift(5)
    g['turn_ratio'] = g['vol_ma_20']
    return g

def add_cross_sectional(df):
    df['ret_5d_pct'] = df['ret_5d'].rank(pct=True)
    df['ret_10d_pct'] = df['ret_10d'].rank(pct=True)
    df['ret_20d_pct'] = df['ret_20d'].rank(pct=True)
    df['vol_20d_pct'] = df['vol_20d'].rank(pct=True)
    df['mom_5_pct'] = df['mom_5'].rank(pct=True)
    df['mom_10_pct'] = df['mom_10'].rank(pct=True)
    df['vol_ratio_pct'] = df['vol_ma_20'].rank(pct=True)
    df['rsi_6_pct'] = df['rsi_6'].rank(pct=True)
    df['sharpe_5d'] = df['ret_5d']/(df['vol_20d']+1e-10)
    df['sharpe_pct'] = df['sharpe_5d'].rank(pct=True)
    df['ret_vol_ratio'] = df['ret_10d']/(df['hl_ratio'].rolling(5).mean()+1e-10) if 'hl_ratio' in df.columns else 0
    df['ret_vol_pct'] = df['ret_vol_ratio'].rank(pct=True)
    return df

def predict_single(code):
    df = loader.load_history(code, 6, use_cache=True)
    if df is None or len(df) < 60: return None
    df = calc_features(df)
    df = add_cross_sectional(df)
    L = df.iloc[-1]
    X = L[feature_cols].values.reshape(1,-1).astype(float)
    if np.isnan(X).any(): return None
    Xs = scaler.transform(X)
    xp = xgb_m.predict(Xs)[0]; lp = lgb_m.predict(Xs)[0]
    base = [xp, lp]
    if cat_available: base.append(cat_m.predict(Xs)[0])
    base_arr = np.array(base).reshape(1,-1)
    ens = meta.predict(base_arr)[0]
    score = ens * 100 * 0.3
    act = 'HOLD'; 
    if score>0.12: act='STRONG_BUY'
    elif score>0.05: act='BUY'
    elif score<-0.05: act='WATCH'
    return {'code':code, 'pred_10d':float(ens), 'pred_5d':float(ens*0.55),
            'xgb':float(xp), 'lgb':float(lp), 'ensemble':float(ens),
            'score':float(score), 'action':act, 'close':float(L['close']),
            'rsi':float(L['rsi_6']), 'date':str(df['date'].iloc[-1].date())}

# 批量预测
with open('zz1000_stocks.txt') as f:
    stocks = [l.strip() for l in f if l.strip()]
print(f'📊 预测 {len(stocks)} 只...')

results = []; ok = skip = err = 0
for code in stocks:
    try:
        r = predict_single(code)
        if r: results.append(r); ok += 1
        else: skip += 1
    except: err += 1

results.sort(key=lambda x: x['pred_10d'], reverse=True)

from collections import Counter
dist = Counter(r['action'] for r in results)

print(f'完成:{ok} 跳过:{skip} 错误:{err}\n')
for a in ['STRONG_BUY','BUY','HOLD','WATCH']:
    emoji = '🔥' if 'STRONG' in a else '📈' if 'BUY' in a else '➡️' if 'HOLD' in a else '👀'
    print(f'  {emoji} {a}: {dist.get(a,0)}')

print(f'\n🔥 TOP 10 (10日预期):')
for i,r in enumerate(results[:10],1):
    print(f'  {i:2d}. {r["code"]:<15} 10日:{r["pred_10d"]*100:+.1f}% 5日:{r["pred_5d"]*100:+.1f}% 评分:{r["score"]:.1f} {r["action"]}')

# 保存
ts = time.strftime('%Y%m%d_%H%M%S')
Path('output').mkdir(exist_ok=True)
with open(f'output/predict_v3_{ts}.json','w') as f:
    json.dump(results, f, indent=2, ensure_ascii=False, default=str)
print(f'\n💾 output/predict_v3_{ts}.json')
loader.logout()
