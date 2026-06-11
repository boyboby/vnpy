#!/usr/bin/env python3
"""快速预测 - 自动跳过问题股票"""
import warnings, json, joblib, numpy as np, pandas as pd, time, os
warnings.filterwarnings('ignore')
from pathlib import Path
from data_loader import BaostockDataLoader

loader = BaostockDataLoader()
mdir = "models_v14"
xgb = joblib.load(f"{mdir}/xgb_model_optimized.joblib")
lgb = joblib.load(f"{mdir}/lgb_model_optimized.joblib")
scaler = joblib.load(f"{mdir}/scaler_optimized.joblib")
feats = joblib.load(f"{mdir}/feature_cols_optimized.joblib")
with open(f"{mdir}/meta_optimized.json") as f: meta = json.load(f)
rank_ic = meta.get('ensemble_rank_ic', 0.04)
print(f"✅ 模型: XGB RankIC={meta['xgb_rank_ic']:.4f} LGB RankIC={meta['lgb_rank_ic']:.4f}")

with open("zz1000_stocks.txt") as f:
    stocks = [l.strip() for l in f if l.strip()]
print(f"📊 股票: {len(stocks)} 只\n")

def calc(df):
    df=df.copy().sort_values('date')
    c=df['close']
    df['ret_1d']=c.pct_change()
    df['ret_5d']=c.pct_change(5)
    df['ret_10d']=c.pct_change(10)
    for p in [5,10,20,30]:
        df[f'ma_ratio_{p}']=c/(c.rolling(p).mean()+1e-10)
    df['vol_5d']=df['ret_1d'].rolling(5).std()
    df['vol_10d']=df['ret_1d'].rolling(10).std()
    df['vol_20d']=df['ret_1d'].rolling(20).std()
    for p in [6,14]:
        d=c.diff(); gain=d.clip(lower=0).rolling(p).mean(); loss=(-d.clip(upper=0)).rolling(p).mean()
        df[f'rsi_{p}']=100-100/(1+gain/(loss+1e-10))
    e12=c.ewm(span=12,adjust=False).mean(); e26=c.ewm(span=26,adjust=False).mean()
    df['macd']=e12-e26; df['macd_signal']=df['macd'].ewm(span=9,adjust=False).mean()
    df['macd_hist']=df['macd']-df['macd_signal']
    bb_mid=c.rolling(20).mean(); bb_std=c.rolling(20).std()
    df['bb_position']=(c-bb_mid)/(2*bb_std+1e-10); df['bb_width']=(2*bb_std)/(bb_mid+1e-10)
    df['vol_ma_5']=df['volume']/(df['volume'].rolling(5).mean()+1)
    df['vol_ma_20']=df['volume']/(df['volume'].rolling(20).mean()+1)
    df['mom_5']=c/c.shift(5)-1; df['mom_10']=c/c.shift(10)-1
    df['hl_ratio']=(df['high']-df['low'])/(c+1e-10); df['hl_ma5']=df['hl_ratio'].rolling(5).mean()
    df['accel_5']=df['ret_5d']-df['ret_5d'].shift(5)
    if 'turn' in df.columns: df['turn_ratio']=df['turn']/(df['turn'].rolling(5).mean()+1e-10)
    else: df['turn_ratio']=df['vol_ma_20']
    return df

results = []
ok = 0; skip = 0; err = 0
t0 = time.time()
for i,code in enumerate(stocks):
    try:
        df = loader.load_history(code, months=6, use_cache=True)
        if df is None or len(df) < 60: skip += 1; continue
        df = calc(df)
        L = df.iloc[-1]
        X = L[feats].values.reshape(1,-1).astype(float)
        if np.isnan(X).any(): skip += 1; continue
        Xs = scaler.transform(X)
        xp, lp = float(xgb.predict(Xs)[0]), float(lgb.predict(Xs)[0])
        ens = (xp+lp)/2
        score = ens * rank_ic * 100
        s = 'HOLD'
        if score>0.12: s='STRONG_BUY'
        elif score>0.05: s='BUY'
        elif score<-0.05: s='WATCH'
        results.append({
            'code':code, 'pred_10d':ens, 'pred_5d':ens*0.55,
            'xgb':xp, 'lgb':lp, 'score':score, 'action':s,
            'rsi':float(L['rsi_6']), 'ret_5d':float(L['ret_5d']),
            'close':float(L['close']), 'date':str(df['date'].iloc[-1].date()),
        })
        ok += 1
    except Exception as ex:
        err += 1
        if err <= 3: print(f"  ⚠️ {code}: {ex}")
    if (i+1)%40==0: print(f"  进度:{i+1}/{len(stocks)} 成功:{ok} 跳过:{skip} 错误:{err}")

print(f"\n完成: {ok}只 | 跳过:{skip} | 错误:{err} | {time.time()-t0:.1f}秒")

# 排序输出
results.sort(key=lambda x: x['pred_10d'], reverse=True)
from collections import Counter
dist = Counter(r['action'] for r in results)

print(f"\n{'='*55}")
print(f"📊 信号分布")
for a in ['STRONG_BUY','BUY','HOLD','WATCH']:
    print(f"  {'🔥' if a=='STRONG_BUY' else '📈' if a=='BUY' else '➡️' if a=='HOLD' else '👀'} {a}: {dist.get(a,0)}")
print(f"\n🔥 TOP 10:")
for i,r in enumerate(results[:10],1):
    print(f"  {i:2d}. {r['code']:<15} 10日:{r['pred_10d']*100:+.1f}% 5日:{r['pred_5d']*100:+.1f}% 评分:{r['score']:.1f} {r['action']}")

# 保存
Path("output").mkdir(exist_ok=True)
ts = time.strftime("%Y%m%d_%H%M%S")
with open(f"output/predict_{ts}.json","w") as f:
    json.dump(results, f, indent=2, ensure_ascii=False, default=str)
print(f"\n💾 保存: output/predict_{ts}.json")

loader.logout()
