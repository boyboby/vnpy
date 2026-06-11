#!/usr/bin/env python3
"""高带宽内存(HBM)概念股筛选+预测"""
import os, sys, json, time, warnings
warnings.filterwarnings('ignore')
os.environ['PYTHONWARNINGS'] = 'ignore'
for k in ['http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY']:
    os.environ.pop(k, None)
os.environ['no_proxy'] = '*'

import requests, pandas as pd, numpy as np
session = requests.Session()
session.headers.update({'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36'})

PROJECT = "/Users/felix/Library/Mobile Documents/com~apple~CloudDocs/Dev/vnpy"
os.chdir(PROJECT)

# Step 1: 获取高带宽内存概念股
print('📡 获取高带宽内存概念股...')
UT = "bd1d9ddb04089700cf9c27f6f7426281"
stocks = set()
for page in [1, 2]:
    resp = session.get('https://push2.eastmoney.com/api/qt/clist/get', params={
        'pn': page, 'pz': 200, 'po': 1, 'np': 1, 'ut': UT,
        'fltt': 2, 'invt': 2, 'fid': 'f3',
        'fs': 'b:BK1152+f:!50', 'fields': 'f12,f14'
    }, timeout=15)
    data = resp.json()
    if data.get('rc') == 0 and data.get('data') and data['data'].get('diff'):
        for item in data['data']['diff']:
            stocks.add(item['f12'])
    time.sleep(0.5)

print(f'  ✅ 高带宽内存: {len(stocks)} 只')

# Step 2: 与股票池取交集(创业+科创+北交所)
with open('full_stock_pool.txt') as f:
    pool = set()
    for line in f:
        line = line.strip()
        if not line or 'ST' in line.upper(): continue
        code = line.split('\t')[0].replace('sh.', '').replace('sz.', '')
        pool.add(code)

hbm_pool = sorted(stocks & pool)
print(f'  📊 股票池中HBM概念: {len(hbm_pool)} 只')
print(f'  代码: {hbm_pool}')

# Step 3: 更新数据
print(f'\n📥 更新数据到今日...')
from data_loader import BaostockDataLoader
loader = BaostockDataLoader(cache_dir='./cache')

def to_bs(c):
    return f'sh.{c}' if c.startswith(('68','92','8')) else f'sz.{c}'

for code in hbm_pool:
    bs_code = to_bs(code)
    df = loader.incremental_update(bs_code, months=6)
    date_str = str(df['date'].iloc[-1].date()) if df is not None and len(df) > 0 else 'N/A'
    print(f'  {code}: {date_str} ({len(df) if df is not None else 0}条)')
loader.logout()

# Step 4: 预测
print(f'\n🔮 预测 {len(hbm_pool)} 只...')
import joblib
xgb = joblib.load('models_v14/xgb_model_optimized.joblib')
lgb = joblib.load('models_v14/lgb_model_optimized.joblib')
sc = joblib.load('models_v14/scaler_optimized.joblib')
feat = joblib.load('models_v14/feature_cols_optimized.joblib')
with open('models_v14/meta_optimized.json') as f:
    meta = json.load(f)

predict_loader = BaostockDataLoader(cache_dir='./cache')

def calc_features(df):
    df = df.copy().sort_values('date')
    c = df['close']
    df['ret_1d']=c.pct_change(); df['ret_5d']=c.pct_change(5); df['ret_10d']=c.pct_change(10)
    for p in [5,10,20,30]: df[f'ma_ratio_{p}']=c/(c.rolling(p).mean()+1e-10)
    df['vol_5d']=df['ret_1d'].rolling(5).std(); df['vol_10d']=df['ret_1d'].rolling(10).std(); df['vol_20d']=df['ret_1d'].rolling(20).std()
    for p in [6,14]:
        d=c.diff(); gain=d.clip(lower=0).rolling(p).mean(); loss=(-d.clip(upper=0)).rolling(p).mean()
        df[f'rsi_{p}']=100-100/(1+gain/(loss+1e-10))
    e12=c.ewm(span=12,adjust=False).mean(); e26=c.ewm(span=26,adjust=False).mean()
    df['macd']=e12-e26; df['macd_signal']=df['macd'].ewm(span=9,adjust=False).mean(); df['macd_hist']=df['macd']-df['macd_signal']
    bb_mid=c.rolling(20).mean(); bb_std=c.rolling(20).std()
    df['bb_position']=(c-bb_mid)/(2*bb_std+1e-10); df['bb_width']=(2*bb_std)/(bb_mid+1e-10)
    df['vol_ma_5']=df['volume']/(df['volume'].rolling(5).mean()+1); df['vol_ma_20']=df['volume']/(df['volume'].rolling(20).mean()+1)
    df['mom_5']=c/c.shift(5)-1; df['mom_10']=c/c.shift(10)-1
    df['hl_ratio']=(df['high']-df['low'])/(c+1e-10); df['hl_ma5']=df['hl_ratio'].rolling(5).mean()
    df['accel_5']=df['ret_5d']-df['ret_5d'].shift(5)
    df['turn_ratio']=df['turn']/(df['turn'].rolling(5).mean()+1e-10) if 'turn' in df.columns else df['vol_ma_20']
    return df

results = []
for code in sorted(hbm_pool):
    try:
        bs = to_bs(code)
        df = predict_loader.load_history(bs, months=6, use_cache=True)
        if df is None or len(df) < 30: continue
        df = calc_features(df)
        X = df[feat].iloc[-1:].values
        if np.isnan(X).any(): continue
        X_s = sc.transform(X)
        xgb_p, lgb_p = xgb.predict(X_s)[0], lgb.predict(X_s)[0]
        ens = (xgb_p+lgb_p)/2
        score = ens*meta.get('ensemble_rank_ic',0.04)*100
        action = 'STRONG_BUY' if score>0.08 else ('BUY' if score>0.03 else ('WATCH' if score<-0.03 else 'HOLD'))
        
        c_vals = df['close']
        results.append({
            'code': code,
            'pred_5d': round(float(ens)*100,2),
            'score': round(float(score),4),
            'action': action,
            'close': float(c_vals.iloc[-1]),
            'date': str(df['date'].iloc[-1].date()),
            'rsi6': round(float(df['rsi_6'].iloc[-1]),1),
            'ret5': round(float(df['ret_5d'].iloc[-1])*100,1),
            'vol': round(float(df['vol_20d'].iloc[-1])*np.sqrt(252)*100,1),
        })
    except: pass

predict_loader.logout()

results.sort(key=lambda x: x['pred_5d'], reverse=True)

print(f'\n{"="*65}')
print(f'🔥 高带宽内存(HBM)概念 - TOP 推荐')
print(f'{"="*65}')

for i, r in enumerate(results):
    mkt = '北交' if r['code'].startswith(('8','92')) else ('科创' if r['code'].startswith('688') else '创业')
    emoji = '🔥' if r['action'] in ('STRONG_BUY','BUY') else '  '
    print(f'{emoji} {i+1:2d}. [{mkt}] {r["code"]:<8} 预测收益 {r["pred_5d"]:>+6.2f}% | 评分 {r["score"]:.4f} | {r["action"]:<12} | ¥{r["close"]:.2f} | RSI {r["rsi6"]} | 近5日 {r["ret5"]:+.1f}%')

# TOP 3 详细
top3 = results[:3]
print(f'\n{"="*65}')
print('🏆 最值得买入的 3 只 HBM 概念股')
print(f'{"="*65}')
for i, r in enumerate(top3, 1):
    mkt = '北交所' if r['code'].startswith(('8','92')) else ('科创板' if r['code'].startswith('688') else '创业板')
    print(f'''
  🥇 第{i}推荐: {r["code"]} [{mkt}]
  {"─"*45}
  📈 预测5日收益: {r["pred_5d"]:+.2f}%
  📊 综合评分:    {r["score"]}
  🎯 交易信号:    {r["action"]}
  💰 最新收盘价:  {r["close"]:.2f}
  📅 数据日期:    {r["date"]}
  📉 RSI(6):      {r["rsi6"]}
  📈 近5日涨幅:   {r["ret5"]:+.1f}%
  🌊 年化波动:    {r["vol"]:.1f}%
''')

print(f'{"="*65}')
print(f'✅ 完成: {len(hbm_pool)}只HBM概念 → {len(results)}只成功预测')
