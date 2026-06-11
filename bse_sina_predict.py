#!/usr/bin/env python3
"""新浪财经批量下载北交所K线 + 持仓多周期预测 + 1月操作建议"""
import os, sys, json, time, warnings
warnings.filterwarnings('ignore')
os.environ['PYTHONWARNINGS'] = 'ignore'
for k in ['http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY']:
    os.environ.pop(k, None)

import pandas as pd, numpy as np, joblib, requests
from datetime import datetime, timedelta
from data_loader import BaostockDataLoader

PROJECT = "/Users/felix/Library/Mobile Documents/com~apple~CloudDocs/Dev/vnpy"
os.chdir(PROJECT)
s = requests.Session()
s.headers.update({'User-Agent': 'Mozilla/5.0', 'Referer': 'https://finance.sina.com.cn/'})

# ===== Step 1: 北交所列表 =====
print('='*65)
print('📋 Step 1: 北交所股票列表')
print('='*65)
bse_codes = []
with open('full_stock_pool.txt') as f:
    for line in f:
        code = line.strip().split('\t')[0].replace('sh.', '').replace('sz.', '')
        if code.startswith('92'): bse_codes.append(code)
bse_codes = sorted(set(bse_codes))
print(f'  ✅ {len(bse_codes)} 只 (920xxx)')

# ===== Step 2: 新浪K线批量下载 =====
print(f'\n{"="*65}')
print(f'📥 Step 2: 新浪财经下载北交所近1年K线')
print(f'{"="*65}')

os.makedirs('cache/bse', exist_ok=True)
t0 = time.time()
ok, skip, fail = 0, 0, 0

for i, code in enumerate(bse_codes):
    cache_f = f'cache/bse/{code}.json'
    
    if os.path.exists(cache_f):
        # 检查缓存中是否已有今天的数据
        try:
            cached = json.load(open(cache_f))
            if cached and cached[-1].get('date', '') == '2026-06-04':
                skip += 1
                if (i+1) % 50 == 0:
                    print(f'  {i+1}/{len(bse_codes)} | 新{ok} 跳过{skip} 失败{fail}')
                continue
        except: pass
    
    for attempt in range(3):
        try:
            url = f'https://money.finance.sina.com.cn/quotes_service/api/json_v2.php/CN_MarketData.getKLineData?symbol=bj{code}&scale=240&ma=no&datalen=250'
            resp = s.get(url, timeout=20)
            data = json.loads(resp.text)
            if data and len(data) >= 10:
                records = [{
                    'date': d['day'], 'open': float(d['open']), 'close': float(d['close']),
                    'high': float(d['high']), 'low': float(d['low']), 'volume': float(d['volume'])
                } for d in data]
                with open(cache_f, 'w') as f:
                    json.dump(records, f)
                ok += 1
                break
            else:
                if attempt < 2: time.sleep(3*(attempt+1)); continue
                fail += 1
        except:
            if attempt < 2: time.sleep(3); continue
            fail += 1
    
    if (i+1) % 30 == 0:
        elapsed = time.time()-t0
        eta = (len(bse_codes)-i-1)/((i+1)/elapsed) if i>0 else 999
        print(f'  {i+1}/{len(bse_codes)} | 新{ok} 跳过{skip} 失败{fail} | ETA {eta:.0f}s')
    time.sleep(0.15)

print(f'\n  ✅ 完成: 新下载{ok} | 跳过{skip} | 失败{fail} | {time.time()-t0:.0f}秒')

# ===== Step 3: 加载模型 =====
print(f'\n{"="*65}')
print(f'🔮 Step 3: 多周期模型加载')
print(f'{"="*65}')

MD = 'models_v14'
models = {
    '10d': {'xgb':joblib.load(f'{MD}/xgb_model_optimized.joblib'),'lgb':joblib.load(f'{MD}/lgb_model_optimized.joblib'),
            'scaler':joblib.load(f'{MD}/scaler_optimized.joblib'),'feat':joblib.load(f'{MD}/feature_cols_optimized.joblib'),'w':0.4},
}
try:
    models['5d'] = {'xgb':joblib.load(f'{MD}/xgb_5d.joblib'),'lgb':joblib.load(f'{MD}/lgb_5d.joblib'),
                    'scaler':joblib.load(f'{MD}/scaler_5d.joblib'),'feat':joblib.load(f'{MD}/feature_cols_optimized.joblib'),'w':0.2}
    models['20d'] = {'xgb':joblib.load(f'{MD}/xgb_20d.joblib'),'lgb':joblib.load(f'{MD}/lgb_20d.joblib'),
                     'scaler':joblib.load(f'{MD}/scaler_20d.joblib'),'feat':joblib.load(f'{MD}/feature_cols_optimized.joblib'),'w':0.4}
except: pass
print(f'  ✅ {len(models)} 个模型: {list(models.keys())}')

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

# ===== Step 4: 持仓预测 =====
print(f'\n{"="*65}')
print(f'📊 Step 4: 持仓多周期预测 + 1月操作建议')
print(f'{"="*65}')

HOLDINGS = ['sh.688549', 'sh.688783', 'sh.920971']
NAMES = {'sh.688549': '688549', 'sh.688783': '688783', 'sh.920971': '920971 北交所'}

loader = BaostockDataLoader(cache_dir='./cache')
results = {}

for code in HOLDINGS:
    print(f'\n{"─"*65}')
    print(f'  {NAMES[code]} ({code})')
    
    if code == 'sh.920971':
        cache_f = 'cache/bse/920971.json'
        if os.path.exists(cache_f):
            records = json.load(open(cache_f))
            df = pd.DataFrame(records)
            df['date'] = pd.to_datetime(df['date'])
            source = '新浪财经'
        else:
            print(f'  ❌ 无缓存'); continue
    else:
        df = loader.incremental_update(code, months=6)
        source = 'baostock'
    
    if df is None or len(df) < 30:
        print(f'  ❌ 不足({len(df) if df is not None else 0}条)'); continue
    
    last_date = str(df['date'].iloc[-1].date())
    print(f'  📥 {source} → {last_date} ({len(df)}条)')
    
    df = calc_features(df)
    close = float(df['close'].iloc[-1])
    
    preds = {}
    for name, m in models.items():
        try:
            valid = [f for f in m['feat'] if f in df.columns]
            X = df[valid].iloc[-1:].values
            if np.isnan(X).any(): continue
            X_s = m['scaler'].transform(X)
            xgb_p = m['xgb'].predict(X_s)[0]; lgb_p = m['lgb'].predict(X_s)[0]
            preds[name] = {'xgb':float(xgb_p),'lgb':float(lgb_p),'ens':float((xgb_p+lgb_p)/2),'w':m['w']}
        except: pass
    
    if not preds: continue
    
    c_vals = df['close']
    rsi6=float(df['rsi_6'].iloc[-1]); rsi14=float(df['rsi_14'].iloc[-1])
    bb_pos=float(df['bb_position'].iloc[-1])
    ret5=float(df['ret_5d'].iloc[-1])*100; ret10=float(df['ret_10d'].iloc[-1])*100
    ret20=float(c_vals.pct_change(20).iloc[-1])*100 if len(c_vals)>=21 else 0
    vol_ann=float(df['vol_20d'].iloc[-1])*np.sqrt(252)
    ma5=float(c_vals.rolling(5).mean().iloc[-1]); ma20=float(c_vals.rolling(20).mean().iloc[-1])
    macd_v=float(df['macd'].iloc[-1]); macd_s=float(df['macd_signal'].iloc[-1])
    high_20=float(df['high'].tail(20).max()); low_20=float(df['low'].tail(20).min())
    s2=float(c_vals.rolling(60).min().iloc[-1]) if len(c_vals)>=60 else low_20
    r2=float(c_vals.rolling(60).max().iloc[-1]) if len(c_vals)>=60 else high_20
    prev=float(c_vals.iloc[-2]) if len(c_vals)>1 else close
    
    weighted, w_sum = 0, 0
    for name, p in preds.items():
        weighted += p['ens']*p['w']; w_sum += p['w']
    
    ens_1m = (weighted/w_sum*100) if w_sum>0 else 0
    target_1m = close*(1+weighted/w_sum) if w_sum>0 else close
    stop = low_20*0.95
    
    if ens_1m > 8: signal = '🔥 强烈持有/加仓'
    elif ens_1m > 3: signal = '📈 持有待涨'
    elif ens_1m > -3: signal = '➡️ 观望/轻仓'
    elif ens_1m > -8: signal = '⚠️ 逐步减仓'
    else: signal = '🔴 清仓避险'
    
    print(f'  💰 ¥{close:.2f} (当日{(close/prev-1)*100:+.2f}%)')
    print(f'\n  📈 多周期预测:')
    for name in ['5d','10d','20d']:
        if name in preds:
            p = preds[name]
            print(f'     {name:>5s}(w={p["w"]:.0%}): {p["ens"]*100:+.2f}% | XGB{p["xgb"]:+.4f} LGB{p["lgb"]:+.4f}')
    print(f'     {"─"*38}')
    print(f'     🎯 1月综合: {ens_1m:+.2f}% → 目标 ¥{target_1m:.2f}')
    print(f'\n  🎯 建议: {signal}')
    print(f'  📋 止损: ¥{stop:.2f} | 止盈1: ¥{high_20:.2f} | 止盈2: ¥{target_1m:.2f}')
    print(f'  📐 RSI:{rsi6:.1f}/{rsi14:.1f} | BB:{bb_pos:+.2f} | MACD:{macd_v:.3f}')
    print(f'  📈 5/10/20日: {ret5:+.1f}%/{ret10:+.1f}%/{ret20:+.1f}%')
    print(f'  📊 MA5/20: {ma5:.2f}/{ma20:.2f} ({"多头" if ma5>ma20 else "空头"}) | 撑¥{low_20:.2f} 阻¥{high_20:.2f}')
    
    results[code] = {'ens': ens_1m, 'target': target_1m, 'signal': signal, 'close': close}

loader.logout()

print(f'\n{"="*65}')
print('📊 持仓1月展望')
print(f'{"="*65}')
for code in HOLDINGS:
    if code in results:
        r = results[code]
        print(f'  {NAMES[code]}: 预期{r["ens"]:+.2f}% → ¥{r["target"]:.2f} | {r["signal"]}')
    else:
        print(f'  {NAMES[code]}: ❌')

print(f'\n{"="*65}')
print(f'💾 北交所缓存: cache/bse/ ({len(bse_codes)}只, 新浪财经日K线)')
print(f'{"="*65}')
