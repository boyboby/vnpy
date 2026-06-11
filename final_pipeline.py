#!/usr/bin/env python3
"""
最终管道: 概念交集 -> 数据更新 -> 批量预测
"""
import os, sys, json, time, warnings
from datetime import datetime, timedelta

warnings.filterwarnings('ignore')
os.environ['PYTHONWARNINGS'] = 'ignore'

for key in ['http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','all_proxy']:
    os.environ.pop(key, None)
os.environ['no_proxy'] = '*'

PROJECT_DIR = "/Users/felix/Library/Mobile Documents/com~apple~CloudDocs/Dev/vnpy"
os.chdir(PROJECT_DIR)
sys.path.insert(0, PROJECT_DIR)

import pandas as pd
import numpy as np
import requests

session = requests.Session()
session.headers.update({
    'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36',
    'Referer': 'https://quote.eastmoney.com/',
})

UT = "bd1d9ddb04089700cf9c27f6f7426281"

print("=" * 70)
print("🚀 最终预测管道")
print(f"📅 {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print("=" * 70)

# ===== Step 1: 构建股票池 =====
print("\n📋 Step 1: 加载股票池...")
pool_codes = set()

with open('full_stock_pool.txt') as f:
    for line in f:
        line = line.strip()
        if not line: continue
        # baostock格式 sh.688003 / sz.300475 -> akshare格式 688003 / 300475
        code = line.split('\t')[0].replace('sh.', '').replace('sz.', '')
        if 'ST' not in line.upper():
            pool_codes.add(code)

print(f"  ✅ 股票池: {len(pool_codes)} 只 (创业+科创+北交所, 剔除ST)")

bse_codes = {c for c in pool_codes if c.startswith(('8','92'))}
print(f"     其中北交所: {len(bse_codes)} 只")

# ===== Step 2: 加载概念股 =====
print("\n📋 Step 2: 加载概念板块股票...")
concept_names = ['人工智能', '固态电池', '存储芯片', '机器人', '高带宽内存']
all_concept_stocks = set()

for cn in concept_names:
    fpath = f'concept_{cn}.txt'
    with open(fpath) as f:
        codes = {l.strip() for l in f if l.strip()}
    all_concept_stocks.update(codes)
    print(f"  ✅ {cn}: {len(codes)} 只")

print(f"  📊 5概念合计(去重): {len(all_concept_stocks)} 只")

# ===== Step 3: 预测池 =====
print(f"\n📋 Step 3: 预测池 (股票池 ∩ 5概念)...")
predict_codes = sorted(pool_codes & all_concept_stocks)

cyb_pred = [c for c in predict_codes if c.startswith('30')]
kcb_pred = [c for c in predict_codes if c.startswith('688')]
bse_pred = [c for c in predict_codes if c.startswith(('8','92'))]

print(f"  📊 预测池: {len(predict_codes)} 只")
print(f"     创业板:{len(cyb_pred)} 科创板:{len(kcb_pred)} 北交所:{len(bse_pred)}")

# 保存预测池
with open('predict_stock_pool.txt', 'w') as f:
    for c in predict_codes:
        f.write(f"{c}\n")
print(f"  💾 predict_stock_pool.txt")

# ===== Step 4: 更新数据 =====
print(f"\n📥 Step 4: 更新数据到最新交易日...")

def to_bs(code):
    return f'sh.{code}' if code.startswith(('68','92','8')) else f'sz.{code}'

# 4a. 创业板+科创板: baostock
from data_loader import BaostockDataLoader
loader = BaostockDataLoader(cache_dir='./cache')

t0 = time.time()
updated = 0
cy_kcb = [to_bs(c) for c in cyb_pred + kcb_pred]

print(f"  [baostock] 创/科创 {len(cy_kcb)} 只...")
for i, code in enumerate(cy_kcb):
    try:
        df = loader.incremental_update(code, months=6)
        if df is not None and len(df) >= 30:
            updated += 1
    except: pass
    if (i+1) % 50 == 0:
        print(f"    {i+1}/{len(cy_kcb)} | 成功{updated}")

print(f"  ✅ baostock: {updated}/{len(cy_kcb)} | {time.time()-t0:.0f}秒")
loader.logout()

# 4b. 北交所: 东方财富K线API
if bse_pred:
    print(f"\n  [东财API] 北交所 {len(bse_pred)} 只...")
    os.makedirs('cache/bse', exist_ok=True)
    t0 = time.time()
    bse_ok = 0
    
    def eastmoney_kline(code, max_retries=3):
        """获取北交所日K线"""
        # 北交所: 0.92xxxx
        secid = f'0.{code}'
        cache_f = f'cache/bse/{code}.json'
        
        # 检查缓存(1天内)
        if os.path.exists(cache_f):
            age = time.time() - os.path.getmtime(cache_f)
            if age < 86400:
                return True
        
        for attempt in range(max_retries):
            try:
                params = {
                    'secid': secid,
                    'fields1': 'f1,f2,f3,f4,f5,f6',
                    'fields2': 'f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61',
                    'klt': '101', 'fqt': '1',
                    'beg': '20250601', 'end': datetime.now().strftime('%Y%m%d'),
                    'ut': UT,
                }
                resp = session.get(
                    'https://push2his.eastmoney.com/api/qt/stock/kline/get',
                    params=params, timeout=30
                )
                data = resp.json()
                if data.get('rc') == 0 and data.get('data') and data['data'].get('klines'):
                    records = []
                    for line in data['data']['klines']:
                        parts = line.split(',')
                        records.append({
                            'date': parts[0],
                            'open': float(parts[1]), 'close': float(parts[2]),
                            'high': float(parts[3]), 'low': float(parts[4]),
                            'volume': float(parts[5]), 'amount': float(parts[6]),
                            'turn': float(parts[10]) if len(parts) > 10 else 0,
                        })
                    with open(cache_f, 'w') as f:
                        json.dump(records, f)
                    return True
                time.sleep(1); continue
            except Exception as e:
                if attempt < max_retries - 1:
                    time.sleep(3 * (attempt+1))
        return False
    
    for i, code in enumerate(bse_pred):
        if eastmoney_kline(code):
            bse_ok += 1
        if (i+1) % 20 == 0:
            print(f"    {i+1}/{len(bse_pred)} | {bse_ok}")
        time.sleep(0.5)
    
    print(f"  ✅ 北交所: {bse_ok}/{len(bse_pred)} | {time.time()-t0:.0f}秒")

# ===== Step 5: 预测 =====
print(f"\n🔮 Step 5: 批量预测 ({len(predict_codes)} 只)...")

import joblib
model_dir = "models_v14"
xgb = joblib.load(f"{model_dir}/xgb_model_optimized.joblib")
lgb = joblib.load(f"{model_dir}/lgb_model_optimized.joblib")
sc = joblib.load(f"{model_dir}/scaler_optimized.joblib")
feat = joblib.load(f"{model_dir}/feature_cols_optimized.joblib")
with open(f"{model_dir}/meta_optimized.json") as f:
    meta = json.load(f)
print(f"  ✅ 模型加载 (Ensemble RankIC: {meta.get('ensemble_rank_ic','N/A')})")

predict_loader = BaostockDataLoader(cache_dir='./cache')

def calc_features(df):
    df = df.copy().sort_values('date')
    c = df['close']
    df['ret_1d'] = c.pct_change(); df['ret_5d'] = c.pct_change(5); df['ret_10d'] = c.pct_change(10)
    for p in [5,10,20,30]: df[f'ma_ratio_{p}'] = c / (c.rolling(p).mean()+1e-10)
    df['vol_5d'] = df['ret_1d'].rolling(5).std(); df['vol_10d'] = df['ret_1d'].rolling(10).std(); df['vol_20d'] = df['ret_1d'].rolling(20).std()
    for p in [6,14]:
        d = c.diff(); gain = d.clip(lower=0).rolling(p).mean(); loss = (-d.clip(upper=0)).rolling(p).mean()
        df[f'rsi_{p}'] = 100-100/(1+gain/(loss+1e-10))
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
ok, fail = 0, 0
t0 = time.time()

for i, code_ak in enumerate(predict_codes):
    try:
        if code_ak.startswith(('8','92')):
            cache_f = f'cache/bse/{code_ak}.json'
            if not os.path.exists(cache_f):
                fail += 1; continue
            records = json.load(open(cache_f))
            df = pd.DataFrame(records)
            df['date'] = pd.to_datetime(df['date'])
        else:
            df = predict_loader.load_history(to_bs(code_ak), months=6, use_cache=True)
        
        if df is None or len(df) < 30:
            fail += 1; continue
        
        df = calc_features(df)
        missing = set(feat) - set(df.columns)
        if missing:
            fail += 1; continue
        
        X = df[feat].iloc[-1:].values
        if np.isnan(X).any():
            fail += 1; continue
        
        X_s = sc.transform(X)
        xgb_p, lgb_p = xgb.predict(X_s)[0], lgb.predict(X_s)[0]
        ens = (xgb_p+lgb_p)/2
        score = ens * meta.get('ensemble_rank_ic',0.04)*100
        action = 'STRONG_BUY' if score>0.08 else ('BUY' if score>0.03 else ('WATCH' if score<-0.03 else 'HOLD'))
        
        results.append({
            'code': code_ak,
            'predicted_5d_return': round(float(ens)*100,2),
            'xgb_pred': float(xgb_p), 'lgb_pred': float(lgb_p),
            'action': action, 'score': round(float(score),4),
            'close': float(df['close'].iloc[-1]),
            'last_date': str(df['date'].iloc[-1].date()),
            'market': '北交' if code_ak.startswith(('8','92')) else ('科创' if code_ak.startswith('688') else '创业'),
        })
        ok += 1
    except: fail += 1
    
    if (i+1) % 50 == 0:
        print(f"  {i+1}/{len(predict_codes)} | 成功{ok} 失败{fail}")

print(f"  ✅ 预测完成: {ok}/{len(predict_codes)} | {time.time()-t0:.0f}秒")
predict_loader.logout()

# ===== Step 6: 结果 =====
results.sort(key=lambda x: x['predicted_5d_return'], reverse=True)

print(f"\n{'='*70}")
print("📊 预测结果")
print("=" * 70)

signals = {}
for r in results: signals[r['action']] = signals.get(r['action'],0)+1
for a, c in sorted(signals.items(), key=lambda x:-x[1]):
    em = {'STRONG_BUY':'🔥','BUY':'📈','HOLD':'➡️','WATCH':'👀'}.get(a,'❓')
    print(f"  {em} {a}: {c} ({c/len(results)*100:.1f}%)")

ts = datetime.now().strftime('%Y%m%d_%H%M%S')
os.makedirs('output',exist_ok=True)
with open(f'output/concept_predict_{ts}.json','w',encoding='utf-8') as f:
    json.dump(results, f, ensure_ascii=False, indent=2)

print(f"\n🔥 TOP 20 预测结果")
print(f"{'='*70}")
buy_sigs = {'STRONG_BUY','BUY'}
for i, r in enumerate(results[:20]):
    pfx = "🏆" if r['action'] in buy_sigs else "  "
    print(f"{pfx} {i+1:2d}. [{r['market']}] {r['code']:<8} {r['predicted_5d_return']:>+7.2f}%  {r['action']:<12} 评分:{r['score']:.4f}  ¥{r['close']:.2f}")

# TOP 2
print(f"\n{'='*70}")
print("🏆 🏆 🏆  今日最值得买入的 2 支股票  🏆 🏆 🏆")
print(f"{'='*70}")
bl = [r for r in results if r['action'] in buy_sigs]
top2 = bl[:2] if len(bl)>=2 else results[:2]

for i, r in enumerate(top2,1):
    print(f"""
  🥇 第{i}推荐: {r['code']} [{r['market']}]
  {'─'*40}
  📈 预测5日收益: {r['predicted_5d_return']:+.2f}%
  📊 综合评分:    {r['score']}
  🎯 交易信号:    {r['action']}
  💰 最新收盘价:  {r['close']:.2f}
  📅 数据日期:    {r['last_date']}
  🔷 XGBoost:     {r['xgb_pred']:+.4f}
  🟢 LightGBM:    {r['lgb_pred']:+.4f}
""")

print(f"\n{'='*70}")
print(f"✅ 完成! 股票池{len(pool_codes)} → 概念{len(all_concept_stocks)} → 预测池{len(predict_codes)} → 成功{len(results)}")
print(f"{'='*70}")
