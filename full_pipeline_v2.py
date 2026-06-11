#!/usr/bin/env python3
"""
全流程v2: 鲁棒版本 - 带重试和延迟的akshare请求
"""
import os, sys, json, time, warnings
from datetime import datetime

warnings.filterwarnings('ignore')
os.environ['PYTHONWARNINGS'] = 'ignore'

# 清除代理
for key in ['http_proxy', 'https_proxy', 'HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY', 'all_proxy']:
    os.environ.pop(key, None)
os.environ['no_proxy'] = '*'

PROJECT_DIR = "/Users/felix/Library/Mobile Documents/com~apple~CloudDocs/Dev/vnpy"
os.chdir(PROJECT_DIR)
sys.path.insert(0, PROJECT_DIR)

import pandas as pd
import numpy as np

print("=" * 70)
print("🚀 全流程v2: 鲁棒版")
print("=" * 70)

# ==================== Step 1: 加载或获取概念股（带重试）====================
print("\n📋 Step 1: 获取5个概念板块股票...")

def akshare_with_retry(func, *args, max_retries=5, base_delay=3, **kwargs):
    """带重试的akshare调用"""
    for attempt in range(max_retries):
        try:
            result = func(*args, **kwargs)
            return result
        except Exception as e:
            err = str(e)[:80]
            if attempt < max_retries - 1:
                delay = base_delay * (2 ** attempt)  # 指数退避
                print(f"    重试 {attempt+1}/{max_retries}: {err} ...等待{delay}秒")
                time.sleep(delay)
            else:
                print(f"    ❌ 最终失败: {err}")
                return None

concept_map = {
    '人工智能': ['人工智能'],
    '固态电池': ['固态电池'],
    '存储芯片': ['存储芯片'],
    '机器人': ['机器人执行器', '人形机器人', '机器人概念', '虚拟机器人'],
    '高带宽内存': ['高带宽内存'],
}

concept_stocks = {}
all_concept_stocks = set()

# 检查是否已有概念文件且非空
concepts_loaded_from_file = True
for concept_name in concept_map:
    fpath = f'concept_{concept_name}.txt'
    if os.path.exists(fpath) and os.path.getsize(fpath) > 0:
        with open(fpath) as f:
            codes = [l.strip() for l in f if l.strip()]
            concept_stocks[concept_name] = set(codes)
            all_concept_stocks.update(codes)
            print(f"  ✅ {concept_name}: {len(codes)} 只(从文件)")
    else:
        concepts_loaded_from_file = False

if concepts_loaded_from_file and len(all_concept_stocks) > 50:
    print(f"\n  📦 所有概念已从文件加载, 合计: {len(all_concept_stocks)} 只")
else:
    print(f"  ⚠️ 概念文件不全, 从akshare获取...")
    import akshare as ak
    time.sleep(1)
    
    for concept_name, names in concept_map.items():
        stocks = set()
        for sub_name in names:
            df = akshare_with_retry(ak.stock_board_concept_cons_em, symbol=sub_name, max_retries=3, base_delay=5)
            if df is not None and len(df) > 0:
                stocks.update(df['代码'].tolist())
                print(f"    {sub_name}: {len(df)} 只")
            time.sleep(2)
        
        concept_stocks[concept_name] = stocks
        all_concept_stocks.update(stocks)
        print(f"  ✅ {concept_name}: {len(stocks)} 只")
    
    print(f"\n  📊 5个概念合计(去重): {len(all_concept_stocks)} 只")

# ==================== Step 2: 加载全量股票池 ====================
print("\n📋 Step 2: 构建全量股票池...")

# 先从现有文件加载
pool = []  # [(code, name), ...]
pool_codes = set()
bse_codes = set()

if os.path.exists('full_stock_pool.txt') and os.path.getsize('full_stock_pool.txt') > 0:
    print("  从 full_stock_pool.txt 加载...")
    with open('full_stock_pool.txt') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            # 格式可能是 "sh.688003" 或 "688003\t名称"
            parts = line.split('\t')
            code = parts[0].replace('sh.', '').replace('sz.', '')
            name = parts[1] if len(parts) > 1 else ''
            
            # 剔除ST
            if 'ST' in name.upper():
                continue
            
            pool.append((code, name))
            pool_codes.add(code)
            if code.startswith(('8', '92')):
                bse_codes.add(code)
    
    print(f"  ✅ 股票池: {len(pool)} 只 (创/科/北交所, 剔除ST)")
    print(f"     其中 北交所: {len(bse_codes)} 只")
else:
    print("  从akshare获取...")
    import akshare as ak
    time.sleep(1)
    
    df_all = akshare_with_retry(ak.stock_zh_a_spot_em, max_retries=5, base_delay=5)
    if df_all is None:
        print("  ❌ 无法获取股票列表, 退出")
        sys.exit(1)
    
    print(f"  A股总数: {len(df_all)}")
    
    for _, row in df_all.iterrows():
        code = str(row['代码']).strip()
        name = str(row.get('名称', '')).strip()
        if 'ST' in name.upper():
            continue
        if code.startswith('30'):
            pool.append((code, name))
            pool_codes.add(code)
        elif code.startswith('688'):
            pool.append((code, name))
            pool_codes.add(code)
        elif code.startswith(('8', '92')):
            pool.append((code, name))
            pool_codes.add(code)
            bse_codes.add(code)
    
    print(f"  ✅ 股票池: {len(pool)} 只")
    # 保存
    with open('full_stock_pool.txt', 'w') as f:
        for code, name in pool:
            f.write(f"sh.{code}\t{name}\n" if code.startswith(('68','8','92')) else f"sz.{code}\t{name}\n")
    print(f"  💾 已保存: full_stock_pool.txt")

# ==================== Step 3: 预测股票池 ====================
print(f"\n📋 Step 3: 筛选预测池 (股票池 ∩ 概念) ...")
predict_codes = pool_codes & all_concept_stocks

cyb_predict = [c for c in predict_codes if c.startswith('30')]
kcb_predict = [c for c in predict_codes if c.startswith('688')]
bse_predict = [c for c in predict_codes if c.startswith(('8','92'))]

print(f"  📊 预测池: {len(predict_codes)} 只")
print(f"     创业板:{len(cyb_predict)} 科创板:{len(kcb_predict)} 北交所:{len(bse_predict)}")

# 保存预测池
with open('predict_stock_pool.txt', 'w') as f:
    for code in sorted(predict_codes):
        f.write(f"{code}\n")
print(f"  💾 已保存: predict_stock_pool.txt")

# 保存各概念板块
for concept_name, stocks in concept_stocks.items():
    valid = sorted(stocks & pool_codes)
    with open(f'concept_{concept_name}.txt', 'w') as f:
        for code in valid:
            f.write(f"{code}\n")
    print(f"  💾 concept_{concept_name}.txt: {len(valid)} 只")

# ==================== Step 4: 更新数据 ====================  
print(f"\n📥 Step 4: 更新数据...")

def to_baostock(code):
    if code.startswith(('68','92','8')):
        return f'sh.{code}'
    return f'sz.{code}'

cy_kcb_stocks = [to_baostock(c) for c in cyb_predict + kcb_predict]
bse_predict_stocks = list(bse_predict)

print(f"  创/科创: {len(cy_kcb_stocks)} + 北交所: {len(bse_predict_stocks)}")

from data_loader import BaostockDataLoader

loader = BaostockDataLoader(cache_dir='./cache')
t0 = time.time()
updated = 0

for i, code in enumerate(cy_kcb_stocks):
    try:
        df = loader.incremental_update(code, months=6)
        if df is not None and len(df) >= 30:
            updated += 1
    except:
        pass
    if (i+1) % 30 == 0:
        print(f"  {i+1}/{len(cy_kcb_stocks)} | 成功{updated}")

print(f"  ✅ 创/科创: {updated}/{len(cy_kcb_stocks)} | {time.time()-t0:.0f}秒")
loader.logout()

# 北交所
if bse_predict_stocks:
    print(f"\n  北交所 {len(bse_predict_stocks)} 只...")
    import akshare as ak
    t0 = time.time()
    bse_ok = 0
    os.makedirs('cache/bse', exist_ok=True)
    
    for i, code in enumerate(bse_predict_stocks):
        cache_file = f'cache/bse/{code}.json'
        need_update = not os.path.exists(cache_file) or (time.time() - os.path.getmtime(cache_file)) > 86400
        
        if need_update:
            df = akshare_with_retry(
                ak.stock_zh_a_hist, 
                symbol=code, period="daily",
                start_date="20250601", end_date=datetime.now().strftime('%Y%m%d'),
                adjust="qfq",
                max_retries=3, base_delay=2
            )
            if df is not None:
                df.to_json(cache_file)
                bse_ok += 1
            time.sleep(1)
        else:
            bse_ok += 1
        
        if (i+1) % 10 == 0:
            print(f"  {i+1}/{len(bse_predict_stocks)} | {bse_ok}")
    
    print(f"  ✅ 北交所: {bse_ok}/{len(bse_predict_stocks)} | {time.time()-t0:.0f}秒")

# ==================== Step 5: 预测 ====================
print(f"\n🔮 Step 5: 批量预测...")

import joblib
model_dir = "models_v14"
xgb = joblib.load(f"{model_dir}/xgb_model_optimized.joblib")
lgb = joblib.load(f"{model_dir}/lgb_model_optimized.joblib")
sc = joblib.load(f"{model_dir}/scaler_optimized.joblib")
feat = joblib.load(f"{model_dir}/feature_cols_optimized.joblib")
with open(f"{model_dir}/meta_optimized.json") as f:
    meta = json.load(f)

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

for i, code_ak in enumerate(sorted(predict_codes)):
    try:
        if code_ak.startswith(('8','92')):
            cache_f = f'cache/bse/{code_ak}.json'
            if not os.path.exists(cache_f):
                fail += 1; continue
            df = pd.read_json(cache_f)
            if '日期' in df.columns:
                df = df.rename(columns={'日期':'date','开盘':'open','收盘':'close','最高':'high','最低':'low','成交量':'volume','成交额':'amount','换手率':'turn'})
            if 'date' in df.columns:
                df['date'] = pd.to_datetime(df['date'])
        else:
            df = predict_loader.load_history(to_baostock(code_ak), months=6, use_cache=True)
        
        if df is None or len(df) < 30:
            fail += 1; continue
        
        df = calc_features(df)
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
        })
        ok += 1
    except:
        fail += 1
    
    if (i+1) % 30 == 0:
        print(f"  {i+1}/{len(predict_codes)} | 成功{ok} 失败{fail}")

print(f"  ✅ 预测完成: {ok}/{len(predict_codes)} | {time.time()-t0:.0f}秒")
predict_loader.logout()

# ==================== Step 6: 结果 ====================
print(f"\n{'='*70}")
print("📊 预测结果")
print("=" * 70)

results.sort(key=lambda x: x['predicted_5d_return'], reverse=True)

signals = {}
for r in results:
    signals[r['action']] = signals.get(r['action'], 0)+1
for a, c in sorted(signals.items(), key=lambda x: -x[1]):
    em = {'STRONG_BUY':'🔥','BUY':'📈','HOLD':'➡️','WATCH':'👀'}.get(a,'❓')
    print(f"  {em} {a}: {c} ({c/len(results)*100:.1f}%)")

ts = datetime.now().strftime('%Y%m%d_%H%M%S')
os.makedirs('output', exist_ok=True)
with open(f'output/predict_pool_{ts}.json','w',encoding='utf-8') as f:
    json.dump(results, f, ensure_ascii=False, indent=2)

# TOP 20
print(f"\n🔥 TOP 20")
buy_sigs = {'STRONG_BUY','BUY'}
for i, r in enumerate(results[:20]):
    pfx = "🏆" if r['action'] in buy_sigs else "  "
    mkt = "北交" if r['code'].startswith(('8','92')) else ("科创" if r['code'].startswith('688') else "创业")
    print(f"{pfx} {i+1:2d}. [{mkt}] {r['code']:<8} {r['predicted_5d_return']:>+7.2f}%  {r['action']:<12} ¥{r['close']:.2f}")

# TOP 2
print(f"\n{'='*70}")
print("🏆 🏆 🏆  最值得买入 2 支  🏆 🏆 🏆")
print(f"{'='*70}")
bl = [r for r in results if r['action'] in buy_sigs]
top2 = bl[:2] if len(bl)>=2 else results[:2]

for i, r in enumerate(top2,1):
    mkt = "北交所" if r['code'].startswith(('8','92')) else ("科创板" if r['code'].startswith('688') else "创业板")
    print(f"""
  🥇 第{i}推荐: {r['code']} [{mkt}]
  {'─'*40}
  📈 预测5日收益: {r['predicted_5d_return']:+.2f}%
  📊 综合评分:    {r['score']}
  🎯 信号:        {r['action']}
  💰 最新价:      {r['close']:.2f}
  📅 数据日期:    {r['last_date']}
""")

print(f"\n{'='*70}")
print(f"✅ 完成! 股票池{len(pool)}→预测池{len(predict_codes)}→成功{len(results)}")
print(f"{'='*70}")
