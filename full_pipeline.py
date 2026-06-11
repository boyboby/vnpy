#!/usr/bin/env python3
"""
全流程：构建股票池 -> 概念筛选 -> 更新数据 -> 预测
"""
import os, sys, json, time, warnings
from datetime import datetime
from pathlib import Path

warnings.filterwarnings('ignore')
os.environ['PYTHONWARNINGS'] = 'ignore'

# ⚠️ 必须在导入akshare之前清除代理设置
for key in ['http_proxy', 'https_proxy', 'HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY', 'all_proxy']:
    os.environ.pop(key, None)
os.environ['no_proxy'] = '*'

PROJECT_DIR = "/Users/felix/Library/Mobile Documents/com~apple~CloudDocs/Dev/vnpy"
os.chdir(PROJECT_DIR)
sys.path.insert(0, PROJECT_DIR)

import pandas as pd
import numpy as np
import akshare as ak

print("=" * 70)
print("🚀 全流程自动化: 构建池->筛选概念->更新数据->预测")
print(f"📅 {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print("=" * 70)

# ==================== Step 1: 获取概念股 ====================
print("\n📋 Step 1: 获取5个概念板块的股票...")
concept_map = {
    '人工智能': ['人工智能'],
    '固态电池': ['固态电池'],
    '存储芯片': ['存储芯片'],
    '机器人': ['机器人执行器', '人形机器人', '机器人概念', '虚拟机器人'],
    '高带宽内存': ['高带宽内存'],
}

concept_stocks = {}  # {concept_name: set(codes)}
all_concept_stocks = set()

for concept_name, names in concept_map.items():
    stocks = set()
    for sub_name in names:
        try:
            df = ak.stock_board_concept_cons_em(symbol=sub_name)
            stocks.update(df['代码'].tolist())
            time.sleep(0.3)
        except Exception as e:
            print(f"  ⚠️ {sub_name} 获取失败: {e}")
    concept_stocks[concept_name] = stocks
    all_concept_stocks.update(stocks)
    print(f"  ✅ {concept_name}: {len(stocks)} 只股票")

print(f"\n  📊 5个概念合计(去重): {len(all_concept_stocks)} 只")

# ==================== Step 2: 构建全量股票池 ====================
print("\n📋 Step 2: 构建全量股票池 (创业板+科创板+北交所, 剔除ST)...")
try:
    df_all = ak.stock_zh_a_spot_em()
    print(f"  A股总数: {len(df_all)}")
except Exception as e:
    print(f"  ❌ 获取失败: {e}")
    sys.exit(1)

pool = []       # 股票池 [(code, name), ...]
pool_codes = set()
bse_codes = set()  # 北交所代码

for _, row in df_all.iterrows():
    code = str(row['代码']).strip()
    name = str(row.get('名称', '')).strip()
    
    # 剔除ST
    if 'ST' in name.upper():
        continue
    
    # 创业板 30xxxx
    if code.startswith('30'):
        pool.append((code, name))
        pool_codes.add(code)
    # 科创板 688xxx
    elif code.startswith('688'):
        pool.append((code, name))
        pool_codes.add(code)
    # 北交所 8xxxxx/920xxx
    elif code.startswith(('8', '92')):
        pool.append((code, name))
        pool_codes.add(code)
        bse_codes.add(code)

print(f"  ✅ 股票池: 创业板+科创板+北交所, 剔除ST: {len(pool)} 只")
print(f"     其中 北交所: {len(bse_codes)} 只")

# 保存全量股票池
with open('stock_pool.txt', 'w') as f:
    for code, name in pool:
        f.write(f"{code}\t{name}\n")
print(f"  💾 已保存: stock_pool.txt")

# ==================== Step 3: 预测股票池 ====================
print(f"\n📋 Step 3: 筛选预测股票池 (股票池 ∩ 5个概念) ...")
predict_codes = pool_codes & all_concept_stocks

# 分类统计
cyb_predict = [c for c in predict_codes if c.startswith('30')]
kcb_predict = [c for c in predict_codes if c.startswith('688')]
bse_predict = [c for c in predict_codes if c.startswith(('8','92'))]

print(f"  📊 预测股票池: {len(predict_codes)} 只")
print(f"     创业板: {len(cyb_predict)}, 科创板: {len(kcb_predict)}, 北交所: {len(bse_predict)}")

# 保存预测池
with open('predict_stock_pool.txt', 'w') as f:
    for code in sorted(predict_codes):
        f.write(f"{code}\n")
print(f"  💾 已保存: predict_stock_pool.txt")

# 保存各概念板块成分股
for concept_name, stocks in concept_stocks.items():
    # 只保存在股票池中的
    valid_stocks = sorted(stocks & pool_codes)
    with open(f'concept_{concept_name}.txt', 'w') as f:
        for code in valid_stocks:
            f.write(f"{code}\n")
    print(f"  💾 concept_{concept_name}.txt: {len(valid_stocks)} 只")

# ==================== Step 4: 更新数据 ====================
print(f"\n📥 Step 4: 更新数据到最新交易日...")

# 转化为 baostock 格式用于创业板/科创板
# akshare代码格式: 688003, 300475 -> baostock格式: sh.688003, sz.300475
# 北交所: akshare 920xxx -> 继续用akshare

def to_baostock(code):
    if code.startswith('68') or code.startswith('92') or code.startswith('8'):
        return f'sh.{code}'
    else:
        return f'sz.{code}'

# 创业板+科创板 -> baostock
cy_kcb_codes = [to_baostock(c) for c in cyb_predict + kcb_predict]
# 北交所 -> keep akshare format
bse_predict_codes = list(bse_predict)

print(f"  需更新: 创/科 {len(cy_kcb_codes)} 只 + 北交所 {len(bse_predict_codes)} 只")

from data_loader import BaostockDataLoader

# 更新创业板+科创板
loader = BaostockDataLoader(cache_dir='./cache')
t0 = time.time()
updated = 0

for i, code in enumerate(cy_kcb_codes):
    try:
        df = loader.incremental_update(code, months=6)
        if df is not None and len(df) >= 30:
            updated += 1
    except:
        pass
    if (i+1) % 50 == 0:
        print(f"  baostock: {i+1}/{len(cy_kcb_codes)} | 成功{updated}")

print(f"  ✅ 创/科更新完成: {updated}/{len(cy_kcb_codes)} | {time.time()-t0:.0f}秒")
loader.logout()

# 更新北交所数据 (用akshare)
print(f"\n  更新北交所 {len(bse_predict_codes)} 只...")
t0 = time.time()
bse_updated = 0
os.makedirs('cache/bse', exist_ok=True)

for i, code in enumerate(bse_predict_codes):
    cache_file = f'cache/bse/{code}.json'
    need_update = True
    
    # 检查缓存
    if os.path.exists(cache_file):
        age = time.time() - os.path.getmtime(cache_file)
        if age < 86400:  # 1天内
            need_update = False
    
    if need_update:
        try:
            df = ak.stock_zh_a_hist(
                symbol=code, period="daily",
                start_date=(datetime.now().replace(year=datetime.now().year-1)).strftime('%Y%m%d'),
                end_date=datetime.now().strftime('%Y%m%d'),
                adjust="qfq"
            )
            df.to_json(cache_file)
            bse_updated += 1
            time.sleep(0.2)
        except:
            pass
    else:
        bse_updated += 1
    
    if (i+1) % 20 == 0:
        print(f"  akshare: {i+1}/{len(bse_predict_codes)} | {bse_updated}")

print(f"  ✅ 北交所更新完成: {bse_updated}/{len(bse_predict_codes)} | {time.time()-t0:.0f}秒")

# ==================== Step 5: 批量预测 ====================
print(f"\n🔮 Step 5: 批量预测...")

import joblib
from data_loader import BaostockDataLoader

model_dir = "models_v14"
xgb_model = joblib.load(f"{model_dir}/xgb_model_optimized.joblib")
lgb_model = joblib.load(f"{model_dir}/lgb_model_optimized.joblib")
scaler = joblib.load(f"{model_dir}/scaler_optimized.joblib")
feature_cols = joblib.load(f"{model_dir}/feature_cols_optimized.joblib")

with open(f"{model_dir}/meta_optimized.json") as f:
    meta = json.load(f)
print(f"  ✅ 模型加载 (XGB RankIC:{meta.get('xgb_rank_ic','N/A')}, LGB RankIC:{meta.get('lgb_rank_ic','N/A')})")

predict_loader = BaostockDataLoader(cache_dir='./cache')

def calc_features(df):
    df = df.copy().sort_values('date')
    c = df['close']
    df['ret_1d'] = c.pct_change()
    df['ret_5d'] = c.pct_change(5)
    df['ret_10d'] = c.pct_change(10)
    for p in [5,10,20,30]:
        df[f'ma_ratio_{p}'] = c / (c.rolling(p).mean() + 1e-10)
    df['vol_5d'] = df['ret_1d'].rolling(5).std()
    df['vol_10d'] = df['ret_1d'].rolling(10).std()
    df['vol_20d'] = df['ret_1d'].rolling(20).std()
    for p in [6,14]:
        d = c.diff()
        gain = d.clip(lower=0).rolling(p).mean()
        loss = (-d.clip(upper=0)).rolling(p).mean()
        df[f'rsi_{p}'] = 100 - 100/(1 + gain/(loss+1e-10))
    e12 = c.ewm(span=12, adjust=False).mean()
    e26 = c.ewm(span=26, adjust=False).mean()
    df['macd'] = e12 - e26
    df['macd_signal'] = df['macd'].ewm(span=9, adjust=False).mean()
    df['macd_hist'] = df['macd'] - df['macd_signal']
    bb_mid = c.rolling(20).mean()
    bb_std = c.rolling(20).std()
    df['bb_position'] = (c - bb_mid) / (2*bb_std + 1e-10)
    df['bb_width'] = (2*bb_std) / (bb_mid + 1e-10)
    df['vol_ma_5'] = df['volume'] / (df['volume'].rolling(5).mean() + 1)
    df['vol_ma_20'] = df['volume'] / (df['volume'].rolling(20).mean() + 1)
    df['mom_5'] = c / c.shift(5) - 1
    df['mom_10'] = c / c.shift(10) - 1
    df['hl_ratio'] = (df['high'] - df['low']) / (c + 1e-10)
    df['hl_ma5'] = df['hl_ratio'].rolling(5).mean()
    df['accel_5'] = df['ret_5d'] - df['ret_5d'].shift(5)
    if 'turn' in df.columns:
        df['turn_ratio'] = df['turn'] / (df['turn'].rolling(5).mean() + 1e-10)
    else:
        df['turn_ratio'] = df['vol_ma_20']
    return df

def load_bse_data(code):
    """加载北交所数据"""
    cache_file = f'cache/bse/{code}.json'
    if os.path.exists(cache_file):
        df = pd.read_json(cache_file)
        if '日期' in df.columns:
            df = df.rename(columns={
                '日期': 'date', '开盘': 'open', '收盘': 'close',
                '最高': 'high', '最低': 'low', '成交量': 'volume',
                '成交额': 'amount', '换手率': 'turn'
            })
        if 'date' in df.columns:
            df['date'] = pd.to_datetime(df['date'])
        return df
    return None

def predict_single(code_ak):
    """预测单只股票"""
    try:
        if code_ak.startswith(('8','92')):
            # 北交所: 用akshare缓存
            df = load_bse_data(code_ak)
        else:
            # 创业板/科创板: 用baostock
            bs_code = to_baostock(code_ak)
            df = predict_loader.load_history(bs_code, months=6, use_cache=True)
        
        if df is None or len(df) < 30:
            return None
        
        df = calc_features(df)
        
        # 确保有所需特征列
        missing = set(feature_cols) - set(df.columns)
        if missing:
            return None
            
        X = df[feature_cols].iloc[-1:].values
        if np.isnan(X).any():
            return None
        
        X_s = scaler.transform(X)
        xgb_p = xgb_model.predict(X_s)[0]
        lgb_p = lgb_model.predict(X_s)[0]
        ens = (xgb_p + lgb_p) / 2
        
        score = ens * meta.get('ensemble_rank_ic', 0.04) * 100
        action = 'HOLD'
        if score > 0.08: action = 'STRONG_BUY'
        elif score > 0.03: action = 'BUY'
        elif score < -0.03: action = 'WATCH'
        
        return {
            'code': code_ak,
            'last_date': str(df['date'].iloc[-1].date()),
            'close': float(df['close'].iloc[-1]),
            'predicted_5d_return': round(float(ens)*100, 2),
            'xgb_pred': float(xgb_p),
            'lgb_pred': float(lgb_p),
            'action': action,
            'score': round(float(score), 4),
        }
    except Exception as e:
        return None

t0 = time.time()
results = []
ok, fail = 0, 0

for i, code in enumerate(sorted(predict_codes)):
    r = predict_single(code)
    if r:
        results.append(r)
        ok += 1
    else:
        fail += 1
    if (i+1) % 50 == 0 or i == len(predict_codes)-1:
        print(f"  预测: {i+1}/{len(predict_codes)} | 成功{ok} 失败{fail}")

print(f"  ✅ 预测完成: {ok}成功, {fail}失败 | {time.time()-t0:.0f}秒")
predict_loader.logout()

# ==================== Step 6: 结果分析 ====================
print(f"\n{'='*70}")
print("📊 Step 6: 结果分析")
print("=" * 70)

results.sort(key=lambda x: x['predicted_5d_return'], reverse=True)

# 信号分布
signals = {}
for r in results:
    s = r['action']
    signals[s] = signals.get(s, 0) + 1
for a, c in sorted(signals.items(), key=lambda x: -x[1]):
    pct = c/len(results)*100
    em = {'STRONG_BUY':'🔥','BUY':'📈','HOLD':'➡️','WATCH':'👀'}.get(a,'❓')
    print(f"  {em} {a}: {c} ({pct:.1f}%)")

# 保存结果
os.makedirs('output', exist_ok=True)
ts = datetime.now().strftime('%Y%m%d_%H%M%S')
json_path = f'output/predict_{ts}.json'
with open(json_path, 'w', encoding='utf-8') as f:
    json.dump(results, f, ensure_ascii=False, indent=2)
print(f"\n💾 已保存: {json_path}")

# TOP 20
print(f"\n{'='*70}")
print("🔥 TOP 20 预测结果")
print(f"{'='*70}")
buy_sigs = {'STRONG_BUY', 'BUY'}

for i, r in enumerate(results[:20]):
    prefix = "🏆" if r['action'] in buy_sigs else "  "
    market = "北交" if r['code'].startswith(('8','92')) else ("科创" if r['code'].startswith('688') else "创业")
    print(f"{prefix} {i+1:2d}. [{market}] {r['code']:<8} {r['predicted_5d_return']:>+7.2f}%  {r['action']:<12} 评分:{r['score']:.4f}  ¥{r['close']:.2f}")

# TOP 2
print(f"\n{'='*70}")
print("🏆 🏆 🏆  今日最值得买入 2 支  🏆 🏆 🏆")
print(f"{'='*70}")
buy_list = [r for r in results if r['action'] in buy_sigs]
top2 = buy_list[:2] if len(buy_list) >= 2 else results[:2]

for i, r in enumerate(top2, 1):
    market = "北交所" if r['code'].startswith(('8','92')) else ("科创板" if r['code'].startswith('688') else "创业板")
    print(f"""
  🥇 第{i}推荐: {r['code']} [{market}]
  {'─'*40}
  📈 预测5日收益: {r['predicted_5d_return']:+.2f}%
  📊 综合评分:    {r['score']}
  🎯 交易信号:    {r['action']}
  💰 最新收盘价:  {r['close']:.2f}
  🔷 XGBoost:     {r['xgb_pred']:+.4f}
  🟢 LightGBM:    {r['lgb_pred']:+.4f}
""")

print(f"{'='*70}")
print(f"✅ 全流程完成! 股票池:{len(pool)}只 -> 预测池:{len(predict_codes)}只 -> 成功预测:{len(results)}只")
print(f"{'='*70}")
