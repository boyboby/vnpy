#!/usr/bin/env python3
"""
数据更新 + 批量预测 + TOP2推荐
2026-06-03
"""
import os
import sys
import json
import time
import warnings
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

warnings.filterwarnings('ignore')
os.environ['PYTHONWARNINGS'] = 'ignore'

import pandas as pd
import numpy as np
import joblib

# 切换到项目目录
PROJECT_DIR = "/Users/felix/Library/Mobile Documents/com~apple~CloudDocs/Dev/vnpy"
os.chdir(PROJECT_DIR)
sys.path.insert(0, PROJECT_DIR)

from data_loader import BaostockDataLoader

print("=" * 70)
print("📊 数据更新 + 批量预测系统")
print(f"📅 运行日期: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print("=" * 70)

# ========== Step 1: 强制更新所有股票数据 ==========
print("\n" + "=" * 70)
print("📥 Step 1: 更新数据到今天...")
print("=" * 70)

# 读取股票池
STOCK_POOL_FILE = "predict_stock_pool.txt"
with open(STOCK_POOL_FILE, 'r') as f:
    stock_list = [line.strip() for line in f if line.strip()]
print(f"📋 股票池: {len(stock_list)} 只")

# 使用增量更新（只下载新数据）
loader = BaostockDataLoader(cache_dir="./cache")

t0 = time.time()
updated_count = 0
fail_count = 0

for i, code in enumerate(stock_list):
    try:
        df = loader.incremental_update(code, months=6)
        if df is not None and len(df) >= 30:
            updated_count += 1
        else:
            fail_count += 1
    except Exception as e:
        fail_count += 1
    
    if (i + 1) % 50 == 0 or i == len(stock_list) - 1:
        elapsed = time.time() - t0
        rate = (i + 1) / elapsed
        remaining = len(stock_list) - i - 1
        eta = remaining / rate if rate > 0 else 0
        print(f"   更新进度: {i+1}/{len(stock_list)} | 成功: {updated_count} | 失败: {fail_count} | 预计剩余: {eta:.0f}秒")

print(f"\n✅ 数据更新完成: {updated_count} 成功, {fail_count} 失败 | 耗时: {time.time()-t0:.1f}秒")

# 登出baostock后重新登录（为预测阶段）
loader.logout()

# ========== Step 2: 批量预测 ==========
print("\n" + "=" * 70)
print("🔮 Step 2: 批量预测...")
print("=" * 70)

# 加载模型
model_dir = "models_v14"
xgb_model = joblib.load(f"{model_dir}/xgb_model_optimized.joblib")
lgb_model = joblib.load(f"{model_dir}/lgb_model_optimized.joblib")
scaler = joblib.load(f"{model_dir}/scaler_optimized.joblib")
feature_cols = joblib.load(f"{model_dir}/feature_cols_optimized.joblib")

with open(f"{model_dir}/meta_optimized.json", 'r') as f:
    meta = json.load(f)
print(f"   ✅ 模型加载完成 (XGB RankIC: {meta.get('xgb_rank_ic', 'N/A')}, LGB RankIC: {meta.get('lgb_rank_ic', 'N/A')})")

# 创建新的 loader（预测使用缓存即可，因为数据已经更新）
predict_loader = BaostockDataLoader(cache_dir="./cache")

def calculate_basic_features(df):
    """计算增强特征 v2.0（26特征）"""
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

def predict_single(code):
    """预测单只股票"""
    try:
        df = predict_loader.load_history(code, months=6, use_cache=True)
        
        if df is None or len(df) < 60:
            return None
        
        df = calculate_basic_features(df)
        X = df[feature_cols].iloc[-1:].values
        
        if np.isnan(X).any():
            return None
        
        X_scaled = scaler.transform(X)
        
        xgb_pred = xgb_model.predict(X_scaled)[0]
        lgb_pred = lgb_model.predict(X_scaled)[0]
        ensemble_pred = (xgb_pred + lgb_pred) / 2
        
        rank_ic = meta.get('ensemble_rank_ic', 0.04)
        score = ensemble_pred * rank_ic * 100
        
        action = 'HOLD'
        if score > 0.08: action = 'STRONG_BUY'
        elif score > 0.03: action = 'BUY'
        elif score < -0.03: action = 'WATCH'
        
        last_date = str(df['date'].iloc[-1].date())
        close = float(df['close'].iloc[-1])
        
        return {
            'code': code,
            'last_date': last_date,
            'close': close,
            'predicted_5d_return': float(ensemble_pred),
            'predicted_5d_return_pct': round(float(ensemble_pred) * 100, 2),
            'xgb_pred': float(xgb_pred),
            'lgb_pred': float(lgb_pred),
            'action': action,
            'score': round(float(score), 4),
            'rsi_6': round(float(df['rsi_6'].iloc[-1]), 1) if pd.notna(df['rsi_6'].iloc[-1]) else 50,
            'volatility': round(float(df['vol_20d'].iloc[-1] * np.sqrt(252)), 3) if pd.notna(df['vol_20d'].iloc[-1]) else 0,
        }
    except Exception as e:
        return None

# 批量预测
t1 = time.time()
results = []
success = 0

for i, code in enumerate(stock_list):
    result = predict_single(code)
    if result:
        results.append(result)
        success += 1

    if (i + 1) % 50 == 0 or i == len(stock_list) - 1:
        print(f"   预测进度: {i+1}/{len(stock_list)} | 成功: {success}")

print(f"\n✅ 预测完成: {len(results)}/{len(stock_list)} 只 | 耗时: {time.time()-t1:.1f}秒")

predict_loader.logout()

# ========== Step 3: 排序和输出 ==========
print("\n" + "=" * 70)
print("📊 Step 3: 结果分析")
print("=" * 70)

# 按预测收益排序
results.sort(key=lambda x: x['predicted_5d_return'], reverse=True)

# 信号分布
signals = {}
for r in results:
    a = r['action']
    signals[a] = signals.get(a, 0) + 1

print(f"\n📈 信号分布:")
for action, count in sorted(signals.items(), key=lambda x: -x[1]):
    pct = count / len(results) * 100
    emoji = {'STRONG_BUY': '🔥', 'BUY': '📈', 'HOLD': '➡️', 'WATCH': '👀'}.get(action, '❓')
    print(f"  {emoji} {action}: {count} ({pct:.1f}%)")

# 保存完整结果
os.makedirs('output', exist_ok=True)
timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
json_path = f'output/daily_prediction_{timestamp}.json'
with open(json_path, 'w', encoding='utf-8') as f:
    json.dump(results, f, ensure_ascii=False, indent=2)
print(f"\n💾 完整结果保存至: {json_path}")

# TOP10
print(f"\n{'='*70}")
print(f"🔥 TOP 10 买入推荐")
print(f"{'='*70}")
print(f"{'排名':<5} {'代码':<12} {'预测5日收益':<14} {'评分':<10} {'信号':<12} {'RSI':<8} {'最新价':<10} {'数据日期'}")
print(f"{'-'*70}")

buy_signals = ['STRONG_BUY', 'BUY']

for i, r in enumerate(results[:20]):
    prefix = "✅" if r['action'] in buy_signals else "  "
    print(f"{prefix} {i+1:<3} {r['code']:<12} {r['predicted_5d_return_pct']:>+8.2f}%     {r['score']:>8.4f}  {r['action']:<12} {r['rsi_6']:<8.1f} {r['close']:<10.2f} {r['last_date']}")

# ========== TOP 2 重点推荐 ==========
print(f"\n{'='*70}")
print(f"🏆 🏆 🏆  今日最值得买入的 2 支股票  🏆 🏆 🏆")
print(f"{'='*70}")

# 筛选 BUY/STRONG_BUY 并取前2
buy_list = [r for r in results if r['action'] in buy_signals]
top2 = buy_list[:2]

if len(top2) < 2:
    top2 = results[:2]

for i, r in enumerate(top2, 1):
    print(f"""
  🥇 第 {i} 推荐: {r['code']}
  {'─' * 40}
  📈 预测5日收益: {r['predicted_5d_return_pct']:+.2f}%
  📊 综合评分:    {r['score']}
  🎯 交易信号:    {r['action']}
  📉 RSI(6):      {r['rsi_6']}
  💰 最新收盘价:  {r['close']:.2f}
  📅 数据日期:    {r['last_date']}
  🌊 年化波动率:  {r['volatility']:.1%}
  🔷 XGBoost预测: {r['xgb_pred']:+.4f}
  🟢 LightGBM预测:{r['lgb_pred']:+.4f}
""")

print(f"{'='*70}")
print(f"✅ 全流程完成！")
print(f"{'='*70}")
