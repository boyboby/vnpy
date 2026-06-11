#!/usr/bin/env python3
"""
使用缓存数据训练模型 v14.0
"""
import warnings
warnings.filterwarnings('ignore')

import json
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple, Dict, List
from datetime import datetime
import os

print("=" * 60)
print("📊 中证1000量化模型 v14.0 训练系统 (使用缓存数据)")
print("=" * 60)

# 加载缓存数据
print("\n📥 加载缓存数据...")
cache_dir = Path("cache")
cache_files = list(cache_dir.glob("*.json"))

all_data = []
for i, f in enumerate(cache_files):
    try:
        with open(f, 'r') as fp:
            data = json.load(fp)
            if 'data' in data and len(data['data']) > 50:
                for row in data['data']:
                    row['date'] = pd.to_datetime(row['date'])
                all_data.extend(data['data'])
    except:
        continue
    if (i + 1) % 500 == 0:
        print(f"   已处理 {i+1}/{len(cache_files)} 个缓存文件...")

print(f"   共加载 {len(all_data)} 条记录")

if len(all_data) == 0:
    print("❌ 没有找到有效数据")
    exit(1)

# 转换为DataFrame
df = pd.DataFrame(all_data)
df = df.rename(columns={
    'open': 'open', 'close': 'close', 'high': 'high', 
    'low': 'low', 'volume': 'volume', 'code': 'code', 'date': 'date'
})
df = df.sort_values(['code', 'date']).reset_index(drop=True)
print(f"   股票数量: {df['code'].nunique()}")

# 特征工程
print("\n🔧 特征工程...")

def calculate_features(df_group):
    """计算单只股票的特征"""
    df_group = df_group.copy().sort_values('date')
    
    # 收益率
    df_group['return_1d'] = df_group['close'].pct_change()
    df_group['return_5d'] = df_group['close'].pct_change(5)
    df_group['return_10d'] = df_group['close'].pct_change(10)
    
    # 移动平均
    for p in [5, 10, 20, 30]:
        df_group[f'ma{p}'] = df_group['close'].rolling(p).mean()
        df_group[f'ma_ratio_{p}'] = df_group['close'] / df_group[f'ma{p}']
    
    # 波动率
    df_group['volatility_5'] = df_group['return_1d'].rolling(5).std()
    df_group['volatility_20'] = df_group['return_1d'].rolling(20).std()
    
    # RSI
    for p in [6, 12]:
        delta = df_group['close'].diff()
        gain = delta.where(delta > 0, 0).rolling(p).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(p).mean()
        df_group[f'rsi{p}'] = 100 - (100 / (1 + gain / (loss + 1e-10)))
    
    # MACD
    ema12 = df_group['close'].ewm(span=12, adjust=False).mean()
    ema26 = df_group['close'].ewm(span=26, adjust=False).mean()
    df_group['macd'] = ema12 - ema26
    df_group['macd_signal'] = df_group['macd'].ewm(span=9, adjust=False).mean()
    
    # 成交量特征
    df_group['vol_ma5'] = df_group['volume'].rolling(5).mean()
    df_group['vol_ma20'] = df_group['volume'].rolling(20).mean()
    df_group['vol_ratio'] = df_group['volume'] / (df_group['vol_ma20'] + 1)
    
    # 动量
    df_group['momentum_5'] = df_group['close'] / df_group['close'].shift(5) - 1
    df_group['momentum_10'] = df_group['close'] / df_group['close'].shift(10) - 1
    
    # 布林带
    df_group['bb_mid20'] = df_group['close'].rolling(20).mean()
    df_group['bb_std20'] = df_group['close'].rolling(20).std()
    df_group['bb_position'] = (df_group['close'] - df_group['bb_mid20']) / (2 * df_group['bb_std20'] + 1e-10)
    
    return df_group

# 按股票分组计算特征
print("   计算技术指标...")
df = df.groupby('code', group_keys=False).apply(calculate_features)
df = df.reset_index(drop=True)

# 目标变量：未来5日收益率
df['target'] = df.groupby('code')['close'].shift(-5) / df['close'] - 1

# 选择特征列
feature_cols = [
    'return_1d', 'return_5d', 'return_10d',
    'ma_ratio_5', 'ma_ratio_10', 'ma_ratio_20', 'ma_ratio_30',
    'volatility_5', 'volatility_20',
    'rsi6', 'rsi12', 'macd', 'macd_signal',
    'vol_ratio', 'momentum_5', 'momentum_10', 'bb_position'
]

# 准备训练数据
df_clean = df.dropna(subset=feature_cols + ['target'])
X = df_clean[feature_cols].values
y = df_clean['target'].values

print(f"   训练样本: {len(X)}, 特征数: {len(feature_cols)}")

# 导入模型
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, StackingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import r2_score

try:
    import xgboost as xgb
    XGB_AVAILABLE = True
    print("   ✅ XGBoost 可用")
except:
    XGB_AVAILABLE = False
    print("   ⚠️ XGBoost 不可用")

try:
    import lightgbm as lgb
    LGB_AVAILABLE = True
    print("   ✅ LightGBM 可用")
except:
    LGB_AVAILABLE = False
    print("   ⚠️ LightGBM 不可用")

# 标准化
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 时间序列交叉验证
tscv = TimeSeriesSplit(n_splits=5)

results = {}

print("\n🚀 开始训练模型...")

# Random Forest
print("\n📊 训练 Random Forest...")
rf = RandomForestRegressor(
    n_estimators=200, max_depth=15, min_samples_split=5,
    max_features='sqrt', random_state=42, n_jobs=-1
)
rf_scores = []
for train_idx, test_idx in tscv.split(X_scaled):
    rf.fit(X_scaled[train_idx], y[train_idx])
    score = r2_score(y[test_idx], rf.predict(X_scaled[test_idx]))
    rf_scores.append(score)
rf.fit(X_scaled, y)
results['rf'] = {'model': rf, 'cv_score': np.mean(rf_scores)}
print(f"   RF CV R²: {np.mean(rf_scores):.4f} (+/- {np.std(rf_scores):.4f})")

# Gradient Boosting
print("\n📊 训练 Gradient Boosting...")
gb = GradientBoostingRegressor(
    n_estimators=200, max_depth=6, learning_rate=0.05,
    subsample=0.8, random_state=42
)
gb_scores = []
for train_idx, test_idx in tscv.split(X_scaled):
    gb.fit(X_scaled[train_idx], y[train_idx])
    score = r2_score(y[test_idx], gb.predict(X_scaled[test_idx]))
    gb_scores.append(score)
gb.fit(X_scaled, y)
results['gb'] = {'model': gb, 'cv_score': np.mean(gb_scores)}
print(f"   GB CV R²: {np.mean(gb_scores):.4f} (+/- {np.std(gb_scores):.4f})")

# XGBoost
if XGB_AVAILABLE:
    print("\n📊 训练 XGBoost...")
    xgb_model = xgb.XGBRegressor(
        n_estimators=200, max_depth=6, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1
    )
    xgb_scores = []
    for train_idx, test_idx in tscv.split(X_scaled):
        xgb_model.fit(X_scaled[train_idx], y[train_idx])
        score = r2_score(y[test_idx], xgb_model.predict(X_scaled[test_idx]))
        xgb_scores.append(score)
    xgb_model.fit(X_scaled, y)
    results['xgb'] = {'model': xgb_model, 'cv_score': np.mean(xgb_scores)}
    print(f"   XGB CV R²: {np.mean(xgb_scores):.4f} (+/- {np.std(xgb_scores):.4f})")

# LightGBM
if LGB_AVAILABLE:
    print("\n📊 训练 LightGBM...")
    lgb_model = lgb.LGBMRegressor(
        n_estimators=200, max_depth=6, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1, verbose=-1
    )
    lgb_scores = []
    for train_idx, test_idx in tscv.split(X_scaled):
        lgb_model.fit(X_scaled[train_idx], y[train_idx])
        score = r2_score(y[test_idx], lgb_model.predict(X_scaled[test_idx]))
        lgb_scores.append(score)
    lgb_model.fit(X_scaled, y)
    results['lgb'] = {'model': lgb_model, 'cv_score': np.mean(lgb_scores)}
    print(f"   LGB CV R²: {np.mean(lgb_scores):.4f} (+/- {np.std(lgb_scores):.4f})")

# 保存模型
save_dir = "models_v14"
Path(save_dir).mkdir(exist_ok=True)

print(f"\n💾 保存模型至 {save_dir}/...")
for name, data in results.items():
    joblib.dump(data['model'], f"{save_dir}/{name}_model.joblib")
    print(f"   ✅ {name}_model.joblib")

joblib.dump(scaler, f"{save_dir}/scaler.joblib")
joblib.dump(feature_cols, f"{save_dir}/feature_cols.joblib")

# 保存元数据
meta = {
    'timestamp': datetime.now().isoformat(),
    'sample_count': len(X),
    'feature_count': len(feature_cols),
    'features': feature_cols,
    'models': {name: {'cv_score': float(data['cv_score'])} for name, data in results.items()}
}
with open(f"{save_dir}/meta.json", 'w') as f:
    json.dump(meta, f, indent=2)

# 输出结果
print("\n" + "=" * 60)
print("📈 模型训练完成！")
print("=" * 60)
for name, data in sorted(results.items(), key=lambda x: x[1]['cv_score'], reverse=True):
    print(f"   {name.upper()}: R² = {data['cv_score']:.4f}")

best = max(results.items(), key=lambda x: x[1]['cv_score'])
print(f"\n🏆 最优模型: {best[0].upper()} (R²: {best[1]['cv_score']:.4f})")
