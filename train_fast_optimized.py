#!/usr/bin/env python3
"""
优化版模型训练 - 使用XGBoost和LightGBM (高速训练)
"""
import warnings
warnings.filterwarnings('ignore')

import json
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
import time

print("=" * 70)
print("🚀 优化版模型训练系统 (XGBoost + LightGBM)")
print("=" * 70)

start_time = time.time()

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
    if (i + 1) % 1000 == 0:
        print(f"   已处理 {i+1}/{len(cache_files)} 个缓存文件...")

print(f"   共加载 {len(all_data)} 条记录")

df = pd.DataFrame(all_data)
df = df.sort_values(['code', 'date']).reset_index(drop=True)
print(f"   股票数量: {df['code'].nunique()}")

# 特征工程
print("\n🔧 特征工程...")

def calculate_features(df_group):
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
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import r2_score, mean_squared_error

import xgboost as xgb
import lightgbm as lgb

print("   ✅ XGBoost 和 LightGBM 可用")

# 标准化
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 时间序列交叉验证
tscv = TimeSeriesSplit(n_splits=5)

results = {}

print("\n🚀 开始训练模型...")

# XGBoost (优化参数)
print("\n📊 训练 XGBoost (优化版)...")
t0 = time.time()
xgb_model = xgb.XGBRegressor(
    n_estimators=300,
    max_depth=8,
    learning_rate=0.03,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=3,
    reg_alpha=0.1,
    reg_lambda=1.0,
    random_state=42,
    n_jobs=-1,
    tree_method='hist'  # 快速训练
)
xgb_scores = []
for fold, (train_idx, test_idx) in enumerate(tscv.split(X_scaled)):
    xgb_model.fit(X_scaled[train_idx], y[train_idx])
    score = r2_score(y[test_idx], xgb_model.predict(X_scaled[test_idx]))
    xgb_scores.append(score)
    print(f"   Fold {fold+1}: R² = {score:.4f}")

xgb_model.fit(X_scaled, y)
xgb_time = time.time() - t0
results['xgb'] = {'model': xgb_model, 'cv_score': np.mean(xgb_scores), 'time': xgb_time}
print(f"   XGB CV R²: {np.mean(xgb_scores):.4f} (+/- {np.std(xgb_scores):.4f})")
print(f"   训练时间: {xgb_time:.1f}秒")

# LightGBM (优化参数)
print("\n📊 训练 LightGBM (优化版)...")
t0 = time.time()
lgb_model = lgb.LGBMRegressor(
    n_estimators=300,
    max_depth=8,
    learning_rate=0.03,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_samples=20,
    reg_alpha=0.1,
    reg_lambda=1.0,
    random_state=42,
    n_jobs=-1,
    verbose=-1
)
lgb_scores = []
for fold, (train_idx, test_idx) in enumerate(tscv.split(X_scaled)):
    lgb_model.fit(X_scaled[train_idx], y[train_idx])
    score = r2_score(y[test_idx], lgb_model.predict(X_scaled[test_idx]))
    lgb_scores.append(score)
    print(f"   Fold {fold+1}: R² = {score:.4f}")

lgb_model.fit(X_scaled, y)
lgb_time = time.time() - t0
results['lgb'] = {'model': lgb_model, 'cv_score': np.mean(lgb_scores), 'time': lgb_time}
print(f"   LGB CV R²: {np.mean(lgb_scores):.4f} (+/- {np.std(lgb_scores):.4f})")
print(f"   训练时间: {lgb_time:.1f}秒")

# 集成模型
print("\n📊 创建集成模型...")
ensemble_pred = (xgb_model.predict(X_scaled) + lgb_model.predict(X_scaled)) / 2
ensemble_r2 = r2_score(y, ensemble_pred)
print(f"   集成模型 R²: {ensemble_r2:.4f}")

# 保存模型
save_dir = "models_v14"
Path(save_dir).mkdir(exist_ok=True)

print(f"\n💾 保存模型至 {save_dir}/...")
for name, data in results.items():
    joblib.dump(data['model'], f"{save_dir}/{name}_model_optimized.joblib")
    print(f"   ✅ {name}_model_optimized.joblib (CV R²: {data['cv_score']:.4f})")

joblib.dump(scaler, f"{save_dir}/scaler_optimized.joblib")
joblib.dump(feature_cols, f"{save_dir}/feature_cols_optimized.joblib")

# 保存元数据
meta = {
    'timestamp': datetime.now().isoformat(),
    'sample_count': len(X),
    'feature_count': len(feature_cols),
    'features': feature_cols,
    'models': {name: {'cv_score': float(data['cv_score']), 'time': float(data['time'])} for name, data in results.items()},
    'ensemble_r2': float(ensemble_r2)
}
with open(f"{save_dir}/meta_optimized.json", 'w') as f:
    json.dump(meta, f, indent=2)

# 输出结果
total_time = time.time() - start_time
print("\n" + "=" * 70)
print("📊 训练完成!")
print("=" * 70)
print(f"   总样本: {len(X)}")
print(f"   总耗时: {total_time:.1f}秒 ({total_time/60:.1f}分钟)")
print(f"   XGBoost CV R²: {results['xgb']['cv_score']:.4f}")
print(f"   LightGBM CV R²: {results['lgb']['cv_score']:.4f}")
print(f"   集成模型 R²: {ensemble_r2:.4f}")
print("\n💾 模型已保存至 models_v14/")
