#!/usr/bin/env python3
"""快速模型训练 - 全量数据 + 存储芯片预测"""
import warnings
warnings.filterwarnings('ignore')
import json, joblib, hashlib
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import r2_score
import lightgbm as lgb
import xgboost as xgb
import time, os

t0 = time.time()
print("=" * 60)
print("🚀 快速模型训练 (XGB+LGB, 去重缓存)")
print("=" * 60)

# 1. 读取全量股票池
with open("zz1000_stocks.txt") as f:
    all_stocks = [l.strip() for l in f if l.strip()]
print(f"\n📋 全量股票池: {len(all_stocks)} 只")

# 2. 智能加载: 每只股票优先用12m缓存, 不存在则用6m
cache_dir = Path("cache")
all_data = []
loaded_12m = 0
loaded_6m = 0

for code in all_stocks:
    row_added = False
    # 优先12个月
    for m in [12, 6]:
        cache_key = f"{code}_{m}m"
        filename = hashlib.md5(cache_key.encode()).hexdigest() + ".json"
        cache_path = cache_dir / filename
        if not cache_path.exists():
            continue
        try:
            with open(cache_path, 'r') as f:
                data = json.load(f)
            if 'data' not in data or len(data['data']) < 30:
                continue
            for row in data['data']:
                try:
                    d = row['date']
                    row['date'] = pd.to_datetime(d[:10] if isinstance(d, str) and ' ' in d else d)
                except:
                    continue
            # 只保留必要的列
            keep_cols = {'date','code','open','high','low','close','volume','pctChg'}
            filtered = [{k: r[k] for k in keep_cols if k in r} for r in data['data']]
            all_data.extend(filtered)
            row_added = True
            if m == 12: loaded_12m += 1
            else: loaded_6m += 1
            break  # 优先12m, 不重复加载6m
        except:
            continue

print(f"   加载: 12m={loaded_12m}只, 6m={loaded_6m}只, 共{len(all_data)}条记录")

# 3. DataFrame
df = pd.DataFrame(all_data)
df = df.sort_values(['code','date']).reset_index(drop=True)
for col in ['open','high','low','close','volume']:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')
df = df.dropna(subset=['close'])
n_stocks = df['code'].nunique()
print(f"   股票数: {n_stocks}, 日期: {df['date'].min().date()} ~ {df['date'].max().date()}")

# 4. 特征工程 (轻量版, 快速计算)
print("\n🔧 特征工程...")
def calc_features(g):
    g = g.copy().sort_values('date')
    g['return_1d'] = g['close'].pct_change()
    g['return_5d'] = g['close'].pct_change(5)
    g['return_10d'] = g['close'].pct_change(10)
    for p in [5,10,20,30]:
        ma = g['close'].rolling(p).mean()
        g[f'ma_ratio_{p}'] = g['close'] / (ma + 1e-10)
    g['volatility_5'] = g['return_1d'].rolling(5).std()
    g['volatility_20'] = g['return_1d'].rolling(20).std()
    for p in [6,12]:
        d = g['close'].diff()
        gain = d.clip(lower=0).rolling(p).mean()
        loss = (-d.clip(upper=0)).rolling(p).mean()
        g[f'rsi{p}'] = 100 - 100/(1 + gain/(loss+1e-10))
    e12 = g['close'].ewm(span=12, adjust=False).mean()
    e26 = g['close'].ewm(span=26, adjust=False).mean()
    g['macd'] = e12 - e26
    g['macd_signal'] = g['macd'].ewm(span=9, adjust=False).mean()
    vm20 = g['volume'].rolling(20).mean()
    g['vol_ratio'] = g['volume'] / (vm20 + 1)
    g['momentum_5'] = g['close']/g['close'].shift(5) - 1
    g['momentum_10'] = g['close']/g['close'].shift(10) - 1
    bb_mid = g['close'].rolling(20).mean()
    bb_std = g['close'].rolling(20).std()
    g['bb_position'] = (g['close']-bb_mid)/(2*bb_std+1e-10)
    return g

df = df.groupby('code', group_keys=False).apply(calc_features).reset_index(drop=True)

feats = ['return_1d','return_5d','return_10d',
         'ma_ratio_5','ma_ratio_10','ma_ratio_20','ma_ratio_30',
         'volatility_5','volatility_20',
         'rsi6','rsi12','macd','macd_signal',
         'vol_ratio','momentum_5','momentum_10','bb_position']

df['target'] = df.groupby('code')['close'].shift(-5) / df['close'] - 1
d = df.dropna(subset=feats + ['target'])
X = d[feats].values
y = d['target'].values
print(f"   训练样本: {len(X):,}, 特征数: {len(feats)}")

# 5. 标准化
scaler = StandardScaler()
X_s = scaler.fit_transform(X)

# 6. 快速训练 (只用XGBoost+LightGBM, 不用RF)
tscv = TimeSeriesSplit(n_splits=5)
results = {}
print("\n🚀 训练 (XGBoost + LightGBM)...")

# XGBoost
t1 = time.time()
xgb_m = xgb.XGBRegressor(
    n_estimators=200, max_depth=6, learning_rate=0.05,
    subsample=0.8, colsample_bytree=0.8, reg_alpha=0.5, reg_lambda=1,
    random_state=42, n_jobs=-1, verbosity=0)
scores = []
for tr, te in tscv.split(X_s):
    xgb_m.fit(X_s[tr], y[tr], verbose=False)
    scores.append(r2_score(y[te], xgb_m.predict(X_s[te])))
xgb_m.fit(X_s, y, verbose=False)
results['xgb'] = {'model': xgb_m, 'cv': np.mean(scores), 'std': np.std(scores)}
print(f"   XGB: R²={np.mean(scores):.4f}±{np.std(scores):.4f} ({time.time()-t1:.1f}s)")

# LightGBM
t1 = time.time()
lgb_m = lgb.LGBMRegressor(
    n_estimators=200, max_depth=6, learning_rate=0.05,
    subsample=0.8, colsample_bytree=0.8, reg_alpha=0.5, reg_lambda=1,
    min_child_samples=20, random_state=42, n_jobs=-1, verbose=-1)
scores = []
for tr, te in tscv.split(X_s):
    lgb_m.fit(X_s[tr], y[tr])
    scores.append(r2_score(y[te], lgb_m.predict(X_s[te])))
lgb_m.fit(X_s, y)
results['lgb'] = {'model': lgb_m, 'cv': np.mean(scores), 'std': np.std(scores)}
print(f"   LGB: R²={np.mean(scores):.4f}±{np.std(scores):.4f} ({time.time()-t1:.1f}s)")

# 7. 保存
save_dir = Path("models_v14")
save_dir.mkdir(exist_ok=True)
for name, r in results.items():
    joblib.dump(r['model'], save_dir / f"{name}_model.joblib")
joblib.dump(scaler, save_dir / "scaler.joblib")
joblib.dump(feats, save_dir / "feature_cols.joblib")

# 特征重要性
print("\n📊 XGB TOP10 特征:")
imp = results['xgb']['model'].feature_importances_
idx = np.argsort(imp)[::-1][:10]
for i in idx:
    print(f"   {feats[i]:<20} {imp[i]:.4f}")

meta = {
    'timestamp': datetime.now().isoformat(),
    'sample_count': len(X),
    'stock_count': n_stocks,
    'feature_count': len(feats),
    'models': {n: {'cv_score': float(r['cv']), 'cv_std': float(r['std'])} for n, r in results.items()}
}
with open(save_dir / "meta.json", 'w') as f:
    json.dump(meta, f, indent=2)

print(f"\n{'='*60}")
print("📈 训练完成!")
for n, r in sorted(results.items(), key=lambda x: x[1]['cv'], reverse=True):
    print(f"   {n.upper()}: R²={r['cv']:.4f} (±{r['std']:.4f})")
best = max(results.items(), key=lambda x: x[1]['cv'])
print(f"🏆 最优: {best[0].upper()} (R²={best[1]['cv']:.4f})")
print(f"⏱  总耗时: {time.time()-t0:.1f}秒")
