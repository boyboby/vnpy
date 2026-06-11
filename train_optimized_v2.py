#!/usr/bin/env python3
"""
模型优化 v2.0 - 预测未来一周收益最强股票
- 26个实用特征，最小数据30天
- 时间序列CV + RankIC评估
- XGBoost + LightGBM 双模型
"""
import warnings
warnings.filterwarnings('ignore')
import json, joblib, hashlib, time
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import r2_score
from scipy.stats import spearmanr
import lightgbm as lgb
import xgboost as xgb

t0 = time.time()
print("=" * 60)
print("🚀 模型优化 v2.0 - 预测周度最强收益股票")
print("=" * 60)

# ==================== 1. 加载数据 ====================
print("\n📥 智能加载缓存数据(去重)...")
with open("full_stock_pool.txt") as f:
    all_stocks = set(l.strip() for l in f if l.strip())
print(f"   全量池: {len(all_stocks)} 只")

cache_dir = Path("cache")
all_data = []
loaded_12m = loaded_6m = 0
for code in all_stocks:
    for m in [12, 6]:
        ck = f"{code}_{m}m"
        fn = hashlib.md5(ck.encode()).hexdigest() + ".json"
        cp = cache_dir / fn
        if not cp.exists(): continue
        try:
            with open(cp) as f: data = json.load(f)
            if 'data' not in data or len(data['data']) < 30: continue
            for row in data['data']:
                try:
                    d = row['date']
                    row['date'] = pd.to_datetime(d[:10] if isinstance(d,str) and ' ' in d else d)
                except: continue
            keep = {'date','code','open','high','low','close','volume','amount','turn','pctChg'}
            filtered = [{k: r.get(k) for k in keep if k in r} for r in data['data']]
            all_data.extend(filtered)
            if m == 12: loaded_12m += 1
            else: loaded_6m += 1
            break
        except: continue

print(f"   加载: 12m={loaded_12m}, 6m={loaded_6m}, 总记录={len(all_data)}")

# ==================== 2. DataFrame ====================
df = pd.DataFrame(all_data)
for col in ['open','high','low','close','volume','turn']:
    if col in df.columns: df[col] = pd.to_numeric(df[col], errors='coerce')
df = df.sort_values(['code','date']).reset_index(drop=True)
df = df.dropna(subset=['close'])
n_stocks = df['code'].nunique()
print(f"   股票: {n_stocks}, 日期: {df['date'].min().date()} ~ {df['date'].max().date()}")

# ==================== 3. 特征工程(26特征) ====================
print("\n🔧 特征工程 (26特征, 最少30日)…")

def calc_features(g):
    g = g.copy().sort_values('date')
    c = g['close']
    h,l,v = g['high'], g['low'], g['volume']
    
    # 收益 (3个)
    g['ret_1d'] = c.pct_change()
    g['ret_5d'] = c.pct_change(5)
    g['ret_10d'] = c.pct_change(10)
    
    # 均线偏离 (4个)
    for p in [5,10,20,30]:
        g[f'ma_ratio_{p}'] = c / (c.rolling(p).mean() + 1e-10)
    
    # 波动率 (3个)
    g['vol_5d'] = g['ret_1d'].rolling(5).std()
    g['vol_10d'] = g['ret_1d'].rolling(10).std()
    g['vol_20d'] = g['ret_1d'].rolling(20).std()
    
    # RSI (2个: 6,14)
    for p in [6,14]:
        d = c.diff()
        gain = d.clip(lower=0).rolling(p).mean()
        loss = (-d.clip(upper=0)).rolling(p).mean()
        g[f'rsi_{p}'] = 100 - 100/(1 + gain/(loss+1e-10))
    
    # MACD (3个)
    e12 = c.ewm(span=12, adjust=False).mean()
    e26 = c.ewm(span=26, adjust=False).mean()
    g['macd'] = e12 - e26
    g['macd_signal'] = g['macd'].ewm(span=9, adjust=False).mean()
    g['macd_hist'] = g['macd'] - g['macd_signal']
    
    # 布林带 (2个)
    bb_mid = c.rolling(20).mean()
    bb_std = c.rolling(20).std()
    g['bb_position'] = (c - bb_mid) / (2*bb_std + 1e-10)
    g['bb_width'] = (2*bb_std) / (bb_mid + 1e-10)
    
    # 成交量 (2个)
    g['vol_ma_5'] = v / (v.rolling(5).mean() + 1)
    g['vol_ma_20'] = v / (v.rolling(20).mean() + 1)
    
    # 动量 (2个)
    g['mom_5'] = c / c.shift(5) - 1
    g['mom_10'] = c / c.shift(10) - 1
    
    # 价格形态 (3个)
    g['hl_ratio'] = (h - l) / (c + 1e-10)
    g['hl_ma5'] = g['hl_ratio'].rolling(5).mean()
    g['accel_5'] = g['ret_5d'] - g['ret_5d'].shift(5)
    
    # 换手率 (2个)
    if 'turn' in g.columns:
        g['turn_ma5'] = g['turn'].rolling(5).mean()
        g['turn_ratio'] = g['turn'] / (g['turn_ma5'] + 1e-10)
    else:
        g['turn_ratio'] = g['vol_ma_20']
    
    return g

df = df.groupby('code', group_keys=False).apply(calc_features).reset_index(drop=True)

# ==================== 4. 目标变量 ====================
print("\n🎯 目标: 未来10日绝对收益")
df['target'] = df.groupby('code')['close'].shift(-10) / df['close'] - 1

features = [
    'ret_1d','ret_5d','ret_10d',
    'ma_ratio_5','ma_ratio_10','ma_ratio_20','ma_ratio_30',
    'vol_5d','vol_10d','vol_20d',
    'rsi_6','rsi_14',
    'macd','macd_signal','macd_hist',
    'bb_position','bb_width',
    'vol_ma_5','vol_ma_20',
    'mom_5','mom_10',
    'hl_ratio','hl_ma5','accel_5','turn_ratio',
]

d = df.dropna(subset=features + ['target'])
X = d[features].values
y = d['target'].values
print(f"   样本: {len(X):,} | 特征: {len(features)}")
print(f"   收益均值: {np.mean(y)*100:.2f}% | 标准差: {np.std(y)*100:.2f}%")

# ==================== 5. 标准化 ====================
scaler = StandardScaler()
X_s = scaler.fit_transform(X)

# ==================== 6. 训练 ====================
tscv = TimeSeriesSplit(n_splits=5)
print(f"\n🚀 训练...")

# XGBoost
t1 = time.time()
xgb_m = xgb.XGBRegressor(
    n_estimators=300, max_depth=6, learning_rate=0.03,
    subsample=0.7, colsample_bytree=0.7,
    reg_alpha=0.5, reg_lambda=1.0,
    min_child_weight=5, random_state=42, n_jobs=-1, verbosity=0)
r2_s, ic_s = [], []
for tr, te in tscv.split(X_s):
    xgb_m.fit(X_s[tr], y[tr], verbose=False)
    p = xgb_m.predict(X_s[te])
    r2_s.append(r2_score(y[te], p))
    ic, _ = spearmanr(y[te], p)
    ic_s.append(ic)
xgb_m.fit(X_s, y, verbose=False)
print(f"   XGB: R²={np.mean(r2_s):.5f}, RankIC={np.mean(ic_s):.4f}±{np.std(ic_s):.4f} ({time.time()-t1:.0f}s)")

# LightGBM
t1 = time.time()
lgb_m = lgb.LGBMRegressor(
    n_estimators=300, max_depth=6, learning_rate=0.03,
    subsample=0.7, colsample_bytree=0.7,
    reg_alpha=0.5, reg_lambda=1.0,
    min_child_samples=20, random_state=42, n_jobs=-1, verbose=-1)
r2_s, ic_s = [], []
for tr, te in tscv.split(X_s):
    lgb_m.fit(X_s[tr], y[tr])
    p = lgb_m.predict(X_s[te])
    r2_s.append(r2_score(y[te], p))
    ic, _ = spearmanr(y[te], p)
    ic_s.append(ic)
lgb_m.fit(X_s, y)
print(f"   LGB: R²={np.mean(r2_s):.5f}, RankIC={np.mean(ic_s):.4f}±{np.std(ic_s):.4f} ({time.time()-t1:.0f}s)")

# 全量RankIC
xp = xgb_m.predict(X_s)
lp = lgb_m.predict(X_s)
ep = (xp + lp) / 2
xic, _ = spearmanr(y, xp)
lic, _ = spearmanr(y, lp)
eic, _ = spearmanr(y, ep)

# ==================== 7. 保存 ====================
save_dir = Path("models_v14")
save_dir.mkdir(exist_ok=True)
joblib.dump(xgb_m, save_dir / "xgb_model_optimized.joblib")
joblib.dump(lgb_m, save_dir / "lgb_model_optimized.joblib")
joblib.dump(scaler, save_dir / "scaler_optimized.joblib")
joblib.dump(features, save_dir / "feature_cols_optimized.joblib")

meta = {
    'timestamp': datetime.now().isoformat(),
    'description': 'v2.0 未来10日最强收益预测',
    'target': '未来10日绝对收益',
    'sample_count': len(X), 'stock_count': n_stocks,
    'feature_count': len(features), 'features': features,
    'xgb_rank_ic': float(xic), 'lgb_rank_ic': float(lic),
    'ensemble_rank_ic': float(eic),
    'models': {
        'xgb': {'r2': float(np.mean(r2_s)), 'rank_ic': float(xic)},
        'lgb': {'r2': float(np.mean(r2_s)), 'rank_ic': float(lic)},
    }
}
with open(save_dir / "meta_optimized.json", 'w') as f:
    json.dump(meta, f, indent=2, ensure_ascii=False)

# ==================== 8. 特征重要性 ====================
print(f"\n📊 XGB TOP10 特征:")
imp = xgb_m.feature_importances_
for i in np.argsort(imp)[::-1][:10]:
    print(f"   {features[i]:<20} {imp[i]:.4f}")

print(f"\n{'='*60}")
print(f"📈 训练完成!")
print(f"   XGB RankIC={xic:.4f} | LGB RankIC={lic:.4f} | 集成={eic:.4f}")
print(f"   RankIC>0.02可接受, >0.04良好, >0.06优秀")
print(f"   耗时: {time.time()-t0:.1f}秒")
