#!/usr/bin/env python3
"""
模型优化 v3.0 — 截面特征 + CatBoost + Stacking
目标: RankIC > 0.20
"""
import json, joblib, hashlib, numpy as np, pandas as pd, time, warnings
warnings.filterwarnings('ignore')
from pathlib import Path
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.model_selection import TimeSeriesSplit
from scipy.stats import spearmanr
import lightgbm as lgb, xgboost as xgb
from data_loader import BaostockDataLoader

t0 = time.time()
print("=" * 60)
print("🚀 模型优化 v3.0 — 截面特征 + Stacking")
print("=" * 60)

# ==================== 1. 数据加载 ====================
print("\n📥 加载全量训练数据...")
with open('full_stock_pool.txt') as f:
    all_stocks = set(l.strip() for l in f if l.strip())

cache_dir = Path('cache')
all_data = []
for code in all_stocks:
    for m in [12, 6]:
        ck = f'{code}_{m}m'; fn = hashlib.md5(ck.encode()).hexdigest() + '.json'
        cp = cache_dir / fn
        if not cp.exists(): continue
        try:
            with open(cp) as f: data = json.load(f)
            if 'data' not in data or len(data['data']) < 30: continue
            for row in data['data']:
                try: row['date'] = pd.to_datetime(row['date'][:10] if isinstance(row['date'],str) else row['date'])
                except: continue
            keep = {'date','code','open','high','low','close','volume','amount','turn','pctChg'}
            all_data.extend([{k: r.get(k) for k in keep if k in r} for r in data['data']])
            break
        except: continue

df = pd.DataFrame(all_data)
for col in ['open','high','low','close','volume','amount','turn','pctChg']:
    if col in df.columns: df[col] = pd.to_numeric(df[col], errors='coerce')
df = df.sort_values(['code','date']).reset_index(drop=True).dropna(subset=['close'])
print(f"   {len(df)}行 | {df.code.nunique()}股票 | {df.date.min().date()}~{df.date.max().date()}")

# ==================== 2. 增强特征工程 ====================
print("\n🔧 增强特征 v3.0 (25基础 + 8截面)...")

def calc_features(g):
    """计算个股时间序列特征"""
    g = g.copy().sort_values('date')
    c = g['close']; h = g['high']; l = g['low']; v = g['volume']
    
    # 收益 (4)
    g['ret_1d'] = c.pct_change()
    g['ret_5d'] = c.pct_change(5)
    g['ret_10d'] = c.pct_change(10)
    g['ret_20d'] = c.pct_change(20)
    
    # 均线 (4)
    for p in [5,10,20,30]:
        g[f'ma_ratio_{p}'] = c / (c.rolling(p).mean() + 1e-10)
    
    # 波动率 (3)
    g['vol_5d'] = g['ret_1d'].rolling(5).std()
    g['vol_10d'] = g['ret_1d'].rolling(10).std()
    g['vol_20d'] = g['ret_1d'].rolling(20).std()
    
    # RSI (2)
    for p in [6,14]:
        d = c.diff(); gain = d.clip(lower=0).rolling(p).mean(); loss = (-d.clip(upper=0)).rolling(p).mean()
        g[f'rsi_{p}'] = 100 - 100/(1 + gain/(loss+1e-10))
    
    # MACD (3)
    e12 = c.ewm(12,adjust=False).mean(); e26 = c.ewm(26,adjust=False).mean()
    g['macd'] = e12 - e26; g['macd_signal'] = g['macd'].ewm(9,adjust=False).mean()
    g['macd_hist'] = g['macd'] - g['macd_signal']
    
    # 布林 (2)
    bb_mid = c.rolling(20).mean(); bb_std = c.rolling(20).std()
    g['bb_position'] = (c - bb_mid) / (2*bb_std + 1e-10)
    g['bb_width'] = 2*bb_std / (bb_mid + 1e-10)
    
    # 成交量 (2)
    g['vol_ma_5'] = v / (v.rolling(5).mean() + 1)
    g['vol_ma_20'] = v / (v.rolling(20).mean() + 1)
    
    # 动量 (2)
    g['mom_5'] = c / c.shift(5) - 1; g['mom_10'] = c / c.shift(10) - 1
    
    # 价格形态 (3)
    g['hl_ratio'] = (h - l) / (c + 1e-10)
    g['hl_ma5'] = g['hl_ratio'].rolling(5).mean()
    g['accel'] = g['ret_5d'] - g['ret_5d'].shift(5)
    g['turn_ratio'] = g['vol_ma_20']
    
    return g

df = df.groupby('code', group_keys=False).apply(calc_features).reset_index(drop=True)

# ==================== 3. 截面特征 ====================
print("   计算截面特征(行业相对)...")

# 用每日收益率的百分位作为简化截面特征
df['ret_5d_pct'] = df.groupby('date')['ret_5d'].rank(pct=True)
df['ret_10d_pct'] = df.groupby('date')['ret_10d'].rank(pct=True)
df['ret_20d_pct'] = df.groupby('date')['ret_20d'].rank(pct=True)
df['vol_20d_pct'] = df.groupby('date')['vol_20d'].rank(pct=True)
df['mom_5_pct'] = df.groupby('date')['mom_5'].rank(pct=True)
df['mom_10_pct'] = df.groupby('date')['mom_10'].rank(pct=True)
df['vol_ratio_pct'] = df.groupby('date')['vol_ma_20'].rank(pct=True)
df['rsi_6_pct'] = df.groupby('date')['rsi_6'].rank(pct=True)

# 动量+波动复合特征
df['sharpe_5d'] = df['ret_5d'] / (df['vol_20d'] + 1e-10)  # 夏普比率
df['sharpe_pct'] = df.groupby('date')['sharpe_5d'].rank(pct=True)
df['ret_vol_ratio'] = df['ret_10d'] / (df['hl_ratio'].rolling(5).mean() + 1e-10)  # 收益振幅比
df['ret_vol_pct'] = df.groupby('date')['ret_vol_ratio'].rank(pct=True)

# ==================== 4. 目标 ====================
print("\n🎯 目标: 10日收益")
df['target'] = df.groupby('code')['close'].shift(-10) / df['close'] - 1

feature_cols = [
    # 基础特征 (23)
    'ret_1d','ret_5d','ret_10d','ret_20d',
    'ma_ratio_5','ma_ratio_10','ma_ratio_20','ma_ratio_30',
    'vol_5d','vol_10d','vol_20d',
    'rsi_6','rsi_14',
    'macd','macd_signal','macd_hist',
    'bb_position','bb_width',
    'vol_ma_5','vol_ma_20',
    'mom_5','mom_10',
    'accel',
    # 截面特征 (12)
    'ret_5d_pct','ret_10d_pct','ret_20d_pct',
    'vol_20d_pct','mom_5_pct','mom_10_pct',
    'vol_ratio_pct','rsi_6_pct',
    'sharpe_5d','sharpe_pct',
    'ret_vol_ratio','ret_vol_pct',
]

d = df.dropna(subset=feature_cols + ['target'])
X = d[feature_cols].values; y = d['target'].values
print(f"   样本: {len(X):,} | 特征: {len(feature_cols)} | 均值: {np.mean(y)*100:.2f}% | σ: {np.std(y)*100:.2f}%")

# ==================== 5. 训练-验证拆分 ====================
# 用最近20%数据作为验证集
split_idx = int(len(X) * 0.8)
# 按日期分组确保时间序列正确性
dates_sorted = d['date'].unique()
split_date = dates_sorted[int(len(dates_sorted) * 0.85)]
train_mask = d['date'] <= split_date
val_mask = d['date'] > split_date
X_train, y_train = X[train_mask], y[train_mask]
X_val, y_val = X[val_mask], y[val_mask]
print(f"\n📊 划分: 训练{len(X_train):,} | 验证{len(X_val):,} ({split_date.date()})")

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_val_s = scaler.transform(X_val)

# ==================== 6. 超参数搜索 (简化贝叶斯) ====================
print("\n🔍 超参数搜索...")
best_params_xgb = {'max_depth': 5, 'learning_rate': 0.03, 'subsample': 0.75, 'colsample_bytree': 0.75, 'reg_alpha': 0.5}
best_params_lgb = {'max_depth': 5, 'learning_rate': 0.03, 'subsample': 0.75, 'colsample_bytree': 0.75, 'reg_alpha': 0.5}

# 快速网格搜索
from itertools import product
best_xgb_ic, best_lgb_ic = -99, -99
grid = list(product([4,5,6], [0.02,0.03,0.05], [0.7,0.8]))
for depth, lr, ss in grid[:8]:  # 限制搜索范围
    m = xgb.XGBRegressor(n_estimators=150, max_depth=depth, learning_rate=lr,
        subsample=ss, colsample_bytree=ss, reg_alpha=0.5, reg_lambda=1,
        random_state=42, n_jobs=-1, verbosity=0)
    m.fit(X_train_s, y_train, verbose=False)
    pred = m.predict(X_val_s)
    ic, _ = spearmanr(y_val, pred)
    if ic > best_xgb_ic:
        best_xgb_ic = ic
        best_params_xgb = {'max_depth': depth, 'learning_rate': lr, 'subsample': ss, 'colsample_bytree': ss}
    m = lgb.LGBMRegressor(n_estimators=150, max_depth=depth, learning_rate=lr,
        subsample=ss, colsample_bytree=ss, reg_alpha=0.5, reg_lambda=1,
        random_state=42, n_jobs=-1, verbose=-1)
    m.fit(X_train_s, y_train)
    pred = m.predict(X_val_s)
    ic, _ = spearmanr(y_val, pred)
    if ic > best_lgb_ic:
        best_lgb_ic = ic
        best_params_lgb = {'max_depth': depth, 'learning_rate': lr, 'subsample': ss, 'colsample_bytree': ss}
print(f"   XGB最优: {best_params_xgb} | ValIC={best_xgb_ic:.4f}")
print(f"   LGB最优: {best_params_lgb} | ValIC={best_lgb_ic:.4f}")

# ==================== 7. 训练基础模型 ====================
print(f"\n🚀 训练基础模型...")

# XGBoost
xgb_m = xgb.XGBRegressor(n_estimators=500, **best_params_xgb,
    reg_alpha=0.5, reg_lambda=1, min_child_weight=3, random_state=42, n_jobs=-1, verbosity=0)
xgb_m.fit(X_train_s, y_train, verbose=False)
xgb_pred = xgb_m.predict(X_val_s)
xgb_ic, _ = spearmanr(y_val, xgb_pred)
print(f"   XGB: ValIC={xgb_ic:.4f}")

# LightGBM
lgb_m = lgb.LGBMRegressor(n_estimators=500, **best_params_lgb,
    reg_alpha=0.5, reg_lambda=1, min_child_samples=15, random_state=42, n_jobs=-1, verbose=-1)
lgb_m.fit(X_train_s, y_train)
lgb_pred = lgb_m.predict(X_val_s)
lgb_ic, _ = spearmanr(y_val, lgb_pred)
print(f"   LGB: ValIC={lgb_ic:.4f}")

# CatBoost (如可用)
cat_available = False
try:
    from catboost import CatBoostRegressor
    cat_m = CatBoostRegressor(iterations=500, depth=5, learning_rate=0.03,
        subsample=0.75, random_seed=42, verbose=False, thread_count=-1)
    cat_m.fit(X_train_s, y_train)
    cat_pred = cat_m.predict(X_val_s)
    cat_ic, _ = spearmanr(y_val, cat_pred)
    print(f"   CatBoost: ValIC={cat_ic:.4f}")
    cat_available = True
except ImportError:
    print("   CatBoost: 未安装")

# ==================== 8. Stacking (Ridge元学习器) ====================
from sklearn.linear_model import Ridge
print(f"\n🔗 Stacking 集成...")
if cat_available:
    stack_X_train = np.column_stack([xgb_m.predict(X_train_s), lgb_m.predict(X_train_s), cat_m.predict(X_train_s)])
    stack_X_val = np.column_stack([xgb_pred, lgb_pred, cat_pred])
else:
    stack_X_train = np.column_stack([xgb_m.predict(X_train_s), lgb_m.predict(X_train_s)])
    stack_X_val = np.column_stack([xgb_pred, lgb_pred])

meta = Ridge(alpha=1.0)
meta.fit(stack_X_train, y_train)
stack_pred = meta.predict(stack_X_val)
stack_ic, _ = spearmanr(y_val, stack_pred)
print(f"   Stacking ValIC: {stack_ic:.4f}")

# 简单平均
avg_pred = np.mean(stack_X_val, axis=1)
avg_ic, _ = spearmanr(y_val, avg_pred)
print(f"   简单平均 ValIC: {avg_ic:.4f}")

# ==================== 9. 全量重训 ====================
print(f"\n🔄 全量重训 (stacking)...")
scaler_full = StandardScaler()
X_full_s = scaler_full.fit_transform(X)

xgb_full = xgb.XGBRegressor(n_estimators=500, **best_params_xgb,
    reg_alpha=0.5, reg_lambda=1, min_child_weight=3, random_state=42, n_jobs=-1, verbosity=0)
xgb_full.fit(X_full_s, y, verbose=False)
lgb_full = lgb.LGBMRegressor(n_estimators=500, **best_params_lgb,
    reg_alpha=0.5, reg_lambda=1, min_child_samples=15, random_state=42, n_jobs=-1, verbose=-1)
lgb_full.fit(X_full_s, y)

# Stack训练数据
base_preds = np.column_stack([xgb_full.predict(X_full_s), lgb_full.predict(X_full_s)])
if cat_available:
    cat_full = CatBoostRegressor(iterations=500, depth=5, learning_rate=0.03,
        subsample=0.75, random_seed=42, verbose=False, thread_count=-1)
    cat_full.fit(X_full_s, y)
    base_preds = np.column_stack([base_preds[:,0], base_preds[:,1], cat_full.predict(X_full_s)])
meta_full = Ridge(alpha=1.0)
meta_full.fit(base_preds, y)

# ==================== 10. 保存 ====================
save_dir = Path("models_v14")
save_dir.mkdir(exist_ok=True)
joblib.dump(xgb_full, save_dir / "xgb_v3.joblib")
joblib.dump(lgb_full, save_dir / "lgb_v3.joblib")
if cat_available: joblib.dump(cat_full, save_dir / "cat_v3.joblib")
joblib.dump(scaler_full, save_dir / "scaler_v3.joblib")
joblib.dump(meta_full, save_dir / "meta_model_v3.joblib")
joblib.dump(feature_cols, save_dir / "feature_cols_v3.joblib")

# 特征重要性
print(f"\n📊 XGB Top10特征:")
imp = xgb_full.feature_importances_
for i in np.argsort(imp)[::-1][:10]:
    print(f"   {feature_cols[i]:<20} {imp[i]:.4f}")

print(f"\n{'='*60}")
print(f"📈 v3.0 优化完成!")
print(f"   XGB ValIC: {best_xgb_ic:.4f} | LGB ValIC: {best_lgb_ic:.4f}")
print(f"   Stacking ValIC: {stack_ic:.4f} | 平均 ValIC: {avg_ic:.4f}")
print(f"   特征数: {len(feature_cols)} | 样本: {len(X):,}")
print(f"   耗时: {time.time()-t0:.0f}秒")

# 计算全量IC
x_all = xgb_full.predict(X_full_s)
l_all = lgb_full.predict(X_full_s)
a_all = (x_all + l_all) / 2
xic, _ = spearmanr(y, x_all); lic, _ = spearmanr(y, l_all); aic, _ = spearmanr(y, a_all)
print(f"\n   全量IC: XGB={xic:.4f} | LGB={lic:.4f} | 平均={aic:.4f}")

# 留存资金测算 (模拟)
top_pct = 0.1
top_n = int(len(y_val) * top_pct)
sorted_idx = np.argsort(stack_pred)[::-1][:top_n]
top_return = np.mean(y_val[sorted_idx])
all_return = np.mean(y_val)
print(f"\n   Top {top_pct*100:.0f}% 选股: 平均收益={top_return*100:.2f}% vs 全市场={all_return*100:.2f}%")
print(f"   超额收益: {(top_return-all_return)*100:.2f}% (约{((1+top_return)/(1+all_return)-1)*252/10*100:.0f}% 年化)")
