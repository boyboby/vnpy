#!/usr/bin/env python3
"""
模型 v4.0 — 概率校准 + 置信度分层
目标: Top-5% 预测准确率 > 80%
策略: 分类模型 + 概率校准 + 置信度区间
"""
import json, joblib, hashlib, numpy as np, pandas as pd, time, warnings
warnings.filterwarnings('ignore')
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from scipy.stats import spearmanr
import lightgbm as lgb, xgboost as xgb
from data_loader import BaostockDataLoader

t0 = time.time()
print("=" * 60)
print("🎯 模型 v4.0 — 概率校准 + 置信度分层")
print("=" * 60)

# ==================== 1. 数据 ====================
print("\n📥 加载训练数据...")
with open('full_stock_pool.txt') as f: all_stocks = set(l.strip() for l in f if l.strip())
cache_dir = Path('cache'); all_data = []
for code in all_stocks:
    for m in [12, 6]:
        ck = f'{code}_{m}m'; fn = hashlib.md5(ck.encode()).hexdigest() + '.json'
        if not (cache_dir/fn).exists(): continue
        try:
            with open(cache_dir/fn) as f: data = json.load(f)
            if 'data' not in data or len(data['data']) < 30: continue
            for row in data['data']:
                try: row['date'] = pd.to_datetime(row['date'][:10] if isinstance(row['date'],str) else row['date'])
                except: continue
            keep = {'date','code','open','high','low','close','volume','turn'}
            all_data.extend([{k: r.get(k) for k in keep if k in r} for r in data['data']])
            break
        except: continue

df = pd.DataFrame(all_data)
for col in ['open','high','low','close','volume']:
    if col in df.columns: df[col] = pd.to_numeric(df[col], errors='coerce')
df = df.sort_values(['code','date']).reset_index(drop=True).dropna(subset=['close'])
print(f"   {len(df)}行 | {df.code.nunique()}股票 | {df.date.min().date()}~{df.date.max().date()}")

# ==================== 2. 特征 ====================
def fe(g):
    g=g.copy().sort_values('date'); c=g['close']; h=g['high']; l=g['low']; v=g['volume']
    g['ret_1d']=c.pct_change(); g['ret_5d']=c.pct_change(5); g['ret_10d']=c.pct_change(10); g['ret_20d']=c.pct_change(20)
    for p in[5,10,20,30]: g[f'ma_ratio_{p}']=c/(c.rolling(p).mean()+1e-10)
    g['vol_5d']=g['ret_1d'].rolling(5).std(); g['vol_10d']=g['ret_1d'].rolling(10).std(); g['vol_20d']=g['ret_1d'].rolling(20).std()
    for p in[6,14]:
        d=c.diff(); gain=d.clip(lower=0).rolling(p).mean(); loss=(-d.clip(upper=0)).rolling(p).mean()
        g[f'rsi_{p}']=100-100/(1+gain/(loss+1e-10))
    e12=c.ewm(12,adjust=False).mean(); e26=c.ewm(26,adjust=False).mean()
    g['macd']=e12-e26; g['macd_signal']=g['macd'].ewm(9,adjust=False).mean(); g['macd_hist']=g['macd']-g['macd_signal']
    bb_mid=c.rolling(20).mean(); bb_std=c.rolling(20).std()
    g['bb_position']=(c-bb_mid)/(2*bb_std+1e-10); g['bb_width']=2*bb_std/(bb_mid+1e-10)
    g['vol_ma_5']=v/(v.rolling(5).mean()+1); g['vol_ma_20']=v/(v.rolling(20).mean()+1)
    g['mom_5']=c/c.shift(5)-1; g['mom_10']=c/c.shift(10)-1
    g['hl_ratio']=(h-l)/(c+1e-10); g['hl_ma5']=g['hl_ratio'].rolling(5).mean()
    g['accel']=g['ret_5d']-g['ret_5d'].shift(5); g['turn_ratio']=g['vol_ma_20']
    return g

df = df.groupby('code', group_keys=False).apply(fe).reset_index(drop=True)

# 截面
for col in ['ret_5d','ret_10d','ret_20d','vol_20d','mom_5','mom_10','vol_ma_20','rsi_6']:
    df[f'{col}_pct'] = df.groupby('date')[col].rank(pct=True)
df['sharpe_5d'] = df['ret_5d']/(df['vol_20d']+1e-10); df['sharpe_pct'] = df.groupby('date')['sharpe_5d'].rank(pct=True)

feature_cols = [
    'ret_1d','ret_5d','ret_10d','ret_20d','ma_ratio_5','ma_ratio_10','ma_ratio_20','ma_ratio_30',
    'vol_5d','vol_10d','vol_20d','rsi_6','rsi_14','macd','macd_signal','macd_hist',
    'bb_position','bb_width','vol_ma_5','vol_ma_20','mom_5','mom_10','accel',
    'ret_5d_pct','ret_10d_pct','ret_20d_pct','vol_20d_pct','mom_5_pct','mom_10_pct',
    'vol_ma_20_pct','rsi_6_pct','sharpe_pct',
]

# ==================== 3. 分类目标: Top-20% ====================
print("\n🎯 分类目标: 未来10日收益是否进入Top-20%")
df['future_ret'] = df.groupby('code')['close'].shift(-10) / df['close'] - 1
df['target'] = 0  # 默认负样本
# 每天排名，前20%为正样本
df['target'] = df.groupby('date')['future_ret'].transform(
    lambda x: (x >= x.quantile(0.8)).astype(int))

d = df.dropna(subset=feature_cols + ['target','future_ret'])
X = d[feature_cols].values; y = d['target'].values
print(f"   正样本率: {y.mean()*100:.1f}% | 样本: {len(X):,}")

# 划分
dates = d['date'].unique(); split_date = dates[int(len(dates)*0.85)]
train_idx = d['date'] <= split_date; val_idx = d['date'] > split_date
X_train, y_train = X[train_idx], y[train_idx]
X_val, y_val = X[val_idx], y[val_idx]
print(f"   训练: {len(X_train):,} | 验证: {len(X_val):,} (日期>{split_date.date()})")

# ==================== 4. 训练分类模型 ====================
print(f"\n🚀 训练分类模型...")
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train); X_val_s = scaler.transform(X_val)

# XGBoost 分类
xgb_clf = xgb.XGBClassifier(n_estimators=500, max_depth=5, learning_rate=0.03,
    subsample=0.8, colsample_bytree=0.8, reg_alpha=0.5, scale_pos_weight=(1-y.mean())/y.mean(),
    random_state=42, n_jobs=-1, verbosity=0)
xgb_clf.fit(X_train_s, y_train)
xgb_proba = xgb_clf.predict_proba(X_val_s)[:, 1]
xgb_auc = roc_auc_score(y_val, xgb_proba)
print(f"   XGB AUC: {xgb_auc:.4f}")

# LightGBM 分类
lgb_clf = lgb.LGBMClassifier(n_estimators=500, max_depth=5, learning_rate=0.03,
    subsample=0.8, colsample_bytree=0.8, reg_alpha=0.5, class_weight='balanced',
    random_state=42, n_jobs=-1, verbose=-1)
lgb_clf.fit(X_train_s, y_train)
lgb_proba = lgb_clf.predict_proba(X_val_s)[:, 1]
lgb_auc = roc_auc_score(y_val, lgb_proba)
print(f"   LGB AUC: {lgb_auc:.4f}")

# 集成概率
ens_proba = (xgb_proba + lgb_proba) / 2
ens_auc = roc_auc_score(y_val, ens_proba)
print(f"   集成 AUC: {ens_auc:.4f}")

# ==================== 5. 概率校准 ====================
print(f"\n📐 概率校准...")
calibrator = LogisticRegression()
calibrator.fit(ens_proba.reshape(-1,1), y_val)
cal_proba = calibrator.predict_proba(ens_proba.reshape(-1,1))[:,1]
cal_brier = brier_score_loss(y_val, cal_proba)
print(f"   校准后Brier: {cal_brier:.4f}")

# ==================== 6. 置信度分层分析 ====================
print(f"\n📊 置信度分层分析 (验证集 {len(y_val):,} 样本):")
percentiles = [95, 90, 80, 70, 50]
for p in percentiles:
    thresh = np.percentile(cal_proba, p)
    mask = cal_proba >= thresh
    n = mask.sum()
    if n > 0:
        acc = y_val[mask].mean() * 100
        avg_ret = d['future_ret'].values[val_idx][mask].mean() * 100
        all_avg = d['future_ret'].values[val_idx].mean() * 100
        print(f"   置信度 Top-{100-p:2d}%: 样本{n:5d} | 实际胜率={acc:.1f}% | 平均收益={avg_ret:.1f}% (全市场={all_avg:.1f}%)")

# ==================== 7. 全量训练 ====================
print(f"\n🔄 全量重训...")
X_all_s = StandardScaler().fit_transform(X)
xgb_final = xgb.XGBClassifier(n_estimators=800, max_depth=6, learning_rate=0.02,
    subsample=0.7, colsample_bytree=0.7, reg_alpha=0.5,
    scale_pos_weight=(1-y.mean())/y.mean(), random_state=42, n_jobs=-1, verbosity=0)
xgb_final.fit(X_all_s, y)
lgb_final = lgb.LGBMClassifier(n_estimators=800, max_depth=6, learning_rate=0.02,
    subsample=0.7, colsample_bytree=0.7, reg_alpha=0.5, class_weight='balanced',
    random_state=42, n_jobs=-1, verbose=-1)
lgb_final.fit(X_all_s, y)
ens_all = (xgb_final.predict_proba(X_all_s)[:,1] + lgb_final.predict_proba(X_all_s)[:,1]) / 2
cal_final = LogisticRegression().fit(ens_all.reshape(-1,1), y)

# 保存
sd = Path("models_v14"); sd.mkdir(exist_ok=True)
for name, obj in [('xgb_v4',xgb_final),('lgb_v4',lgb_final),('scaler_v4',scaler),('cal_v4',cal_final)]:
    joblib.dump(obj, sd/f'{name}.joblib')
joblib.dump(feature_cols, sd/'feature_cols_v4.joblib')

print(f"\n{'='*60}")
print(f"📈 v4.0 概率校准模型完成!")
print(f"   XGB AUC: {xgb_auc:.4f} | LGB AUC: {lgb_auc:.4f} | 集成: {ens_auc:.4f}")
print(f"   耗时: {time.time()-t0:.0f}秒")
print(f"\n💡 使用方式: 模型输出概率表示股票进入Top-20%的置信度")
print(f"   概率>0.5 → 高置信买入 | 概率>0.8 → 极强信号")
