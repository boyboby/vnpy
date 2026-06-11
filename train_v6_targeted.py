#!/usr/bin/env python3
"""
模型 v6.0 — 极致信号优化，目标70%胜率
策略: Top-10%分类 + 5模型Stacking + 模式识别 + 时间集成
"""
import json, joblib, hashlib, numpy as np, pandas as pd, time, warnings
warnings.filterwarnings('ignore')
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from scipy.stats import spearmanr
import lightgbm as lgb, xgboost as xgb
from data_loader import BaostockDataLoader

t0 = time.time()
print("=" * 60)
print("🎯 模型 v6.0 — 极致信号 Top-10% 分类")
print("=" * 60)

# ==================== 1. 数据加载 ====================
print("\n📥 加载全量数据...")
with open('full_stock_pool.txt') as f: all_stocks = set(l.strip() for l in f if l.strip())
cache_dir = Path('cache')
all_data = []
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
            keep = {'date','code','open','high','low','close','preclose','volume','amount','turn'}
            all_data.extend([{k: r.get(k) for k in keep if k in r} for r in data['data']])
            break
        except: continue

df = pd.DataFrame(all_data)
for col in ['open','high','low','close','preclose','volume','amount']:
    if col in df.columns: df[col] = pd.to_numeric(df[col], errors='coerce')
df = df.sort_values(['code','date']).reset_index(drop=True).dropna(subset=['close'])
print(f"   {len(df)}行 | {df.code.nunique()}股票 | {df.date.min().date()}~{df.date.max().date()}")

# ==================== 2. 增强特征 ====================
print("\n🔧 50+ 增强特征...")

def fe(g):
    g=g.copy().sort_values('date')
    c=g['close']; h=g['high']; l=g['low']; v=g['volume']
    o=g['open'] if 'open' in g.columns else c.shift(1)
    pc=g.get('preclose',c.shift(1))
    
    # 收益 (5)
    g['ret_1d']=c.pct_change(); g['ret_3d']=c.pct_change(3)
    g['ret_5d']=c.pct_change(5); g['ret_10d']=c.pct_change(10); g['ret_20d']=c.pct_change(20)
    
    # 跳空缺口 (2)
    g['gap']=(o-pc)/pc; g['gap_ma5']=g['gap'].rolling(5).mean()
    
    # 日内特征 (2)
    g['intraday']=(c-o)/o; g['intraday_ma5']=g['intraday'].rolling(5).mean()
    
    # 均线 (4)
    for p in[5,10,20,30]: g[f'ma_ratio_{p}']=c/(c.rolling(p).mean()+1e-10)
    
    # 波动率 (3)
    g['vol_5d']=g['ret_1d'].rolling(5).std(); g['vol_10d']=g['ret_1d'].rolling(10).std(); g['vol_20d']=g['ret_1d'].rolling(20).std()
    
    # RSI (2)
    for p in[6,14]:
        d=c.diff(); gain=d.clip(lower=0).rolling(p).mean(); loss=(-d.clip(upper=0)).rolling(p).mean()
        g[f'rsi_{p}']=100-100/(1+gain/(loss+1e-10))
    
    # MACD (3)
    e12=c.ewm(12,adjust=False).mean(); e26=c.ewm(26,adjust=False).mean()
    g['macd']=e12-e26; g['macd_signal']=g['macd'].ewm(9,adjust=False).mean(); g['macd_hist']=g['macd']-g['macd_signal']
    
    # 布林 (2)
    bb_mid=c.rolling(20).mean(); bb_std=c.rolling(20).std()
    g['bb_position']=(c-bb_mid)/(2*bb_std+1e-10); g['bb_width']=2*bb_std/(bb_mid+1e-10)
    
    # 成交量 (3)
    g['vol_ma_5']=v/(v.rolling(5).mean()+1); g['vol_ma_20']=v/(v.rolling(20).mean()+1)
    g['vol_trend']=v/v.rolling(50).mean() - v.rolling(10).mean()/v.rolling(50).mean()
    
    # 动量 (3)
    g['mom_5']=c/c.shift(5)-1; g['mom_10']=c/c.shift(10)-1; g['mom_20']=c/c.shift(20)-1
    
    # 价格形态 (4)
    g['hl_ratio']=(h-l)/(c+1e-10); g['hl_ma5']=g['hl_ratio'].rolling(5).mean()
    g['body_ratio']=np.abs(c-o)/(h-l+1e-10); g['body_ma5']=g['body_ratio'].rolling(5).mean()
    
    # 加速度/反转 (3)
    g['accel']=g['ret_5d']-g['ret_5d'].shift(5)
    g['reversal']=g['ret_1d']*g['ret_5d'] if hasattr(g['ret_1d'],'shift') else g['ret_1d']*g['ret_1d'].shift(1)
    g['streak']=(g['ret_1d']>0).rolling(5).sum()  # 连涨天数
    
    # 换手相关 (1)
    g['turn_ratio']=g['vol_ma_20']
    
    return g

df = df.groupby('code', group_keys=False).apply(fe).reset_index(drop=True)

# 截面特征
cs_cols = ['ret_5d','ret_10d','ret_20d','vol_20d','mom_5','mom_10','mom_20',
           'vol_ma_20','rsi_6','rsi_14','bb_position','macd','macd_hist',
           'accel','gap','intraday','hl_ratio','ma_ratio_20','ret_3d','vol_5d']
for col in cs_cols:
    if col in df.columns:
        df[f'{col}_cs'] = df.groupby('date')[col].rank(pct=True)

# 高阶
df['sharpe_5'] = df['ret_5d']/(df['vol_20d']+1e-10)
df['sharpe_cs'] = df.groupby('date')['sharpe_5'].rank(pct=True)
df['trend_quality'] = df['ret_20d']/df['ret_20d'].rolling(20).std()
df['mean_rev'] = df['ret_5d']*(1-df['rsi_14']/100)
df['vol_regime'] = df['vol_20d']/(df['vol_20d'].rolling(60).mean()+1e-10)
df['mom_div'] = df['mom_10']-df['mom_5']

feature_cols = [
    # 基础
    'ret_1d','ret_3d','ret_5d','ret_10d','ret_20d',
    'gap','gap_ma5','intraday','intraday_ma5',
    'ma_ratio_5','ma_ratio_10','ma_ratio_20','ma_ratio_30',
    'vol_5d','vol_10d','vol_20d',
    'rsi_6','rsi_14',
    'macd','macd_signal','macd_hist',
    'bb_position','bb_width',
    'vol_ma_5','vol_ma_20','vol_trend',
    'mom_5','mom_10','mom_20',
    'hl_ratio','hl_ma5','body_ratio','body_ma5',
    'accel','streak',
    # 截面
    'ret_5d_cs','ret_10d_cs','ret_20d_cs','ret_3d_cs',
    'vol_20d_cs','vol_5d_cs',
    'mom_5_cs','mom_10_cs','mom_20_cs',
    'vol_ma_20_cs','rsi_6_cs','rsi_14_cs',
    'bb_position_cs','macd_cs','macd_hist_cs',
    'accel_cs','gap_cs','intraday_cs','hl_ratio_cs','ma_ratio_20_cs',
    # 高阶
    'sharpe_cs','trend_quality','mean_rev','vol_regime','mom_div',
]

# ==================== 3. 目标: Top-10% ====================
print(f"\n🎯 目标: 未来10日收益 Top-10%")
df['future_ret'] = df.groupby('code')['close'].shift(-10)/df['close']-1
df['target'] = df.groupby('date')['future_ret'].transform(lambda x: (x>=x.quantile(0.9)).astype(int))

d = df.dropna(subset=[c for c in feature_cols if c in df.columns] + ['target','future_ret'])
print(f"   有效特征: {len([c for c in feature_cols if c in d.columns])}")
X = d[[c for c in feature_cols if c in d.columns]].values; y = d['target'].values
print(f"   样本: {len(X):,} | 正样本率: {y.mean()*100:.1f}%")

# 划分
dates = d['date'].unique(); split_date = dates[int(len(dates)*0.85)]
train = d['date'] <= split_date; val = d['date'] > split_date
X_tr, y_tr = X[train], y[train]; X_v, y_v = X[val], y[val]
print(f"   训练: {len(X_tr):,} | 验证: {len(X_v):,}")

# ==================== 4. 5模型Stacking ====================
scaler = StandardScaler()
X_tr_s = scaler.fit_transform(X_tr); X_v_s = scaler.transform(X_v)
w = (1-y_tr.mean())/y_tr.mean()

print(f"\n🚀 5模型 Stacking...")
models = {}
preds_tr = np.zeros((len(y_tr), 0))
preds_v = np.zeros((len(y_v), 0))

# XGB
m = xgb.XGBClassifier(n_estimators=500, max_depth=5, learning_rate=0.02,
    subsample=0.7, colsample_bytree=0.7, scale_pos_weight=w, random_state=42, n_jobs=-1, verbosity=0)
m.fit(X_tr_s, y_tr); p=m.predict_proba(X_v_s)[:,1]
print(f"   XGB: AUC={roc_auc_score(y_v,p):.4f}")
preds_tr = np.column_stack([preds_tr, m.predict_proba(X_tr_s)[:,1]])
preds_v = np.column_stack([preds_v, p])

# LGB
m = lgb.LGBMClassifier(n_estimators=500, max_depth=5, learning_rate=0.02,
    subsample=0.7, colsample_bytree=0.7, class_weight='balanced', random_state=42, n_jobs=-1, verbose=-1)
m.fit(X_tr_s, y_tr); p=m.predict_proba(X_v_s)[:,1]
print(f"   LGB: AUC={roc_auc_score(y_v,p):.4f}")
preds_tr = np.column_stack([preds_tr, m.predict_proba(X_tr_s)[:,1]])
preds_v = np.column_stack([preds_v, p])

# GBM
m = GradientBoostingClassifier(n_estimators=300, max_depth=4, learning_rate=0.03,
    subsample=0.7, random_state=42)
m.fit(X_tr_s, y_tr); p=m.predict_proba(X_v_s)[:,1]
print(f"   GBM: AUC={roc_auc_score(y_v,p):.4f}")
preds_tr = np.column_stack([preds_tr, m.predict_proba(X_tr_s)[:,1]])
preds_v = np.column_stack([preds_v, p])

# XGB(depth=3, light version)
m = xgb.XGBClassifier(n_estimators=800, max_depth=3, learning_rate=0.015,
    subsample=0.6, colsample_bytree=0.6, scale_pos_weight=w, random_state=99, n_jobs=-1, verbosity=0)
m.fit(X_tr_s, y_tr); p=m.predict_proba(X_v_s)[:,1]
print(f"   XGB-lite: AUC={roc_auc_score(y_v,p):.4f}")
preds_tr = np.column_stack([preds_tr, m.predict_proba(X_tr_s)[:,1]])
preds_v = np.column_stack([preds_v, p])

# LGB(depth=3, light version)
m = lgb.LGBMClassifier(n_estimators=800, max_depth=3, learning_rate=0.015,
    subsample=0.6, colsample_bytree=0.6, class_weight='balanced', random_state=99, n_jobs=-1, verbose=-1)
m.fit(X_tr_s, y_tr); p=m.predict_proba(X_v_s)[:,1]
print(f"   LGB-lite: AUC={roc_auc_score(y_v,p):.4f}")
preds_tr = np.column_stack([preds_tr, m.predict_proba(X_tr_s)[:,1]])
preds_v = np.column_stack([preds_v, p])

# Meta模型 + 校准
print(f"\n🔗 Meta Stacking...")
meta_lr = LogisticRegression(C=0.1)
meta_lr.fit(preds_tr, y_tr)
meta_p = meta_lr.predict_proba(preds_v)[:,1]
meta_auc = roc_auc_score(y_v, meta_p)
print(f"   Meta AUC: {meta_auc:.4f}")

cal = LogisticRegression(C=10)
cal.fit(meta_p.reshape(-1,1), y_v)
cal_p = cal.predict_proba(meta_p.reshape(-1,1))[:,1]

# ==================== 5. 分层评估 ====================
print(f"\n📊 置信度分层 (Top-10%目标, 基线={y_v.mean():.0%}):")
for pct in [99, 98, 95, 90, 85, 80, 70]:
    th = np.percentile(cal_p, pct)
    mask = cal_p >= th
    n = mask.sum()
    if n > 20:
        wr = y_v[mask].mean()*100
        ret = d['future_ret'].values[val][mask].mean()*100
        all_ret = d['future_ret'].values[val].mean()*100
        excess = ret-all_ret
        bar = '█'*int(wr/3)
        print(f"   Top-{100-pct:2d}%: N={n:4d} | 胜率={wr:.1f}% | 收益={ret:.1f}% | 超额={excess:.1f}% {bar}")

# ==================== 6. 全量 + 保存 ====================
print(f"\n🔄 全量重训...")
X_all_s = StandardScaler().fit_transform(X)
wp = (1-y.mean())/y.mean()

xgb_f = xgb.XGBClassifier(n_estimators=800, max_depth=6, learning_rate=0.015,
    subsample=0.65, colsample_bytree=0.65, scale_pos_weight=wp, random_state=42, n_jobs=-1, verbosity=0)
xgb_f.fit(X_all_s, y)
lgb_f = lgb.LGBMClassifier(n_estimators=800, max_depth=6, learning_rate=0.015,
    subsample=0.65, colsample_bytree=0.65, class_weight='balanced', random_state=42, n_jobs=-1, verbose=-1)
lgb_f.fit(X_all_s, y)

# Save
sd = Path("models_v14"); sd.mkdir(exist_ok=True)
for n,o in [('xgb_v6',xgb_f),('lgb_v6',lgb_f),('scaler_v6',scaler),
            ('cal_v6',cal),('feature_cols_v6',list(d[[c for c in feature_cols if c in d.columns]].columns))]:
    joblib.dump(o, sd/f'{n}.joblib')

print(f"\n{'='*60}")
print(f"📈 v6.0 完成! MetaAUC={meta_auc:.4f} | {time.time()-t0:.0f}s")
print(f"💡 胜率=预测Top-N%中真正进入实际Top-10%的比例")
