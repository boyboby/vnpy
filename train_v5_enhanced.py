#!/usr/bin/env python3
"""
模型 v5.0 — 另类数据(主力资金流) + 高阶特征 + 概率校准
"""
import json, joblib, hashlib, numpy as np, pandas as pd, time, warnings
warnings.filterwarnings('ignore')
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss
from scipy.stats import spearmanr
import lightgbm as lgb, xgboost as xgb, requests
from data_loader import BaostockDataLoader

t0 = time.time()
print("=" * 60)
print("🚀 模型 v5.0 — 主力资金流 + 高阶特征")
print("=" * 60)

# ==================== 1. 获取主力资金流数据 ====================
print("\n📥 获取主力资金流数据...")
fund_cache = Path("fund_flow_cache"); fund_cache.mkdir(exist_ok=True)

def fetch_fund_flow(code, max_days=120):
    """获取个股主力资金流"""
    cf = fund_cache / f"{code}.json"
    if cf.exists():
        try:
            with open(cf) as f: return pd.DataFrame(json.load(f))
        except: pass
    
    # baostock格式转东方财富格式
    sh = code.startswith("sh")
    secid = f"{1 if sh else 0}.{code.split('.')[1]}"
    
    try:
        url = "https://push2his.eastmoney.com/api/qt/stock/fflow/daykline/get"
        r = requests.get(url, params={
            "secid": secid, "fields1": "f1,f2,f3",
            "fields2": "f51,f52,f53,f54,f55,f56,f57",
            "lmt": max_days, "klt": "101"
        }, headers={"User-Agent":"Mozilla/5.0"}, timeout=8)
        data = r.json()
        if not data.get('data') or not data['data'].get('klines'): return None
        rows = []
        for line in data['data']['klines']:
            parts = line.split(',')
            rows.append({
                'date': parts[0],
                'main_net': float(parts[1]),  # 主力净流入
                'small_net': float(parts[2]), # 小单净流入
                'mid_net': float(parts[3]),   # 中单净流入
                'big_net': float(parts[4]),   # 大单净流入
                'huge_net': float(parts[5]),  # 超大单净流入
                'main_pct': float(parts[6]),  # 主力净占比%
            })
        df = pd.DataFrame(rows)
        df['date'] = pd.to_datetime(df['date'])
        with open(cf, 'w') as f: json.dump(df.to_dict('records'), f, default=str)
        return df
    except:
        return None

# ==================== 2. 加载全量数据 ====================
print("📥 加载训练数据...")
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
            keep = {'date','code','open','high','low','close','volume','amount','turn'}
            all_data.extend([{k: r.get(k) for k in keep if k in r} for r in data['data']])
            break
        except: continue

df = pd.DataFrame(all_data)
for col in ['open','high','low','close','volume','amount','turn']:
    if col in df.columns: df[col] = pd.to_numeric(df[col], errors='coerce')
df = df.sort_values(['code','date']).reset_index(drop=True).dropna(subset=['close'])
codes_in_data = df.code.unique()
print(f"   {len(df)}行 | {len(codes_in_data)}股票 | {df.date.min().date()}~{df.date.max().date()}")

# ==================== 3. 特征工程 ====================
print("\n🔧 特征工程 v5.0 (45特征: 25基础+12截面+8资金流)...")

def base_feat(g):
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

# 基础特征
df = df.groupby('code', group_keys=False).apply(base_feat).reset_index(drop=True)

# 截面特征
for col in ['ret_5d','ret_10d','ret_20d','vol_20d','mom_5','mom_10','vol_ma_20','rsi_6','rsi_14',
            'bb_position','macd','macd_hist','accel','ma_ratio_20']:
    df[f'{col}_cs'] = df.groupby('date')[col].rank(pct=True)

# 高阶特征 (交互)
df['trend_strength'] = np.abs(df['ret_20d']) / (df['vol_20d'] + 1e-10)
df['mean_rev_signal'] = df['ret_5d'] * (1 - df['rsi_14']/100)
df['vol_regime'] = df['vol_20d'] / (df['vol_20d'].rolling(20).mean() + 1e-10)
df['mom_divergence'] = df['mom_10'] - df['mom_5']

# ==================== 4. 批量获取资金流 ====================
print("📥 批量获取主力资金流...")
fund_data = {}
fund_count = 0
for code in codes_in_data[:500]:  # 先取500只
    ff = fetch_fund_flow(code, 120)
    if ff is not None and len(ff) > 20:
        fund_data[code] = ff
        fund_count += 1
print(f"   获取 {fund_count} 只股票资金流数据")

# 合并资金流特征
if fund_data:
    all_fund_rows = []
    for code, fdf in fund_data.items():
        fdf['code'] = code
        all_fund_rows.append(fdf)
    fund_df = pd.concat(all_fund_rows).reset_index(drop=True)
    
    # 计算资金流特征
    fund_df = fund_df.sort_values(['code','date'])
    
    def fund_feat(g):
        g=g.copy()
        g['main_5d'] = g['main_net'].rolling(5).sum()
        g['main_10d'] = g['main_net'].rolling(10).sum()
        g['main_20d'] = g['main_net'].rolling(20).sum()
        g['big_ratio'] = g['big_net'] / (g['mid_net'].abs() + g['small_net'].abs() + 1e8)
        g['main_strength'] = g['main_net'] / (g['main_net'].rolling(20).std() + 1e8)
        g['main_momentum'] = g['main_5d'] - g['main_5d'].shift(5)
        g['main_pct_ma5'] = g['main_pct'].rolling(5).mean()
        g['main_pct_ma10'] = g['main_pct'].rolling(10).mean()
        return g
    
    fund_df = fund_df.groupby('code', group_keys=False).apply(fund_feat).reset_index(drop=True)
    fund_feats = ['main_5d','main_10d','main_20d','big_ratio','main_strength','main_momentum','main_pct','main_pct_ma5','main_pct_ma10']
    
    # 截面化
    for fc in fund_feats:
        if fc in fund_df.columns:
            fund_df[f'{fc}_cs'] = fund_df.groupby('date')[fc].rank(pct=True)
    
    # 合并
    df = df.merge(fund_df[['code','date'] + fund_feats + [f'{f}_cs' for f in fund_feats if f in fund_df.columns]],
                  on=['code','date'], how='left')
    
    print(f"   资金流特征合并完成")
    has_fund = True
else:
    fund_feats = []
    has_fund = False
    print(f"   ⚠️ 无法获取资金流，使用纯技术特征")

# 补充截面和排序
for fc in fund_feats:
    if fc in df.columns:
        cs_col = f'{fc}_cs'
        if cs_col not in df.columns or df[cs_col].isna().all():
            df[cs_col] = df.groupby('date')[fc].rank(pct=True)

all_fund_feats = fund_feats + [f'{f}_cs' for f in fund_feats if f in df.columns]

# ==================== 5. 构建特征集 ====================
base_feats = [
    'ret_1d','ret_5d','ret_10d','ret_20d',
    'ma_ratio_5','ma_ratio_10','ma_ratio_20','ma_ratio_30',
    'vol_5d','vol_10d','vol_20d',
    'rsi_6','rsi_14',
    'macd','macd_signal','macd_hist',
    'bb_position','bb_width',
    'vol_ma_5','vol_ma_20','mom_5','mom_10','accel',
]

cs_feats = ['ret_5d_cs','ret_10d_cs','ret_20d_cs','vol_20d_cs','mom_5_cs','mom_10_cs',
            'vol_ma_20_cs','rsi_6_cs','rsi_14_cs','bb_position_cs','macd_cs','macd_hist_cs',
            'accel_cs','ma_ratio_20_cs']

high_order = ['trend_strength','mean_rev_signal','vol_regime','mom_divergence']

feature_cols = base_feats + cs_feats + high_order
if has_fund:
    feature_cols += [f for f in all_fund_feats if f in df.columns]

print(f"\n📊 最终特征: {len(feature_cols)}个 (基础{len(base_feats)}+截面{len(cs_feats)}+高阶{len(high_order)}+资金流{len([f for f in all_fund_feats if f in df.columns])})")

# ==================== 6. 目标 ====================
print("\n🎯 目标: Top-25% 分类")
df['future_ret'] = df.groupby('code')['close'].shift(-10) / df['close'] - 1
df['target'] = df.groupby('date')['future_ret'].transform(
    lambda x: (x >= x.quantile(0.75)).astype(int))

d = df.dropna(subset=feature_cols + ['target','future_ret'])
X = d[feature_cols].values; y = d['target'].values
print(f"   样本: {len(X):,} | 正样本率: {y.mean()*100:.1f}% | 收益均值: {d['future_ret'].mean()*100:.2f}%")

# 划分
dates = d['date'].unique(); split_date = dates[int(len(dates)*0.85)]
train = d['date'] <= split_date; val = d['date'] > split_date
X_train, y_train = X[train], y[train]
X_val, y_val = X[val], y[val]
print(f"   训练: {len(X_train):,} | 验证: {len(X_val):,} (>={split_date.date()})")

# ==================== 7. 训练 ====================
print(f"\n🚀 训练 XGBoost + LightGBM...")
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train); X_val_s = scaler.transform(X_val)

weight = (1-y_train.mean())/y_train.mean()

xgb_clf = xgb.XGBClassifier(n_estimators=600, max_depth=5, learning_rate=0.02,
    subsample=0.7, colsample_bytree=0.7, reg_alpha=0.5, reg_lambda=1,
    scale_pos_weight=weight, random_state=42, n_jobs=-1, verbosity=0)
xgb_clf.fit(X_train_s, y_train)
xp = xgb_clf.predict_proba(X_val_s)[:,1]
xgb_auc = roc_auc_score(y_val, xp)
print(f"   XGB AUC: {xgb_auc:.4f}")

lgb_clf = lgb.LGBMClassifier(n_estimators=600, max_depth=5, learning_rate=0.02,
    subsample=0.7, colsample_bytree=0.7, reg_alpha=0.5, reg_lambda=1,
    class_weight='balanced', random_state=42, n_jobs=-1, verbose=-1)
lgb_clf.fit(X_train_s, y_train)
lp = lgb_clf.predict_proba(X_val_s)[:,1]
lgb_auc = roc_auc_score(y_val, lp)
print(f"   LGB AUC: {lgb_auc:.4f}")

ens_raw = (xp+lp)/2
ens_auc = roc_auc_score(y_val, ens_raw)
print(f"   集成 AUC: {ens_auc:.4f}")

# 校准
cal = LogisticRegression()
cal.fit(ens_raw.reshape(-1,1), y_val)
ep = cal.predict_proba(ens_raw.reshape(-1,1))[:,1]
cal_auc = roc_auc_score(y_val, ep)
print(f"   校准 AUC: {cal_auc:.4f}")

# ==================== 8. 分层分析 ====================
print(f"\n📊 置信度分层 (验证集 {len(y_val):,}):")
for p in [95,90,85,80,70,50]:
    thresh = np.percentile(ep, p)
    mask = ep >= thresh
    n = mask.sum()
    if n > 50:
        acc = y_val[mask].mean()*100
        avg = d['future_ret'].values[val][mask].mean()*100
        all_avg = d['future_ret'].values[val].mean()*100
        print(f"   P>={5 if p>90 else 10 if p>80 else int((100-p)/10)*3:2d}%: N={n:5d} | 胜率={acc:.1f}% | 收益={avg:.1f}% (vs {all_avg:.1f}%)")

# ==================== 9. 全量 + 保存 ====================
print(f"\n🔄 全量重训...")
X_all_s = scaler.fit_transform(X)
xgb_f = xgb.XGBClassifier(n_estimators=800, max_depth=6, learning_rate=0.015,
    subsample=0.65, colsample_bytree=0.65, reg_alpha=0.5, reg_lambda=1,
    scale_pos_weight=weight, random_state=42, n_jobs=-1, verbosity=0)
xgb_f.fit(X_all_s, y)
lgb_f = lgb.LGBMClassifier(n_estimators=800, max_depth=6, learning_rate=0.015,
    subsample=0.65, colsample_bytree=0.65, reg_alpha=0.5, reg_lambda=1,
    class_weight='balanced', random_state=42, n_jobs=-1, verbose=-1)
lgb_f.fit(X_all_s, y)
all_raw = (xgb_f.predict_proba(X_all_s)[:,1]+lgb_f.predict_proba(X_all_s)[:,1])/2
cal_f = LogisticRegression().fit(all_raw.reshape(-1,1), y)

sd = Path("models_v14"); sd.mkdir(exist_ok=True)
for n,o in [('xgb_v5',xgb_f),('lgb_v5',lgb_f),('scaler_v5',scaler),('cal_v5',cal_f)]:
    joblib.dump(o, sd/f'{n}.joblib')
joblib.dump(feature_cols, sd/'feature_cols_v5.joblib')

# 特征重要性
imp = xgb_f.feature_importances_
print(f"\n📊 Top10 特征:")
for i in np.argsort(imp)[::-1][:10]:
    print(f"   {feature_cols[i]:<25} {imp[i]:.4f}")
print(f"\n{'='*60}")
print(f"📈 v5.0 完成! AUC={cal_auc:.4f} | 特征={len(feature_cols)} | {time.time()-t0:.0f}秒")
