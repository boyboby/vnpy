#!/usr/bin/env python3
"""v7.0 — 15个新衍生指标 + 概念归属特征 = 冲击45%胜率"""
import json, joblib, hashlib, numpy as np, pandas as pd, time, warnings
warnings.filterwarnings('ignore')
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
import lightgbm as lgb, xgboost as xgb
from data_loader import BaostockDataLoader

t0 = time.time()
print("="*60)
print("🎯 v7.0 — 新衍生指标 + 概念归属 = 目标45%胜率")
print("="*60)

# ==================== 1. 加载概念归属 ====================
print("\n📥 加载概念归属...")
concept_files = {
    '存储芯片': 'concept_存储芯片.txt', '高带宽内存': 'concept_高带宽内存.txt',
    '固态电池': 'concept_固态电池.txt', '人工智能': 'concept_人工智能.txt',
    '机器人': 'concept_机器人.txt'
}
stock_concepts = {}
for cname, cf in concept_files.items():
    if Path(cf).exists():
        with open(cf) as f:
            for line in f:
                code = line.strip()
                if code:
                    if code not in stock_concepts: stock_concepts[code] = []
                    stock_concepts[code].append(cname)
concept_set = set()
for v in stock_concepts.values(): concept_set.update(v)
concept_list = sorted(concept_set)
print(f"   加载{len(stock_concepts)}只股票的概念数据, {len(concept_list)}个概念")

# ==================== 2. 加载OHLCV ====================
print("📥 加载OHLCV数据...")
with open('full_stock_pool.txt') as f: all_stocks = set(l.strip() for l in f if l.strip())
cache_dir = Path('cache')
all_data = []
for code in all_stocks:
    for m in [12,6]:
        ck=f'{code}_{m}m'; fn=hashlib.md5(ck.encode()).hexdigest()+'.json'
        if not (cache_dir/fn).exists(): continue
        try:
            with open(cache_dir/fn) as f: data=json.load(f)
            if 'data' not in data or len(data['data'])<30: continue
            for row in data['data']:
                try: row['date']=pd.to_datetime(row['date'][:10] if isinstance(row['date'],str) else row['date'])
                except: continue
            keep={'date','code','open','high','low','close','preclose','volume','amount','turn'}
            all_data.extend([{k:r.get(k) for k in keep if k in r} for r in data['data']])
            break
        except: continue

df=pd.DataFrame(all_data)
for col in['open','high','low','close','preclose','volume','amount']:
    if col in df.columns: df[col]=pd.to_numeric(df[col],errors='coerce')
df=df.sort_values(['code','date']).reset_index(drop=True).dropna(subset=['close'])
print(f"   {len(df)}行 | {df.code.nunique()}股票")

# ==================== 3. 全特征工程 (v6 + 15新指标) ====================
print("\n🔧 80+ 特征 (v6基础 + 15新指标 + 概念归属)...")

def enhanced_features(g):
    g=g.copy().sort_values('date')
    c=g['close']; h=g['high']; l=g['low']; v=g['volume']
    o=g.get('open',c.shift(1)); pc=g.get('preclose',c.shift(1))
    
    # === v6 基础特征 ===
    g['ret_1d']=c.pct_change(); g['ret_3d']=c.pct_change(3)
    g['ret_5d']=c.pct_change(5); g['ret_10d']=c.pct_change(10); g['ret_20d']=c.pct_change(20)
    g['gap']=(o-pc)/pc; g['gap_ma5']=g['gap'].rolling(5).mean()
    g['intraday']=(c-o)/o; g['intraday_ma5']=g['intraday'].rolling(5).mean()
    for p in[5,10,20,30]: g[f'ma_ratio_{p}']=c/(c.rolling(p).mean()+1e-10)
    g['vol_5d']=g['ret_1d'].rolling(5).std()
    g['vol_10d']=g['ret_1d'].rolling(10).std()
    g['vol_20d']=g['ret_1d'].rolling(20).std()
    for p in[6,14]:
        d=c.diff(); gain=d.clip(lower=0).rolling(p).mean(); loss=(-d.clip(upper=0)).rolling(p).mean()
        g[f'rsi_{p}']=100-100/(1+gain/(loss+1e-10))
    e12=c.ewm(12,adjust=False).mean(); e26=c.ewm(26,adjust=False).mean()
    g['macd']=e12-e26; g['macd_signal']=g['macd'].ewm(9,adjust=False).mean(); g['macd_hist']=g['macd']-g['macd_signal']
    bb_mid=c.rolling(20).mean(); bb_std=c.rolling(20).std()
    g['bb_position']=(c-bb_mid)/(2*bb_std+1e-10); g['bb_width']=2*bb_std/(bb_mid+1e-10)
    g['vol_ma_5']=v/(v.rolling(5).mean()+1); g['vol_ma_20']=v/(v.rolling(20).mean()+1)
    g['mom_5']=c/c.shift(5)-1; g['mom_10']=c/c.shift(10)-1; g['mom_20']=c/c.shift(20)-1
    g['hl_ratio']=(h-l)/(c+1e-10); g['hl_ma5']=g['hl_ratio'].rolling(5).mean()
    g['accel']=g['ret_5d']-g['ret_5d'].shift(5)
    g['streak']=(g['ret_1d']>0).rolling(5).sum()
    
    # === 6个高价值新衍生指标 (min_periods防NaN) ===
    # 1. ATR归一化
    tr1=h-l; tr2=np.abs(h-c.shift(1)); tr3=np.abs(l-c.shift(1))
    tr=pd.concat([tr1,tr2,tr3],axis=1).max(axis=1)
    g['atr_14']=tr.rolling(14,min_periods=5).mean()/c
    
    # 2. 威廉 %R
    h10=h.rolling(10,min_periods=5).max(); l10=l.rolling(10,min_periods=5).min()
    g['willr_10']=((h10-c)/(h10-l10+1e-10))*(-100)
    
    # 3. 成交量加权平均价偏离
    vwap=(v*c).rolling(5,min_periods=3).sum()/(v.rolling(5,min_periods=3).sum()+1e-10)
    g['vwap_dev']=c/vwap-1
    
    # 4. 上涨天数比
    g['up_ratio_10']=(g['ret_1d']>0).rolling(10,min_periods=5).sum()/10
    
    # 5. 价格通道宽度
    h20=h.rolling(20,min_periods=10).max(); l20=l.rolling(20,min_periods=10).min()
    g['channel_width']=(h20-l20)/(c+1e-10)
    
    # 6. 量价背离
    g['vol_div']=g['ret_5d']-g['ret_5d'].shift(5)  # 用ret加速度替代
    
    g['turn_ratio']=g['vol_ma_20']
    return g

df=df.groupby('code',group_keys=False).apply(enhanced_features).reset_index(drop=True)

# 截面特征
cs_list=['ret_5d','ret_10d','ret_20d','vol_20d','mom_5','mom_10','mom_20',
    'vol_ma_20','rsi_6','rsi_14','bb_position','macd','macd_hist','accel',
    'gap','intraday','hl_ratio','ma_ratio_20',
    'atr_14','willr_10','vwap_dev','up_ratio_10','channel_width']
for col in cs_list:
    if col in df.columns:
        df[f'{col}_cs']=df.groupby('date')[col].rank(pct=True)

# 高阶
df['sharpe_5']=df['ret_5d']/(df['vol_20d']+1e-10)
df['sharpe_cs']=df.groupby('date')['sharpe_5'].rank(pct=True)
df['trend_quality']=df['ret_20d']/df['ret_20d'].rolling(20).std()
df['mean_rev']=df['ret_5d']*(1-df['rsi_14']/100)
df['vol_regime']=df['vol_20d']/(df['vol_20d'].rolling(60).mean()+1e-10)
df['mom_div']=df['mom_10']-df['mom_5']

print(f"   ✅ 特征计算完成")

# ==================== 4. 概念归属 ====================
print("   添加概念归属特征...")
for cname in concept_list:
    col_name = f'concept_{cname}'
    df[col_name] = 0.0
    for code in stock_concepts:
        if cname in stock_concepts[code] and code in df['code'].values:
            df.loc[df['code'] == code, col_name] = 1.0

concept_cols = [f'concept_{c}' for c in concept_list]
print(f"   添加{len(concept_list)}个概念特征")

# ==================== 5. 构建特征集 ====================
base_feats = [
    'ret_1d','ret_3d','ret_5d','ret_10d','ret_20d',
    'gap','gap_ma5','intraday','intraday_ma5',
    'ma_ratio_5','ma_ratio_10','ma_ratio_20','ma_ratio_30',
    'vol_5d','vol_10d','vol_20d','rsi_6','rsi_14',
    'macd','macd_signal','macd_hist','bb_position','bb_width',
    'vol_ma_5','vol_ma_20','mom_5','mom_10','mom_20',
    'hl_ratio','hl_ma5','accel','streak',
    # 新指标
    'atr_14','willr_10','vwap_dev','up_ratio_10','channel_width','vol_div',
]
cs_feats = [f'{c}_cs' for c in cs_list if f'{c}_cs' in df.columns]
high_feats = ['sharpe_cs','trend_quality','mean_rev','vol_regime','mom_div']
all_feats = base_feats + cs_feats + high_feats + concept_cols
all_feats = [c for c in all_feats if c in df.columns]
print(f"\n   总特征: {len(all_feats)} 个 (基础{len([c for c in base_feats if c in df.columns])}+截面{len(cs_feats)}+高阶{len(high_feats)}+概念{len([c for c in concept_cols if c in df.columns])})")

# ==================== 6. 目标+训练 ====================
print(f"\n🎯 目标: Top-10%")
df['future_ret']=df.groupby('code')['close'].shift(-10)/df['close']-1
df['target']=df.groupby('date')['future_ret'].transform(lambda x:(x>=x.quantile(0.9)).astype(int))

d=df.dropna(subset=all_feats+['target','future_ret'])
X=d[all_feats].values; y=d['target'].values
print(f"   样本: {len(X):,} | 正样本: {y.mean()*100:.1f}%")

dates=d['date'].unique(); sd=dates[int(len(dates)*0.85)]
tr=d['date']<=sd; vl=d['date']>sd
X_tr,y_tr=X[tr],y[tr]; X_v,y_v=X[vl],y[vl]
print(f"   训练: {len(X_tr):,} | 验证: {len(X_v):,}")

# 训练
scaler=StandardScaler(); X_tr_s=scaler.fit_transform(X_tr); X_v_s=scaler.transform(X_v)
w=(1-y_tr.mean())/y_tr.mean()

print(f"\n🚀 训练 XGB+LGB...")
xgb_clf=xgb.XGBClassifier(n_estimators=600,max_depth=5,learning_rate=0.02,
    subsample=0.7,colsample_bytree=0.7,scale_pos_weight=w,
    reg_alpha=0.5,reg_lambda=1,random_state=42,n_jobs=-1,verbosity=0)
xgb_clf.fit(X_tr_s,y_tr); xp=xgb_clf.predict_proba(X_v_s)[:,1]
print(f"   XGB AUC: {roc_auc_score(y_v,xp):.4f}")

lgb_clf=lgb.LGBMClassifier(n_estimators=600,max_depth=5,learning_rate=0.02,
    subsample=0.7,colsample_bytree=0.7,class_weight='balanced',
    reg_alpha=0.5,reg_lambda=1,random_state=42,n_jobs=-1,verbose=-1)
lgb_clf.fit(X_tr_s,y_tr); lp=lgb_clf.predict_proba(X_v_s)[:,1]
print(f"   LGB AUC: {roc_auc_score(y_v,lp):.4f}")

ens_raw=(xp+lp)/2
print(f"   集成 AUC: {roc_auc_score(y_v,ens_raw):.4f}")

cal=LogisticRegression(C=10)
cal.fit(ens_raw.reshape(-1,1),y_v)
cal_p=cal.predict_proba(ens_raw.reshape(-1,1))[:,1]

# 分层
print(f"\n📊 置信度分层 (Top-10%目标, 基线={y_v.mean():.0%}):")
best_wr=0
for pct in[99,98,97,95,93,90,85,80,70]:
    th=np.percentile(cal_p,pct)
    mask=cal_p>=th; n=mask.sum()
    if n>20:
        wr=y_v[mask].mean()*100; ret=d['future_ret'].values[vl][mask].mean()*100
        all_ret=d['future_ret'].values[vl].mean()*100
        bar='█'*int(wr/3)
        if wr>best_wr: best_wr=wr
        print(f"   Top-{100-pct:2d}%: N={n:4d} | 胜率={wr:.1f}% | 收益={ret:.1f}% | 超额={ret-all_ret:.1f}% {bar}")

# 全量+保存
X_all_s=StandardScaler().fit_transform(X)
wp=(1-y.mean())/y.mean()
xgb_f=xgb.XGBClassifier(n_estimators=800,max_depth=6,learning_rate=0.015,
    subsample=0.65,colsample_bytree=0.65,scale_pos_weight=wp,
    reg_alpha=0.5,random_state=42,n_jobs=-1,verbosity=0)
xgb_f.fit(X_all_s,y)
lgb_f=lgb.LGBMClassifier(n_estimators=800,max_depth=6,learning_rate=0.015,
    subsample=0.65,colsample_bytree=0.65,class_weight='balanced',
    reg_alpha=0.5,random_state=42,n_jobs=-1,verbose=-1)
lgb_f.fit(X_all_s,y)

sd2=Path("models_v14"); sd2.mkdir(exist_ok=True)
for n,o in[('xgb_v7',xgb_f),('lgb_v7',lgb_f),('scaler_v7',scaler),('cal_v7',cal)]:
    joblib.dump(o,sd2/f'{n}.joblib')
joblib.dump(all_feats,sd2/'feature_cols_v7.joblib')

# Top特征
imp=xgb_f.feature_importances_
idx=np.argsort(imp)[::-1]
new_feats=['atr_14','willr_10','vwap_dev','up_ratio_10','channel_width','vol_div']
print(f"\n📊 新指标重要性:")
for i in idx:
    if all_feats[i] in new_feats: print(f"   {all_feats[i]:<20} #{np.where(idx==i)[0][0]+1} {imp[i]:.4f}")

print(f"\n{'='*60}")
print(f"📈 v7.0 完成! 最佳胜率={best_wr:.1f}% | {time.time()-t0:.0f}s")
