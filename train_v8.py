#!/usr/bin/env python3
"""v8.0 — 特征精选+5模型Stacking+时间集成"""
import json, joblib, hashlib, numpy as np, pandas as pd, warnings, time
warnings.filterwarnings('ignore')
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.feature_selection import SelectFromModel
import lightgbm as lgb, xgboost as xgb

t0=time.time()
print("="*60); print("🚀 v8.0 — 特征精选+5模型+时间集成"); print("="*60)

# 1. 数据
with open('full_stock_pool.txt') as f: all_stocks=set(l.strip() for l in f if l.strip())
cache_dir=Path('cache'); all_data=[]
for code in all_stocks:
    for m in[12,6]:
        ck=f'{code}_{m}m'; fn=hashlib.md5(ck.encode()).hexdigest()+'.json'
        if not(cache_dir/fn).exists(): continue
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
print(f"数据:{len(df)}行 {df.code.nunique()}股 {df.date.min().date()}~{df.date.max().date()}")

# 2. 特征 (v6+3)
def fe(g):
    g=g.copy().sort_values('date'); c=g['close']; h=g['high']; l=g['low']; v=g['volume']
    o=g.get('open',c.shift(1)); pc=g.get('preclose',c.shift(1))
    g['ret_1d']=c.pct_change(); g['ret_3d']=c.pct_change(3); g['ret_5d']=c.pct_change(5)
    g['ret_10d']=c.pct_change(10); g['ret_20d']=c.pct_change(20)
    g['gap']=(o-pc)/pc; g['gap_ma5']=g['gap'].rolling(5).mean()
    g['intraday']=(c-o)/o; g['intraday_ma5']=g['intraday'].rolling(5).mean()
    for p in[5,10,20,30]: g[f'ma_ratio_{p}']=c/(c.rolling(p).mean()+1e-10)
    g['vol_5d']=g['ret_1d'].rolling(5).std(); g['vol_10d']=g['ret_1d'].rolling(10).std()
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
    g['body_ratio']=np.abs(c-o)/(h-l+1e-10); g['body_ma5']=g['body_ratio'].rolling(5).mean()
    g['accel']=g['ret_5d']-g['ret_5d'].shift(5); g['streak']=(g['ret_1d']>0).rolling(5).sum()
    tr1=h-l; tr2=np.abs(h-c.shift(1)); tr3=np.abs(l-c.shift(1))
    tr=pd.concat([tr1,tr2,tr3],axis=1).max(axis=1)
    g['atr_14']=tr.rolling(14,min_periods=5).mean()/c
    h20=h.rolling(20,min_periods=10).max(); l20=l.rolling(20,min_periods=10).min()
    g['channel_width']=(h20-l20)/(c+1e-10)
    g['up_ratio_10']=(g['ret_1d']>0).rolling(10,min_periods=5).sum()/10
    return g

df=df.groupby('code',group_keys=False).apply(fe).reset_index(drop=True)

cs_list=['ret_5d','ret_10d','ret_20d','vol_20d','mom_5','mom_10','mom_20',
    'vol_ma_20','rsi_6','rsi_14','bb_position','macd','macd_hist','accel',
    'gap','intraday','hl_ratio','ma_ratio_20','ret_3d','vol_5d',
    'atr_14','channel_width','up_ratio_10']
for col in cs_list:
    if col in df.columns: df[f'{col}_cs']=df.groupby('date')[col].rank(pct=True)
df['sharpe_5']=df['ret_5d']/(df['vol_20d']+1e-10); df['sharpe_cs']=df.groupby('date')['sharpe_5'].rank(pct=True)
df['trend_quality']=df['ret_20d']/df['ret_20d'].rolling(20).std()
df['mean_rev']=df['ret_5d']*(1-df['rsi_14']/100)
df['vol_regime']=df['vol_20d']/(df['vol_20d'].rolling(60).mean()+1e-10)
df['mom_div']=df['mom_10']-df['mom_5']

# 3. 时间集成目标: 同时满足5日+10日 Top-10%
print("\n🎯 时间集成目标: 5日∩10日 Top-10%")
df['fwd_10d']=df.groupby('code')['close'].shift(-10)/df['close']-1
df['fwd_5d']=df.groupby('code')['close'].shift(-5)/df['close']-1
df['t10']=df.groupby('date')['fwd_10d'].transform(lambda x:(x>=x.quantile(0.9)).astype(int))
df['t5']=df.groupby('date')['fwd_5d'].transform(lambda x:(x>=x.quantile(0.9)).astype(int))
df['target']=((df['t10']+df['t5'])==2).astype(int)

exclude=['date','code','open','high','low','close','preclose','volume','amount','turn','target',
    'fwd_10d','fwd_5d','t10','t5']
feat_list=[c for c in df.columns if c not in exclude and not c.startswith('ma') and c not in
    ['bb_mid20','bb_std20','vol_ma5']+[f'{c}_cs2' for c in cs_list]]
d=df.dropna(subset=feat_list+['target','fwd_10d'])
X=d[feat_list].values; y=d['target'].values
print(f"   样本:{len(X):,} 正样本率:{y.mean()*100:.1f}%")

dates=d['date'].unique(); sd=dates[int(len(dates)*0.85)]
tr=d['date']<=sd; vl=d['date']>sd
X_tr,y_tr=X[tr],y[tr]; X_v,y_v=X[vl],y[vl]
print(f"   训练:{len(X_tr):,} 验证:{len(X_v):,}")

# 4. 特征选择
scaler=StandardScaler(); X_tr_s=scaler.fit_transform(X_tr)
sel=SelectFromModel(xgb.XGBClassifier(n_estimators=100,random_state=42,n_jobs=-1,verbosity=0), threshold='median')
sel.fit(X_tr_s,y_tr)
X_tr_s=sel.transform(X_tr_s); X_v_s=sel.transform(scaler.transform(X_v))
print(f"   特征选择: {len(feat_list)}→{X_tr_s.shape[1]}")

# 5. 5模型Stacking
print("\n🚀 5模型 Stacking...")
w=(1-y_tr.mean())/y_tr.mean(); p_tr=np.zeros((len(y_tr),0)); p_v=np.zeros((len(y_v),0))
for name,r,depth,lr,ss in[
    ('XGB5',42,5,0.02,0.7),('LGB5',42,5,0.02,0.7),('GBM',42,4,0.03,0.7),
    ('XGB4',99,4,0.015,0.65),('LGB4',99,4,0.015,0.65)]:
    cls=xgb.XGBClassifier if name.startswith('X') else lgb.LGBMClassifier if name.startswith('L') else GradientBoostingClassifier
    kw=dict(n_estimators=500 if'4' in name else 300,max_depth=depth,learning_rate=lr,subsample=ss,
        random_state=r)
    if not name.startswith('G'): kw['n_jobs']=-1
    if name.startswith('X'): kw.update(colsample_bytree=ss,scale_pos_weight=w,verbosity=0)
    elif name.startswith('L'): kw.update(colsample_bytree=ss,class_weight='balanced',verbose=-1)
    m=cls(**kw); m.fit(X_tr_s,y_tr); p=m.predict_proba(X_v_s)[:,1]
    a=roc_auc_score(y_v,p); print(f"   {name}: AUC={a:.4f}")
    p_tr=np.column_stack([p_tr,m.predict_proba(X_tr_s)[:,1]]); p_v=np.column_stack([p_v,p])

meta=LogisticRegression(C=0.1); meta.fit(p_tr,y_tr)
mp=meta.predict_proba(p_v)[:,1]
cal=CalibratedClassifierCV(LogisticRegression(),method='isotonic',cv=3)
cal.fit(mp.reshape(-1,1),y_v); cp=cal.predict_proba(mp.reshape(-1,1))[:,1]

# 6. 评估
print(f"\n📊 置信度分层 (基线={y_v.mean():.0%}):")
best=0
for pct in[99,98,97,95,93,90,85,80]:
    th=np.percentile(cp,pct); mask=cp>=th; n=mask.sum()
    if n>20:
        wr=y_v[mask].mean()*100; ret=d['fwd_10d'].values[vl][mask].mean()*100
        all_ret=d['fwd_10d'].values[vl].mean()*100; bar='█'*int(wr/2)
        if wr>best: best=wr
        print(f"   Top-{100-pct:2d}%: N={n:4d} | 胜率={wr:.1f}% | 10日收益={ret:.1f}% | 超额={ret-all_ret:.1f}% {bar}")

# 7. 保存
sd2=Path("models_v14"); sd2.mkdir(exist_ok=True)
X_all_s=sel.transform(StandardScaler().fit_transform(X))
wp=(1-y.mean())/y.mean()
xgb_f=xgb.XGBClassifier(n_estimators=800,max_depth=6,learning_rate=0.015,subsample=0.65,
    colsample_bytree=0.65,scale_pos_weight=wp,random_state=42,n_jobs=-1,verbosity=0)
xgb_f.fit(X_all_s,y)
lgb_f=lgb.LGBMClassifier(n_estimators=800,max_depth=6,learning_rate=0.015,subsample=0.65,
    colsample_bytree=0.65,class_weight='balanced',random_state=42,n_jobs=-1,verbose=-1)
lgb_f.fit(X_all_s,y)
for n,o in[('xgb_v8',xgb_f),('lgb_v8',lgb_f),('scaler_v8',scaler),('cal_v8',cal),('sel_v8',sel)]:
    joblib.dump(o,sd2/f'{n}.joblib')
joblib.dump(feat_list,sd2/'feature_cols_v8.joblib')

print(f"\n{'='*60}")
print(f"📈 v8.0! 最佳胜率={best:.1f}% | 特征{len(feat_list)}→{X_tr_s.shape[1]} | {int(time.time()-t0)}s")
