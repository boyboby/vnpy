#!/usr/bin/env python3
"""v9.0 — 主力资金流 + PE/PB 基本面 + 技术指标 = 目标45%胜率"""
import json, joblib, hashlib, numpy as np, pandas as pd, time, warnings
warnings.filterwarnings('ignore')
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import requests
from sklearn.preprocessing import StandardScaler
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.feature_selection import SelectFromModel
import lightgbm as lgb, xgboost as xgb
from data_loader import BaostockDataLoader

t0 = time.time()
print("="*60)
print("🚀 v9.0 — 资金流+基本面+技术指标")
print("="*60)

# ==================== 1. 批量获取资金流和基本面 ====================
print("\n📥 批量获取资金流+基本面...")
headers = {"User-Agent":"Mozilla/5.0","Referer":"https://quote.eastmoney.com/"}

def fetch_fundamental(code):
    """获取单只股票PE/PB"""
    sh = code.startswith("sh"); raw = code.split('.')[1]
    secid = f"{1 if sh else 0}.{raw}"
    try:
        r = requests.get("https://push2.eastmoney.com/api/qt/stock/get",
            params={"secid": secid, "fields":"f43,f57,f58,f162,f167,f170,f171"},
            headers=headers, timeout=5)
        d = r.json()
        if d.get('data'):
            return {'code': code, 'price': d['data'].get('f43',0)/100,
                    'pe': d['data'].get('f162',0)/100, 'pb': d['data'].get('f167',0)/100,
                    'pe_raw': d['data'].get('f162',0)/100, 'pb_raw': d['data'].get('f167',0)/100}
    except: pass
    return None

def fetch_flow(code, days=60):
    """获取单只股票资金流"""
    sh = code.startswith("sh"); raw = code.split('.')[1]
    secid = f"{1 if sh else 0}.{raw}"
    try:
        r = requests.get("https://push2his.eastmoney.com/api/qt/stock/fflow/daykline/get",
            params={"secid": secid, "fields1":"f1,f2,f3",
                "fields2":"f51,f52,f53,f54,f55,f56,f57",
                "lmt": days, "klt":"101"}, headers=headers, timeout=5)
        data = r.json()
        if not data.get('data') or not data['data'].get('klines'): return None
        rows = []
        for line in data['data']['klines']:
            p = line.split(',')
            rows.append({'date': p[0], 'main_net': float(p[1]), 'small': float(p[2]),
                'mid': float(p[3]), 'big': float(p[4]), 'huge': float(p[5]), 'main_pct': float(p[6])})
        df = pd.DataFrame(rows); df['date'] = pd.to_datetime(df['date']); df['code'] = code
        return df
    except: return None

# 获取全市场基本面
with open('full_stock_pool.txt') as f: all_stocks = [l.strip() for l in f if l.strip()]
print(f"   全量池: {len(all_stocks)}只, 并行获取...")
fund_data = {}
pool = ThreadPoolExecutor(max_workers=15)
futures = {pool.submit(fetch_fundamental, c): c for c in all_stocks}
for i, fut in enumerate(as_completed(futures)):
    r = fut.result()
    if r: fund_data[r['code']] = r
    if (i+1)%500==0: print(f"   基本面:{i+1}/{len(all_stocks)} 成功:{len(fund_data)}")
pool.shutdown()
print(f"   基本面: {len(fund_data)}/500={len(fund_data)/min(500,len(all_stocks))*100:.0f}%")

# 获取资金流(前500只股票)
print(f"   资金流: 获取500只...")
flow_data = {}
pool = ThreadPoolExecutor(max_workers=15)
futures = {pool.submit(fetch_flow, c, 60): c for c in all_stocks[:500]}
for i, fut in enumerate(as_completed(futures)):
    r = fut.result()
    if r is not None: flow_data[futures[fut]] = r
    if (i+1)%200==0: print(f"   资金流:{i+1}/500 成功:{len(flow_data)}")
pool.shutdown()
print(f"   资金流: {len(flow_data)}/500只")

# ==================== 2. 加载OHLCV ====================
print("\n📥 加载OHLCV...")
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
print(f"   OHLCV: {len(df)}行 {df.code.nunique()}股")

# ==================== 3. 添加基本面 ====================
print("   添加PE/PB...")
pe_map={}; pb_map={}
for code, info in fund_data.items():
    if info['pe']>0 and info['pe']<1000: pe_map[code]=info['pe']
    if info['pb']>0 and info['pb']<500: pb_map[code]=info['pb']
df['pe'] = df['code'].map(pe_map)
df['pb'] = df['code'].map(pb_map)
# PE/PB 截面
df['pe_cs'] = df.groupby('date')['pe'].rank(pct=True, na_option='keep')
df['pb_cs'] = df.groupby('date')['pb'].rank(pct=True, na_option='keep')
# 估值因子
df['pe_sign'] = (df['pe'] > 0).astype(float)
df['pe_sign'].fillna(0)

# ==================== 4. 添加资金流 ====================
print("   添加资金流特征...")
if flow_data:
    all_flow = pd.concat(flow_data.values()).reset_index(drop=True)
    
    def flow_feat(g):
        g=g.copy().sort_values('date')
        g['main_5d'] = g['main_net'].rolling(5, min_periods=3).sum()
        g['main_10d'] = g['main_net'].rolling(10, min_periods=5).sum()
        g['main_20d'] = g['main_net'].rolling(20, min_periods=10).sum()
        g['big_ratio'] = g['big'] / (g['mid'].abs() + g['small'].abs() + 1e8)
        g['main_pct_ma5'] = g['main_pct'].rolling(5, min_periods=3).mean()
        g['main_pct_ma10'] = g['main_pct'].rolling(10, min_periods=5).mean()
        g['main_mom'] = g['main_5d'] - g['main_5d'].shift(5)
        g['main_reversal'] = -g['main_net'] * np.where(g['main_net']<0, 1, 0)  # 流出反转信号
        return g
    
    all_flow = all_flow.groupby('code', group_keys=False).apply(flow_feat).reset_index(drop=True)
    flow_cols = ['main_5d','main_10d','main_20d','big_ratio','main_pct_ma5','main_pct_ma10','main_mom','main_reversal']
    
    # 截面
    for fc in flow_cols:
        if fc in all_flow.columns:
            all_flow[f'{fc}_cs'] = all_flow.groupby('date')[fc].rank(pct=True)
    
    df = df.merge(all_flow[['code','date'] + flow_cols + [f'{f}_cs' for f in flow_cols if f in all_flow.columns]],
                  on=['code','date'], how='left')
    print(f"   合并资金流特征完成")
    flow_feat_cols = [c for c in df.columns if c.startswith('main_') or c=='big_ratio' or c.startswith('big_ratio_')]
else:
    flow_feat_cols = []
    print("   ⚠️ 无资金流数据")

# ==================== 5. 技术特征 ====================
print("\n🔧 技术特征...")
def fe(g):
    g=g.copy().sort_values('date'); c=g['close']; h=g['high']; l=g['low']; v=g['volume']
    o=g.get('open',c.shift(1)); pc=g.get('preclose',c.shift(1))
    g['ret_1d']=c.pct_change(); g['ret_5d']=c.pct_change(5); g['ret_10d']=c.pct_change(10); g['ret_20d']=c.pct_change(20)
    g['gap']=(o-pc)/pc; g['intraday']=(c-o)/o
    for p in[5,10,20,30]: g[f'ma_ratio_{p}']=c/(c.rolling(p).mean()+1e-10)
    g['vol_5d']=g['ret_1d'].rolling(5).std(); g['vol_10d']=g['ret_1d'].rolling(10).std(); g['vol_20d']=g['ret_1d'].rolling(20).std()
    for p in[6,14]:
        d=c.diff(); gain=d.clip(lower=0).rolling(p).mean(); loss=(-d.clip(upper=0)).rolling(p).mean()
        g[f'rsi_{p}']=100-100/(1+gain/(loss+1e-10))
    e12=c.ewm(12,adjust=False).mean(); e26=c.ewm(26,adjust=False).mean()
    g['macd']=e12-e26; g['macd_signal']=g['macd'].ewm(9,adjust=False).mean(); g['macd_hist']=g['macd']-g['macd_signal']
    bb_mid=c.rolling(20).mean(); bb_std=c.rolling(20).std()
    g['bb_position']=(c-bb_mid)/(2*bb_std+1e-10); g['bb_width']=2*bb_std/(bb_mid+1e-10)
    g['vol_ma_20']=v/(v.rolling(20).mean()+1)
    g['mom_5']=c/c.shift(5)-1; g['mom_10']=c/c.shift(10)-1
    g['hl_ratio']=(h-l)/(c+1e-10); g['hl_ma5']=g['hl_ratio'].rolling(5).mean()
    g['accel']=g['ret_5d']-g['ret_5d'].shift(5); g['streak']=(g['ret_1d']>0).rolling(5).sum()
    tr1=h-l; tr2=np.abs(h-c.shift(1)); tr3=np.abs(l-c.shift(1))
    tr=pd.concat([tr1,tr2,tr3],axis=1).max(axis=1)
    g['atr_14']=tr.rolling(14,min_periods=5).mean()/c
    return g

df=df.groupby('code',group_keys=False).apply(fe).reset_index(drop=True)

cs_list=['ret_5d','ret_10d','ret_20d','vol_20d','mom_5','mom_10','vol_ma_20','rsi_6','rsi_14',
    'bb_position','macd','macd_hist','accel','gap','intraday','atr_14']
for col in cs_list:
    if col in df.columns: df[f'{col}_cs']=df.groupby('date')[col].rank(pct=True)

# 高阶
df['sharpe_5']=df['ret_5d']/(df['vol_20d']+1e-10); df['sharpe_cs']=df.groupby('date')['sharpe_5'].rank(pct=True)
df['mean_rev']=df['ret_5d']*(1-df['rsi_14']/100)
df['mom_div']=df['mom_10']-df['mom_5']

# ==================== 6. 目标 + 特征构建 ====================
print("\n🎯 目标: Top-10% | 10日收益")
df['future_ret']=df.groupby('code')['close'].shift(-10)/df['close']-1
df['target']=df.groupby('date')['future_ret'].transform(lambda x:(x>=x.quantile(0.9)).astype(int))

exclude=['date','code','open','high','low','close','preclose','volume','amount','turn','target','future_ret']
feat_list=[c for c in df.columns if c not in exclude and not c.startswith(('ma5','ma10','ma20','ma30','ema','bb_mid'))]
# 只要求target非NaN，特征NaN由模型处理
d=df.dropna(subset=['target'])
# 填充新增特征为0（XGB/LGB都处理NaN但保守起见）
for c in feat_list:
    if c not in d.columns:
        d[c]=0
d[feat_list]=d[feat_list].fillna(0)
X=d[feat_list].values; y=d['target'].values
print(f"   样本:{len(X):,} 正样本:{y.mean()*100:.1f}% 特征:{len(feat_list)}")
has_fund=len([c for c in feat_list if c.startswith('main_')])>0
print(f"   含PE/PB: {'pe_cs' in feat_list} | 含资金流: {has_fund}({len([c for c in feat_list if c.startswith('main_')])}个)")

# 划分
dates=d['date'].unique(); sd=dates[int(len(dates)*0.85)]
tr=d['date']<=sd; vl=d['date']>sd
X_tr,y_tr=X[tr],y[tr]; X_v,y_v=X[vl],y[vl]
print(f"   训练:{len(X_tr):,} 验证:{len(X_v):,}")

# ==================== 7. 特征选择 + 训练 ====================
scaler=StandardScaler(); X_tr_s=scaler.fit_transform(X_tr)
sel=SelectFromModel(xgb.XGBClassifier(n_estimators=100,random_state=42,n_jobs=-1,verbosity=0), threshold='median')
sel.fit(X_tr_s,y_tr)
X_tr_s=sel.transform(X_tr_s); X_v_s=sel.transform(scaler.transform(X_v))
print(f"   特征选择: {len(feat_list)}→{X_tr_s.shape[1]}")

print(f"\n🚀 XGB+LGB 训练...")
w=(1-y_tr.mean())/y_tr.mean()
xgb_clf=xgb.XGBClassifier(n_estimators=500,max_depth=5,learning_rate=0.02,subsample=0.7,
    colsample_bytree=0.7,scale_pos_weight=w,reg_alpha=0.5,random_state=42,n_jobs=-1,verbosity=0)
xgb_clf.fit(X_tr_s,y_tr); xp=xgb_clf.predict_proba(X_v_s)[:,1]
print(f"   XGB AUC: {roc_auc_score(y_v,xp):.4f}")

lgb_clf=lgb.LGBMClassifier(n_estimators=500,max_depth=5,learning_rate=0.02,subsample=0.7,
    colsample_bytree=0.7,class_weight='balanced',reg_alpha=0.5,random_state=42,n_jobs=-1,verbose=-1)
lgb_clf.fit(X_tr_s,y_tr); lp=lgb_clf.predict_proba(X_v_s)[:,1]
print(f"   LGB AUC: {roc_auc_score(y_v,lp):.4f}")

ens=(xp+lp)/2
cal=CalibratedClassifierCV(LogisticRegression(),method='isotonic',cv=3)
cal.fit(ens.reshape(-1,1),y_v); cp=cal.predict_proba(ens.reshape(-1,1))[:,1]

# ==================== 8. 评估 ====================
print(f"\n📊 置信度分层 (基线={y_v.mean():.0%}):")
best=0
for pct in[99,98,97,95,93,90,85,80]:
    th=np.percentile(cp,pct); mask=cp>=th; n=mask.sum()
    if n>20:
        wr=y_v[mask].mean()*100
        ret_vals=d['future_ret'].values[vl][mask]
        all_vals=d['future_ret'].values[vl]
        ret=np.nanmean(ret_vals)*100 if ret_vals.size>0 else 0
        all_ret=np.nanmean(all_vals)*100
        bar='█'*int(wr/3)
        if wr>best: best=wr
        print(f"   Top-{100-pct:2d}%: N={n:4d} | 胜率={wr:.1f}% | 收益={ret:.1f}% | 超额={ret-all_ret:.1f}% {bar}")

# 特征贡献
imp=xgb_clf.feature_importances_
sel_idx=np.where(sel.get_support())[0]
feat_imp=list(zip([feat_list[i] for i in sel_idx], imp))
feat_imp.sort(key=lambda x:-x[1])
fund_feats=['pe_cs','pb_cs','pe_sign']; flow_feats=[c for c in feat_list if c.startswith('main_') or c.startswith('big_ratio')]
print(f"\n📊 新特征贡献:")
for f,im in feat_imp[:20]:
    tag='💰资金流' if f in flow_feats else '📊估值' if f in fund_feats else ''
    if tag: print(f"   {f:<25} {im:.4f} {tag}")

# 保存
sd2=Path("models_v14"); sd2.mkdir(exist_ok=True)
X_all_s=sel.transform(StandardScaler().fit_transform(X))
wp=(1-y.mean())/y.mean()
xgb_f=xgb.XGBClassifier(n_estimators=800,max_depth=6,learning_rate=0.015,subsample=0.65,
    colsample_bytree=0.65,scale_pos_weight=wp,random_state=42,n_jobs=-1,verbosity=0)
xgb_f.fit(X_all_s,y)
lgb_f=lgb.LGBMClassifier(n_estimators=800,max_depth=6,learning_rate=0.015,subsample=0.65,
    colsample_bytree=0.65,class_weight='balanced',random_state=42,n_jobs=-1,verbose=-1)
lgb_f.fit(X_all_s,y)
for n,o in[('xgb_v9',xgb_f),('lgb_v9',lgb_f),('scaler_v9',scaler),('cal_v9',cal),('sel_v9',sel)]:
    joblib.dump(o,sd2/f'{n}.joblib')
joblib.dump(feat_list,sd2/'feature_cols_v9.joblib')

print(f"\n{'='*60}")
print(f"📈 v9.0 完成! 最佳胜率={best:.1f}% | {int(time.time()-t0)}s")
print(f"💡 资金流{len(flow_data)}只 + PE/PB{len(fund_data)}只 + 技术指标")
