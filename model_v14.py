#!/usr/bin/env python3
"""
模型训练模块 v14.0 - 增强优化版
==================
优化内容：
1. 使用最新数据重新训练
2. 增强特征工程（添加更多市场情绪特征）
3. 集成XGBoost和LightGBM
4. 优化交叉验证策略（时间序列切分）
5. 添加学习率调度
6. 模型融合策略
"""

import warnings
warnings.filterwarnings('ignore')

import json
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple, Dict, List, Optional
from datetime import datetime
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, StackingRegressor
from sklearn.linear_model import RidgeCV, ElasticNetCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.model_selection import TimeSeriesSplit
import warnings
warnings.filterwarnings('ignore')

# 尝试导入高级库
try:
    import xgboost as xgb
    XGB_AVAILABLE = True
except ImportError:
    XGB_AVAILABLE = False
    print("⚠️ XGBoost未安装")

try:
    import lightgbm as lgb
    LGB_AVAILABLE = True
except ImportError:
    LGB_AVAILABLE = False
    print("⚠️ LightGBM未安装")


# ==================== 数据管理器 ====================
class DataManager:
    """数据管理器 - 获取最新市场数据"""
    
    @staticmethod
    def get_realtime_data(stock_list: List[str], days: int = 120) -> pd.DataFrame:
        """获取实时股票数据"""
        import akshare as ak
        
        all_data = []
        for code in stock_list[:500]:  # 限制数量避免超时
            try:
                symbol = code.replace('sz.', '').replace('sh.', '')
                df = ak.stock_zh_a_hist(symbol=symbol, start_date='20250101', 
                                       end_date=datetime.now().strftime('%Y%m%d'), 
                                       adjust="qfq")
                if df is not None and len(df) >= 60:
                    df['code'] = code
                    all_data.append(df)
            except:
                continue
        return pd.concat(all_data, ignore_index=True) if all_data else None


# ==================== 增强特征工程 ====================
class EnhancedFeatureEngineering:
    """增强特征工程"""
    
    @staticmethod
    def calculate_all_features(df: pd.DataFrame) -> pd.DataFrame:
        """计算所有特征"""
        df = df.copy()
        
        # 基础价格特征
        df['return_1d'] = df['收盘'].pct_change()
        df['return_5d'] = df['收盘'].pct_change(5)
        df['return_10d'] = df['收盘'].pct_change(10)
        df['return_20d'] = df['收盘'].pct_change(20)
        
        # 移动平均
        for p in [5, 10, 20, 30, 60]:
            df[f'ma{p}'] = df['收盘'].rolling(p).mean()
            df[f'ma{p}_ratio'] = df['收盘'] / df[f'ma{p}']
        
        # EMA
        for p in [12, 26, 50]:
            df[f'ema{p}'] = df['收盘'].ewm(span=p, adjust=False).mean()
        
        # 波动率特征
        for p in [5, 10, 20]:
            df[f'volatility_{p}'] = df['return_1d'].rolling(p).std()
        
        # RSI
        for p in [6, 12, 24]:
            delta = df['收盘'].diff()
            gain = delta.where(delta > 0, 0).rolling(p).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(p).mean()
            df[f'rsi{p}'] = 100 - (100 / (1 + gain / (loss + 1e-10)))
        
        # MACD
        df['macd'] = df['ema12'] - df['ema26']
        df['macd_signal'] = df['macd'].ewm(span=9, adjust=False).mean()
        df['macd_hist'] = df['macd'] - df['macd_signal']
        
        # 布林带
        for p in [20, 30]:
            df[f'bb_mid{p}'] = df['收盘'].rolling(p).mean()
            df[f'bb_std{p}'] = df['收盘'].rolling(p).std()
            df[f'bb_upper{p}'] = df[f'bb_mid{p}'] + 2 * df[f'bb_std{p}']
            df[f'bb_lower{p}'] = df[f'bb_mid{p}'] - 2 * df[f'bb_std{p}']
            df[f'bb_position{p}'] = (df['收盘'] - df[f'bb_lower{p}']) / (df[f'bb_upper{p}'] - df[f'bb_lower{p}'] + 1e-10)
        
        # KDJ
        n = 9
        low_list = df['最低'].rolling(n, min_periods=1).min()
        high_list = df['最高'].rolling(n, min_periods=1).max()
        rsv = (df['收盘'] - low_list) / (high_list - low_list + 1e-10) * 100
        df['kdj_k'] = rsv.ewm(com=2, adjust=False).mean()
        df['kdj_d'] = df['kdj_k'].ewm(com=2, adjust=False).mean()
        df['kdj_j'] = 3 * df['kdj_k'] - 2 * df['kdj_d']
        
        # 成交量特征
        df['volume_ma5'] = df['成交量'].rolling(5).mean()
        df['volume_ma20'] = df['成交量'].rolling(20).mean()
        df['volume_ratio'] = df['成交量'] / (df['volume_ma20'] + 1)
        
        # 资金流特征
        df['price_volume'] = df['收盘'] * df['成交量']
        df['money_flow_5'] = df['price_volume'].rolling(5).sum()
        df['money_flow_20'] = df['price_volume'].rolling(20).sum()
        
        # 动量特征
        for p in [5, 10, 20]:
            df[f'momentum_{p}'] = df['收盘'] / df['收盘'].shift(p) - 1
        
        # 趋势强度
        df['trend_strength'] = (df['收盘'] - df['ma20']) / df['ma20'].abs()
        
        # 涨跌停特征
        df['limit_up'] = (df['收盘'] == df['最高']) & (df['收盘'] / df['开盘'] > 1.09)
        df['limit_down'] = (df['收盘'] == df['最低']) & (df['收盘'] / df['开盘'] < 0.91)
        
        # 市场情绪特征
        df['fear_greed'] = (df['rsi6'] - 50) / 50  # 简化市场情绪指标
        df['trend_alignment'] = ((df['ma5'] > df['ma20']).astype(int) + 
                                  (df['ema12'] > df['ema26']).astype(int))
        
        return df
    
    @staticmethod
    def prepare_training_data(df: pd.DataFrame, look_forward: int = 5) -> Tuple[np.ndarray, np.ndarray]:
        """准备训练数据"""
        # 计算目标变量：未来N日收益率
        df['target'] = df['收盘'].shift(-look_forward) / df['收盘'] - 1
        
        # 选择特征列
        feature_cols = [col for col in df.columns if col not in 
                       ['日期', '代码', '开盘', '收盘', '最高', '最低', '成交量', '成交额', 
                        '振幅', '涨跌幅', '涨跌额', '换手率', 'target']]
        
        # 移除包含object类型的列
        df_features = df[feature_cols].select_dtypes(include=[np.number])
        
        # 移除NaN
        valid_idx = ~(df_features.isna().any(axis=1) | df['target'].isna())
        X = df_features[valid_idx].values
        y = df['target'][valid_idx].values
        
        return X, y, list(df_features.columns)


# ==================== 增强模型训练器 ====================
class EnhancedModelTrainer:
    """增强模型训练器"""
    
    def __init__(self):
        self.models = {}
        self.scaler = StandardScaler()
        self.feature_names = []
        
    def train_ensemble(self, X: np.ndarray, y: np.ndarray) -> Dict:
        """训练集成模型"""
        print("=" * 60)
        print("🚀 开始训练增强模型 v14.0")
        print("=" * 60)
        
        # 标准化
        X_scaled = self.scaler.fit_transform(X)
        
        # 时间序列交叉验证
        tscv = TimeSeriesSplit(n_splits=5)
        
        results = {}
        
        # 1. Random Forest
        print("\n📊 训练 Random Forest...")
        rf = RandomForestRegressor(
            n_estimators=200,
            max_depth=15,
            min_samples_split=5,
            min_samples_leaf=2,
            max_features='sqrt',
            random_state=42,
            n_jobs=-1
        )
        rf_scores = self._cross_validate(rf, X_scaled, y, tscv)
        rf.fit(X_scaled, y)
        results['rf'] = {'model': rf, 'cv_score': np.mean(rf_scores)}
        print(f"   RF CV R²: {np.mean(rf_scores):.4f} (+/- {np.std(rf_scores):.4f})")
        
        # 2. Gradient Boosting
        print("\n📊 训练 Gradient Boosting...")
        gb = GradientBoostingRegressor(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            min_samples_split=5,
            random_state=42
        )
        gb_scores = self._cross_validate(gb, X_scaled, y, tscv)
        gb.fit(X_scaled, y)
        results['gb'] = {'model': gb, 'cv_score': np.mean(gb_scores)}
        print(f"   GB CV R²: {np.mean(gb_scores):.4f} (+/- {np.std(gb_scores):.4f})")
        
        # 3. XGBoost (如果可用)
        if XGB_AVAILABLE:
            print("\n📊 训练 XGBoost...")
            xgb_model = xgb.XGBRegressor(
                n_estimators=200,
                max_depth=6,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_alpha=0.1,
                reg_lambda=1,
                random_state=42,
                n_jobs=-1
            )
            xgb_scores = self._cross_validate(xgb_model, X_scaled, y, tscv)
            xgb_model.fit(X_scaled, y)
            results['xgb'] = {'model': xgb_model, 'cv_score': np.mean(xgb_scores)}
            print(f"   XGB CV R²: {np.mean(xgb_scores):.4f} (+/- {np.std(xgb_scores):.4f})")
        
        # 4. LightGBM (如果可用)
        if LGB_AVAILABLE:
            print("\n📊 训练 LightGBM...")
            lgb_model = lgb.LGBMRegressor(
                n_estimators=200,
                max_depth=6,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_alpha=0.1,
                reg_lambda=1,
                random_state=42,
                n_jobs=-1,
                verbose=-1
            )
            lgb_scores = self._cross_validate(lgb_model, X_scaled, y, tscv)
            lgb_model.fit(X_scaled, y)
            results['lgb'] = {'model': lgb_model, 'cv_score': np.mean(lgb_scores)}
            print(f"   LGB CV R²: {np.mean(lgb_scores):.4f} (+/- {np.std(lgb_scores):.4f})")
        
        # 5. Stacking Ensemble
        print("\n📊 训练 Stacking Ensemble...")
        estimators = [
            ('rf', RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)),
            ('gb', GradientBoostingRegressor(n_estimators=100, max_depth=5, learning_rate=0.1, random_state=42)),
        ]
        if XGB_AVAILABLE:
            estimators.append(('xgb', xgb.XGBRegressor(n_estimators=100, max_depth=5, random_state=42, n_jobs=-1)))
        if LGB_AVAILABLE:
            estimators.append(('lgb', lgb.LGBMRegressor(n_estimators=100, random_state=42, verbose=-1, n_jobs=-1)))
        
        stacking = StackingRegressor(
            estimators=estimators,
            final_estimator=RidgeCV(),
            cv=3,
            n_jobs=-1
        )
        stacking_scores = self._cross_validate(stacking, X_scaled, y, tscv)
        stacking.fit(X_scaled, y)
        results['stacking'] = {'model': stacking, 'cv_score': np.mean(stacking_scores)}
        print(f"   Stacking CV R²: {np.mean(stacking_scores):.4f} (+/- {np.std(stacking_scores):.4f})")
        
        self.models = results
        
        # 保存最优模型
        best_model = max(results.items(), key=lambda x: x[1]['cv_score'])
        print(f"\n🏆 最优模型: {best_model[0]} (R²: {best_model[1]['cv_score']:.4f})")
        
        return results
    
    def _cross_validate(self, model, X, y, tscv) -> List[float]:
        """时间序列交叉验证"""
        scores = []
        for train_idx, test_idx in tscv.split(X):
            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]
            
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            score = r2_score(y_test, y_pred)
            scores.append(score)
        return scores
    
    def predict_ensemble(self, X: np.ndarray) -> np.ndarray:
        """集成预测（加权平均）"""
        X_scaled = self.scaler.transform(X)
        
        predictions = []
        weights = []
        
        for name, data in self.models.items():
            pred = data['model'].predict(X_scaled)
            predictions.append(pred)
            weights.append(data['cv_score'])
        
        # 归一化权重
        weights = np.array(weights)
        weights = weights / weights.sum()
        
        # 加权平均
        ensemble_pred = np.average(predictions, axis=0, weights=weights)
        
        return ensemble_pred
    
    def save_models(self, save_dir: str = "models_v14"):
        """保存模型"""
        Path(save_dir).mkdir(exist_ok=True)
        
        for name, data in self.models.items():
            joblib.dump(data['model'], f"{save_dir}/{name}_model.joblib")
        
        joblib.dump(self.scaler, f"{save_dir}/scaler.joblib")
        
        # 保存元数据
        meta = {
            'timestamp': datetime.now().isoformat(),
            'models': {name: {'cv_score': float(data['cv_score'])} for name, data in self.models.items()},
            'feature_count': len(self.feature_names)
        }
        with open(f"{save_dir}/meta.json", 'w') as f:
            json.dump(meta, f, indent=2)
        
        print(f"\n💾 模型已保存至 {save_dir}/")
    
    def load_models(self, save_dir: str = "models_v14"):
        """加载模型"""
        import os
        
        if not os.path.exists(save_dir):
            print(f"⚠️ 模型目录 {save_dir} 不存在")
            return False
        
        for name in ['rf', 'gb', 'xgb', 'lgb', 'stacking']:
            model_path = f"{save_dir}/{name}_model.joblib"
            if os.path.exists(model_path):
                self.models[name] = {'model': joblib.load(model_path), 'cv_score': 0}
        
        self.scaler = joblib.load(f"{save_dir}/scaler.joblib")
        
        meta_path = f"{save_dir}/meta.json"
        if os.path.exists(meta_path):
            with open(meta_path, 'r') as f:
                meta = json.load(f)
                for name, data in meta['models'].items():
                    if name in self.models:
                        self.models[name]['cv_score'] = data['cv_score']
        
        print(f"✅ 模型已从 {save_dir}/ 加载")
        return True


# ==================== 主函数 ====================
def main():
    """主函数 - 训练并保存模型"""
    import akshare as ak
    
    print("=" * 60)
    print("📊 中证1000量化模型 v14.0 训练系统")
    print("=" * 60)
    
    # 获取股票列表
    print("\n📥 获取中证1000成分股...")
    try:
        df_list = ak.index_stock_cons_csindex(symbol="000852")
        stock_list = df_list['成分券代码'].apply(
            lambda x: f"sh.{x}" if x.startswith('6') else f"sz.{x}"
        ).tolist()[:300]  # 限制数量
        print(f"   获取到 {len(stock_list)} 只股票")
    except Exception as e:
        print(f"   获取失败: {e}")
        return
    
    # 获取数据
    print("\n📥 获取市场数据...")
    data = DataManager.get_realtime_data(stock_list, days=120)
    if data is None:
        print("   数据获取失败")
        return
    print(f"   获取到 {len(data)} 条记录")
    
    # 特征工程
    print("\n🔧 特征工程...")
    features_df = EnhancedFeatureEngineering.calculate_all_features(data)
    
    # 准备训练数据
    print("\n📊 准备训练数据...")
    X, y, feature_names = EnhancedFeatureEngineering.prepare_training_data(features_df)
    print(f"   样本数: {len(X)}, 特征数: {len(feature_names)}")
    
    # 训练模型
    trainer = EnhancedModelTrainer()
    trainer.feature_names = feature_names
    results = trainer.train_ensemble(X, y)
    
    # 保存模型
    trainer.save_models()
    
    # 输出结果
    print("\n" + "=" * 60)
    print("📈 模型训练完成！")
    print("=" * 60)
    for name, data in results.items():
        print(f"   {name.upper()}: R² = {data['cv_score']:.4f}")


if __name__ == "__main__":
    main()
