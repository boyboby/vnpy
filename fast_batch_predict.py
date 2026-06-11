#!/usr/bin/env python3
"""
高效批量预测 - 使用并发数据获取
一次性获取所有数据，然后进行批量预测
"""
import os
import sys
import json
import time
import warnings
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

warnings.filterwarnings('ignore')
os.environ['PYTHONWARNINGS'] = 'ignore'

import pandas as pd
import numpy as np

import joblib

# 导入模块
from data_loader import BaostockDataLoader, ZZ1000Loader


class FastBatchPredictor:
    """高效批量预测器 - 并发数据获取"""
    
    def __init__(self, max_workers=10):
        self.loader = BaostockDataLoader()
        self.max_workers = max_workers
        self.results = []
        
        os.makedirs('output', exist_ok=True)
        os.makedirs('models_v14', exist_ok=True)
        os.makedirs('cache', exist_ok=True)
        
        # 加载模型
        self.model_dir = "models_v14"
        self.xgb_model = joblib.load(f"{self.model_dir}/xgb_model_optimized.joblib")
        self.lgb_model = joblib.load(f"{self.model_dir}/lgb_model_optimized.joblib")
        self.scaler = joblib.load(f"{self.model_dir}/scaler_optimized.joblib")
        self.feature_cols = joblib.load(f"{self.model_dir}/feature_cols_optimized.joblib")
        
        with open(f"{self.model_dir}/meta_optimized.json", 'r') as f:
            self.meta = json.load(f)
        print(f"   ✅ 模型加载完成 (XGB RankIC: {self.meta.get('xgb_rank_ic', self.meta.get('models',{}).get('xgb',{}).get('rank_ic',0)):.4f}, LGB RankIC: {self.meta.get('lgb_rank_ic', self.meta.get('models',{}).get('lgb',{}).get('rank_ic',0)):.4f})")
    
    def get_stock_list(self):
        """获取股票列表"""
        print("📊 获取中证1000成分股列表...")
        try:
            zz_loader = ZZ1000Loader(filter_emerging=False)
            stocks = zz_loader.load_from_file()  # 从本地文件读取，不从akshare
            
            if stocks:
                print(f"✅ 获取 {len(stocks)} 只股票")
                return stocks
        except Exception as e:
            print(f"⚠️ 获取失败: {e}")
        
        # 备用：从zz1000_stocks.txt读取
        with open('zz1000_stocks.txt', 'r') as f:
            stocks = [line.strip() for line in f if line.strip()]
        print(f"✅ 从文件获取 {len(stocks)} 只股票")
        return stocks
    
    def calculate_basic_features(self, df):
        """计算增强特征 v2.0（26特征，最少30日数据）"""
        df = df.copy().sort_values('date')
        c = df['close']
        
        # 收益
        df['ret_1d'] = c.pct_change()
        df['ret_5d'] = c.pct_change(5)
        df['ret_10d'] = c.pct_change(10)
        
        # 均线偏离
        for p in [5,10,20,30]:
            df[f'ma_ratio_{p}'] = c / (c.rolling(p).mean() + 1e-10)
        
        # 波动率
        df['vol_5d'] = df['ret_1d'].rolling(5).std()
        df['vol_10d'] = df['ret_1d'].rolling(10).std()
        df['vol_20d'] = df['ret_1d'].rolling(20).std()
        
        # RSI
        for p in [6,14]:
            d = c.diff()
            gain = d.clip(lower=0).rolling(p).mean()
            loss = (-d.clip(upper=0)).rolling(p).mean()
            df[f'rsi_{p}'] = 100 - 100/(1 + gain/(loss+1e-10))
        
        # MACD
        e12 = c.ewm(span=12, adjust=False).mean()
        e26 = c.ewm(span=26, adjust=False).mean()
        df['macd'] = e12 - e26
        df['macd_signal'] = df['macd'].ewm(span=9, adjust=False).mean()
        df['macd_hist'] = df['macd'] - df['macd_signal']
        
        # 布林带
        bb_mid = c.rolling(20).mean()
        bb_std = c.rolling(20).std()
        df['bb_position'] = (c - bb_mid) / (2*bb_std + 1e-10)
        df['bb_width'] = (2*bb_std) / (bb_mid + 1e-10)
        
        # 成交量
        df['vol_ma_5'] = df['volume'] / (df['volume'].rolling(5).mean() + 1)
        df['vol_ma_20'] = df['volume'] / (df['volume'].rolling(20).mean() + 1)
        
        # 动量
        df['mom_5'] = c / c.shift(5) - 1
        df['mom_10'] = c / c.shift(10) - 1
        
        # 价格形态
        df['hl_ratio'] = (df['high'] - df['low']) / (c + 1e-10)
        df['hl_ma5'] = df['hl_ratio'].rolling(5).mean()
        df['accel_5'] = df['ret_5d'] - df['ret_5d'].shift(5)
        
        # 换手率
        if 'turn' in df.columns:
            df['turn_ratio'] = df['turn'] / (df['turn'].rolling(5).mean() + 1e-10)
        else:
            df['turn_ratio'] = df['vol_ma_20']
        
        return df
    
    def analyze_single(self, code):
        """分析单只股票"""
        try:
            # 获取数据
            df = self.loader.load_history(code, months=6, use_cache=True)
            
            if df is None or len(df) < 60:
                return None
            
            # 计算基础特征
            df = self.calculate_basic_features(df)
            
            # 获取最新特征
            X = df[self.feature_cols].iloc[-1:].values
            
            if np.isnan(X).any():
                return None
            
            # 标准化
            X_scaled = self.scaler.transform(X)
            
            # 预测
            xgb_pred = self.xgb_model.predict(X_scaled)[0]
            lgb_pred = self.lgb_model.predict(X_scaled)[0]
            ensemble_pred = (xgb_pred + lgb_pred) / 2
            
            # v2.0 评分: 预测收益 × RankIC 缩放
            rank_ic = self.meta.get('ensemble_rank_ic', 0.04)
            score = ensemble_pred * rank_ic * 100
            action = 'HOLD'
            if score > 0.08: action = 'STRONG_BUY'
            elif score > 0.03: action = 'BUY'
            elif score < -0.03: action = 'WATCH'
            
            return {
                'code': code,
                'predicted_2d_return': float(ensemble_pred * 0.4),
                'predicted_5d_return': float(ensemble_pred),
                'xgb_pred': float(xgb_pred),
                'lgb_pred': float(lgb_pred),
                'action': action,
                'confidence': float(abs(ensemble_pred)),
                'score': float(score),
                'rsi': float(df['rsi_6'].iloc[-1]) if pd.notna(df['rsi_6'].iloc[-1]) else 50,
                'trend': 'up' if df['ret_5d'].iloc[-1] > 0 else 'down',
                'volatility': float(df['vol_20d'].iloc[-1] * np.sqrt(252)) if pd.notna(df['vol_20d'].iloc[-1]) else 0,
            }
        except Exception as e:
            return None
    
    def run(self, max_stocks=None):
        """运行批量预测"""
        print("=" * 70)
        print("🚀 高效批量预测系统启动")
        print("=" * 70)
        
        # 获取股票列表
        stocks = self.get_stock_list()
        if max_stocks:
            stocks = stocks[:max_stocks]
        
        print(f"📊 目标股票数: {len(stocks)}")
        
        # 预加载所有数据
        print(f"\n📥 预加载数据 (并发数: {self.max_workers})...")
        t0 = time.time()
        
        # 并发获取所有数据
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            futures = {executor.submit(self.loader.load_history, code, 6, True): code 
                      for code in stocks}
            
            loaded = 0
            for future in as_completed(futures):
                code = futures[future]
                try:
                    df = future.result()
                    if df is not None and len(df) >= 60:
                        loaded += 1
                except:
                    pass
                
                if (loaded + 1) % 100 == 0:
                    elapsed = time.time() - t0
                    rate = (loaded + 1) / elapsed
                    remaining = len(stocks) - loaded - 1
                    eta = remaining / rate if rate > 0 else 0
                    print(f"  预加载进度: {loaded + 1}/{len(stocks)} | 预计剩余: {eta:.0f}秒")
        
        print(f"✅ 数据预加载完成: {loaded} 只股票 | 耗时: {time.time() - t0:.1f}秒")
        
        # 批量预测
        print(f"\n🔮 开始预测...")
        t1 = time.time()
        
        for i, code in enumerate(stocks):
            result = self.analyze_single(code)
            if result:
                self.results.append(result)
            
            if (i + 1) % 100 == 0:
                elapsed = time.time() - t1
                rate = (i + 1) / elapsed
                remaining = len(stocks) - i - 1
                eta = remaining / rate if rate > 0 else 0
                print(f"  预测进度: {i + 1}/{len(stocks)} | 成功率: {len(self.results)}/{i+1} | 预计剩余: {eta:.0f}秒")
        
        print(f"✅ 预测完成: {len(self.results)} 只股票 | 耗时: {time.time() - t1:.1f}秒")
        
        # 保存结果
        self.save_results()
        
        return self.results
    
    def save_results(self):
        """保存预测结果"""
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        # 保存JSON
        json_path = f'output/fast_predictions_{timestamp}.json'
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(self.results, f, ensure_ascii=False, indent=2)
        
        print(f"\n💾 结果已保存: {json_path}")
        
        # 生成摘要
        self.print_summary()
    
    def print_summary(self):
        """打印预测摘要"""
        print("\n" + "=" * 70)
        print("📊 预测结果摘要")
        print("=" * 70)
        
        # 信号分布
        signals = {}
        for stock in self.results:
            action = stock.get('action', 'UNKNOWN')
            signals[action] = signals.get(action, 0) + 1
        
        print(f"\n📈 信号分布:")
        for action, count in sorted(signals.items(), key=lambda x: -x[1]):
            pct = count / len(self.results) * 100
            emoji = {'STRONG_BUY': '🔥', 'BUY': '📈', 'HOLD': '➡️', 'WATCH': '👀'}.get(action, '❓')
            print(f"  {emoji} {action}: {count} ({pct:.1f}%)")
        
        # TOP推荐
        buy_list = [s for s in self.results if s.get('action') in ['BUY', 'STRONG_BUY']]
        buy_list.sort(key=lambda x: x.get('predicted_5d_return', 0), reverse=True)
        
        print(f"\n🔥 TOP 10 买入推荐 (按5日预测收益):")
        for i, stock in enumerate(buy_list[:10], 1):
            code = stock.get('code', 'N/A')
            ret_5d = stock.get('predicted_5d_return', 0) * 100
            ret_2d = stock.get('predicted_2d_return', 0) * 100
            score = stock.get('score', 0)
            print(f"  {i:2d}. {code}: 5日 {ret_5d:+.1f}% | 2日 {ret_2d:+.1f}% | 评分 {score:.1f}")


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--max-stocks', type=int, default=None, help='最大股票数')
    parser.add_argument('--workers', type=int, default=10, help='并发数')
    args = parser.parse_args()
    
    predictor = FastBatchPredictor(max_workers=args.workers)
    predictor.run(max_stocks=args.max_stocks)


if __name__ == '__main__':
    main()
