#!/usr/bin/env python3
"""
数据加载模块 v10.0
=================
功能：
1. 从baostock获取真实K线数据
2. 从akshare获取中证1000成分股
3. 数据缓存管理
4. 增量更新
"""

import os
import json
import time
import hashlib
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import numpy as np

# 清除代理设置
for key in ['http_proxy', 'https_proxy', 'HTTP_PROXY', 'HTTPS_PROXY']:
    os.environ[key] = ''
os.environ['no_proxy'] = '*'

# 导入配置
try:
    from config import DATA_CONFIG
except ImportError:
    print("⚠️  配置文件不存在，使用默认配置")
    DATA_CONFIG = None


class BaostockDataLoader:
    """使用baostock获取免费A股数据（无需注册）"""
    
    def __init__(self, cache_dir=None):
        self.cache = {}
        self.cache_dir = cache_dir or (DATA_CONFIG.CACHE_DIR if DATA_CONFIG else "./cache")
        Path(self.cache_dir).mkdir(exist_ok=True)
        
        # 登录baostock
        self._login()
    
    def _login(self):
        """登录baostock"""
        try:
            import baostock as bs
            self.bs = bs
            lg = bs.login()
            if lg.error_code == '0':
                self.available = True
                print("✅ baostock 登录成功")
            else:
                self.available = False
                print(f"⚠️  baostock 登录失败: {lg.error_msg}")
        except ImportError:
            self.available = False
            print("❌ baostock 未安装")
    
    def _get_cache_key(self, code, months):
        """生成缓存键"""
        return f"{code}_{months}m"
    
    def _get_cache_path(self, cache_key):
        """获取缓存文件路径"""
        # 使用MD5避免文件名过长
        filename = hashlib.md5(cache_key.encode()).hexdigest() + ".json"
        return Path(self.cache_dir) / filename
    
    def _load_from_cache(self, cache_key, max_age_days=7):
        """从缓存加载数据"""
        cache_path = self._get_cache_path(cache_key)
        
        if not cache_path.exists():
            return None
        
        # 检查缓存年龄
        age = datetime.now() - datetime.fromtimestamp(cache_path.stat().st_mtime)
        if age.days > max_age_days:
            return None
        
        try:
            with open(cache_path, 'r') as f:
                data = json.load(f)
            df = pd.DataFrame(data['data'])
            df['date'] = pd.to_datetime(df['date'])
            return df
        except Exception as e:
            print(f"   ⚠️  缓存加载失败: {e}")
            return None
    
    def _save_to_cache(self, cache_key, df):
        """保存数据到缓存"""
        cache_path = self._get_cache_path(cache_key)
        
        try:
            data = {
                'cache_key': cache_key,
                'cached_at': datetime.now().isoformat(),
                'data': df.to_dict('records')
            }
            with open(cache_path, 'w') as f:
                json.dump(data, f, default=str)
        except Exception as e:
            print(f"   ⚠️  缓存保存失败: {e}")
    
    def incremental_update(self, code, months=15):
        """
        增量更新数据 - 只下载缓存之后的新数据
        
        参数：
            code: 股票代码
            months: 获取多少个月的数据（作为数据窗口上限）
            
        返回：
            合并后的DataFrame，或None（如果失败）
        """
        cache_key = self._get_cache_key(code, months)
        cache_path = self._get_cache_path(cache_key)
        
        # 尝试读取现有缓存
        cached_df = self._load_from_cache(cache_key, max_age_days=30)  # 缓存有效期延长到30天
        
        if not self.available:
            return self._generate_mock(code, months)
        
        try:
            end_date = datetime.now().strftime('%Y-%m-%d')
            
            # 如果有缓存，获取缓存的最后日期，只下载新数据
            if cached_df is not None and len(cached_df) > 0:
                cache_end_date = cached_df['date'].max()
                
                # 判断是否需要更新（缓存数据是否包含今天或昨天的数据）
                today = datetime.now().date()
                cache_date = cache_end_date.date()
                
                # 如果缓存包含最近3天内的数据，认为是新鲜的，不需要更新
                if (today - cache_date).days <= 3:
                    return cached_df
                
                # 否则，增量下载从缓存最后日期之后的数据
                start_date = (cache_end_date + timedelta(days=1)).strftime('%Y-%m-%d')
                print(f"      增量更新 {code}: {start_date} 至今", end="", flush=True)
                
            else:
                # 无缓存，全量下载
                start_date = (datetime.now() - timedelta(days=months*30)).strftime('%Y-%m-%d')
                print(f"      全量下载 {code}...", end="", flush=True)
            
            # 下载新数据
            adjust_flag = DATA_CONFIG.BAOSTOCK_ADJUST_FLAG if DATA_CONFIG else "3"
            rs = self.bs.query_history_k_data_plus(
                code,
                "date,code,open,high,low,close,preclose,volume,amount,turn,pctChg",
                start_date=start_date,
                end_date=end_date,
                frequency="d",
                adjustflag=adjust_flag
            )
            
            # 转换为DataFrame
            data_list = []
            while (rs.error_code == '0') & rs.next():
                data_list.append(rs.get_row_data())
            
            if len(data_list) == 0:
                # 没有新数据，返回缓存
                if cached_df is not None:
                    return cached_df
                print(f" ❌ 无新数据")
                return None
            
            new_df = pd.DataFrame(data_list, columns=rs.fields)
            new_df['date'] = pd.to_datetime(new_df['date'])
            for col in ['open', 'high', 'low', 'close', 'preclose', 'volume', 'amount', 'turn', 'pctChg']:
                new_df[col] = pd.to_numeric(new_df[col], errors='coerce')
            
            print(f" ✅ {len(new_df)} 条新数据", end="", flush=True)
            
            # 合并新旧数据
            if cached_df is not None and len(cached_df) > 0:
                combined_df = pd.concat([cached_df, new_df], ignore_index=True)
                combined_df = combined_df.drop_duplicates(subset=['date'], keep='last')
                combined_df = combined_df.sort_values('date').reset_index(drop=True)
                combined_df = combined_df.dropna()
                print(f" (合并后共 {len(combined_df)} 条)")
                
                # 保存合并后的数据
                self._save_to_cache(cache_key, combined_df)
                self.cache[cache_key] = combined_df
                return combined_df
            else:
                # 无缓存，保存并返回新数据
                new_df = new_df.dropna()
                self._save_to_cache(cache_key, new_df)
                self.cache[cache_key] = new_df
                print(f"")
                return new_df
                
        except Exception as e:
            print(f" ❌ 错误: {e}")
            if cached_df is not None:
                return cached_df
            return None
    
    def load_history(self, code, months=6, use_cache=True):
        """
        加载历史数据
        
        参数：
            code: baostock格式代码（如 'sh.600036'）
            months: 获取多少个月的数据
            use_cache: 是否使用缓存
            
        返回：
            包含OHLCV的DataFrame
        """
        cache_key = self._get_cache_key(code, months)
        
        # 尝试从缓存加载
        if use_cache:
            cached = self._load_from_cache(cache_key)
            if cached is not None:
                print(f"   📦 从缓存加载 {code}")
                return cached
        
        # 缓存未命中，从网络获取
        if not self.available:
            return self._generate_mock(code, months)
        
        try:
            # 计算日期范围
            end_date = datetime.now().strftime('%Y-%m-%d')
            start_date = (datetime.now() - timedelta(days=months*30)).strftime('%Y-%m-%d')
            
            # 查询数据
            adjust_flag = DATA_CONFIG.BAOSTOCK_ADJUST_FLAG if DATA_CONFIG else "3"
            print(f"      从baostock获取 {code}...", end="", flush=True)
            
            rs = self.bs.query_history_k_data_plus(
                code,
                "date,code,open,high,low,close,preclose,volume,amount,turn,pctChg",
                start_date=start_date,
                end_date=end_date,
                frequency="d",
                adjustflag=adjust_flag
            )
            
            # 转换为DataFrame
            data_list = []
            while (rs.error_code == '0') & rs.next():
                data_list.append(rs.get_row_data())
            
            if len(data_list) == 0:
                print(f" ❌ 无数据")
                return None
            
            df = pd.DataFrame(data_list, columns=rs.fields)
            
            # 数据清洗
            df['date'] = pd.to_datetime(df['date'])
            for col in ['open', 'high', 'low', 'close', 'preclose', 'volume', 'amount', 'turn', 'pctChg']:
                df[col] = pd.to_numeric(df[col], errors='coerce')
            
            # 按日期排序
            df = df.sort_values('date').reset_index(drop=True)
            
            # 去除NaN
            df = df.dropna()
            
            print(f" ✅ 获取 {len(df)} 条真实数据")
            
            # 保存到缓存
            self._save_to_cache(cache_key, df)
            self.cache[cache_key] = df
            
            return df
            
        except Exception as e:
            print(f" ❌ 错误: {e}")
            return None
    
    def _generate_mock(self, code, months):
        """生成模拟数据（备用）"""
        print(f"   🎲 生成模拟数据 {code}...", end="", flush=True)
        
        dates = pd.date_range(end=datetime.now(), periods=months*30, freq='B')
        n = len(dates)
        
        base_price = 30 + hash(code) % 100
        
        np.random.seed(abs(hash(code)) % (2**32))
        returns = np.random.normal(0.0005, 0.02, n)
        prices = base_price * np.exp(np.cumsum(returns))
        
        df = pd.DataFrame({
            'date': dates,
            'code': [code] * n,
            'open': prices * (1 + np.random.uniform(-0.005, 0.005, n)),
            'high': prices * (1 + np.random.uniform(0, 0.015, n)),
            'low': prices * (1 + np.random.uniform(-0.015, 0, n)),
            'close': prices,
            'volume': np.random.randint(1000000, 50000000, n),
            'amount': prices * np.random.randint(1000000, 50000000, n),
            'turn': np.random.uniform(0.5, 5.0, n),
            'pctChg': returns * 100,
        })
        
        print(f" ✅ 生成 {len(df)} 条模拟数据")
        return df
    
    def logout(self):
        """登出baostock"""
        if self.available:
            self.bs.logout()
            print("✅ baostock 已登出")


class ZZ1000Loader:
    """加载中证1000成分股（非ST、新兴行业/电力行业）"""
    
    # 新兴行业关键词（申万一级行业中的成长性行业）
    EMERGING_INDUSTRIES = [
        # 科技类
        '电子', '计算机', '传媒', '通信',
        # 新能源/高端制造
        '电气设备', '新能源汽车', '锂电池', '光伏',
        '国防军工', '航空航天', '高端装备',
        # 新材料/化工
        '化工', '新材料', '稀土',
        # 金融科技
        '非银金融', '银行',
        # 电力相关
        '电力', '水电', '火电', '核电', '风电', '太阳能', '储能',
    ]
    
    # 电力行业关键词
    POWER_INDUSTRIES = [
        '电力', '电网', '水电', '火电', '核电',
        '风电', '太阳能', '光伏发电', '储能', '充电桩',
        '电力设备', '电力系统', '新能源发电',
    ]
    
    def __init__(self, stock_list_file=None, filter_emerging=True, filter_power=False):
        self.stock_list = []
        self.stock_list_file = stock_list_file or (
            DATA_CONFIG.STOCK_LIST_FILE if DATA_CONFIG else "./zz1000_stocks.txt"
        )
        self.filter_emerging = filter_emerging
        self.filter_power = filter_power  # 是否筛选电力行业
        self.stock_industries = {}  # 缓存股票行业信息
        self.power_stocks = []  # 电力行业股票列表
    
    def load_from_akshare(self, force_update=False):
        """从akshare获取中证1000成分股（过滤ST+新兴行业）"""
        # 如果文件存在且不强制更新，从文件加载
        if os.path.exists(self.stock_list_file) and not force_update:
            print(f"📦 从本地文件加载股票列表: {self.stock_list_file}")
            return self.load_from_file()
        
        try:
            import akshare as ak
            print("📊 正在从akshare获取中证1000成分股...")
            
            index_code = DATA_CONFIG.ZZ1000_INDEX_CODE if DATA_CONFIG else "000852"
            df = ak.index_stock_cons_csindex(symbol=index_code)
            
            # 过滤ST股票
            if '成分券名称' in df.columns:
                df_filtered = df[~df['成分券名称'].str.contains('ST|退', na=False)]
            else:
                df_filtered = df
            
            print(f"✅ 过滤ST后剩余 {len(df_filtered)} 只")
            
            # 转换代码格式：000012 -> sz.000012, 600036 -> sh.600036
            codes_with_names = []
            for _, row in df_filtered.iterrows():
                code_raw = str(row['成分券代码']).zfill(6)
                name = row.get('成分券名称', '')
                if code_raw.startswith('6'):
                    codes_with_names.append((f'sh.{code_raw}', name))
                elif code_raw.startswith('0') or code_raw.startswith('3'):
                    codes_with_names.append((f'sz.{code_raw}', name))
            
            # 获取行业分类并过滤新兴行业
            if self.filter_emerging:
                print("🏭 正在获取行业分类，过滤非新兴行业股票...")
                try:
                    # 获取申万行业分类
                    sw_df = ak.sw_index_second_cons_sina(symbol="801010")
                    print(f"   获取到 {len(sw_df)} 个申万行业分类")
                    
                    # 批量获取股票行业
                    emerging_stocks = []
                    emerging_count = 0
                    
                    for i, (code, name) in enumerate(codes_with_names):
                        try:
                            # 获取单只股票的行业信息
                            industry_df = ak.stock_board_industry_name_em(symbol=name)
                            if industry_df is not None and len(industry_df) > 0:
                                industry = industry_df.iloc[0]['板块名称'] if '板块名称' in industry_df.columns else ''
                            else:
                                industry = ''
                            
                            self.stock_industries[code] = industry
                            
                            # 检查是否为新兴行业
                            is_emerging = any(keyword in industry for keyword in self.EMERGING_INDUSTRIES)
                            if is_emerging:
                                emerging_stocks.append(code)
                                emerging_count += 1
                            
                            # 每100只显示一次进度
                            if (i + 1) % 100 == 0:
                                print(f"   进度: {i+1}/{len(codes_with_names)} (新兴行业: {emerging_count})")
                                
                        except Exception as e:
                            # 获取行业失败时，默认保留该股票
                            self.stock_industries[code] = '未知'
                            emerging_stocks.append(code)
                    
                    self.stock_list = emerging_stocks
                    print(f"✅ 过滤新兴行业后剩余 {len(self.stock_list)} 只")
                    
                except Exception as e:
                    print(f"⚠️ 获取行业分类失败，使用全部非ST股票: {e}")
                    self.stock_list = [code for code, _ in codes_with_names]
            else:
                self.stock_list = [code for code, _ in codes_with_names]
            
            print(f"✅ 共获取 {len(self.stock_list)} 只中证1000非ST新兴行业成分股")
            
            # 保存到本地文件
            with open(self.stock_list_file, 'w') as f:
                for code in self.stock_list:
                    f.write(f"{code}\n")
            print(f"💾 股票列表已保存至 {self.stock_list_file}")
            
            return self.stock_list
            
        except ImportError:
            print("❌ akshare 未安装")
            return self.load_from_file()
        except Exception as e:
            print(f"❌ 从akshare获取失败: {e}")
            return self.load_from_file()
    
    def load_from_file(self):
        """从本地文件加载中证1000成分股"""
        if os.path.exists(self.stock_list_file):
            with open(self.stock_list_file, 'r') as f:
                self.stock_list = [line.strip() for line in f if line.strip()]
            print(f"✅ 从本地文件加载 {len(self.stock_list)} 只股票")
            return self.stock_list
        else:
            print(f"❌ 本地文件不存在: {self.stock_list_file}")
            return []
    
    def get_stock_pool(self, max_count=None, random_seed=None, sample_size=None):
        """
        返回股票池
        
        参数：
            max_count: 最大股票数（None=全部）
            random_seed: 随机种子（None=不随机）
            sample_size: 随机抽样数量（None=不抽样）
            
        返回：
            股票代码列表
        """
        if not self.stock_list:
            self.load_from_akshare()
        
        stocks = self.stock_list
        
        # 随机抽样
        if sample_size and len(stocks) > sample_size:
            import random
            if random_seed:
                random.seed(random_seed)
            stocks = random.sample(stocks, sample_size)
            print(f"🎲 随机抽样 {len(stocks)} 只股票（种子：{random_seed}）")
        
        # 限制数量
        if max_count and len(stocks) > max_count:
            stocks = stocks[:max_count]
            print(f"⚠️  限制分析数量：{len(stocks)} 只")
        
        return stocks


# ==================== 测试代码 ====================
if __name__ == '__main__':
    print("=" * 80)
    print("测试数据加载模块")
    print("=" * 80)
    
    # 测试中证1000成分股加载
    print("\n1️⃣ 测试中证1000成分股加载...")
    zz1000_loader = ZZ1000Loader()
    stocks = zz1000_loader.load_from_akshare(force_update=False)
    print(f"   加载 {len(stocks)} 只股票")
    print(f"   前5只：{stocks[:5]}")
    
    # 测试K线数据加载
    print("\n2️⃣ 测试K线数据加载...")
    data_loader = BaostockDataLoader()
    df = data_loader.load_history('sh.600036', months=6)
    
    if df is not None:
        print(f"   成功加载 {len(df)} 条数据")
        print(f"   最新收盘价：{df['close'].iloc[-1]:.2f}")
        print(f"   数据范围：{df['date'].iloc[0].strftime('%Y-%m-%d')} 至 {df['date'].iloc[-1].strftime('%Y-%m-%d')}")
    
    # 登出
    data_loader.logout()
    
    print("\n✅ 测试完成")
