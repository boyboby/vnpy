#!/usr/bin/env python3
"""
A股AI预测系统 v11.0 - 配置文件（优化版）
=====================================
所有可配置参数集中管理

新增配置：
- 模型选择（RF/GB/Ensemble）
- 特征选择
- 交叉验证
- 缓存优化
"""

import os

# ==================== 数据源配置 ====================
class DataConfig:
    """数据源配置"""
    BAOSTOCK_ADJUST_FLAG = "3"
    ZZ1000_INDEX_CODE = "000852"
    CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache")
    STOCK_LIST_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "zz1000_stocks.txt")
    HISTORY_MONTHS = 12  # 增加到12个月，满足Ichimoku等指标需求
    MIN_DATA_POINTS = 30
    # 缓存配置
    CACHE_ENABLED = True
    CACHE_MAX_AGE_DAYS = 1  # 缓存最大年龄（天）


# ==================== 模型配置 ====================
class ModelConfig:
    """模型配置（支持集成学习、特征选择、超参数优化）"""
    N_ESTIMATORS = 100
    MAX_DEPTH = 10
    RANDOM_STATE = 42
    PREDICT_DAYS_2 = 2
    PREDICT_DAYS_5 = 5
    MIN_R2_2D = 0.7
    MIN_R2_5D = 0.7
    
    # 集成学习配置
    USE_ENSEMBLE = True  # 是否使用集成学习
    ENSEMBLE_WEIGHTS = [0.6, 0.4]  # RF权重, GB权重
    
    # 特征选择配置
    USE_FEATURE_SELECTION = True  # 是否使用特征选择（默认启用）
    N_FEATURES = 30  # 选择Top N特征
    
    # 交叉验证配置
    USE_CROSS_VALIDATION = False  # 是否进行交叉验证（耗时）
    CV_FOLDS = 5  # 交叉验证折数
    
    # 超参数优化配置
    USE_HYPERPARAM_TUNING = False  # 是否进行超参数优化（耗时）
    HYPERPARAM_MODEL_TYPE = 'rf'  # 优化的模型类型 ('rf' 或 'gb')
    HYPERPARAM_N_ITER = 20  # 随机搜索次数
    HYPERPARAM_CV = 3  # 交叉验证折数
    
    # 模型持久化配置
    MODEL_SAVE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")  # 模型保存目录
    MODEL_PREFIX = "stock"  # 模型文件名前缀
    LOAD_EXISTING_MODEL = False  # 是否加载已有模型（如果 exists）
    SAVE_MODEL_AFTER_TRAIN = True  # 训练后是否保存模型
    
    # V12 高级优化配置
    USE_ADVANCED_FEATURES = True  # 是否启用高级功能（特征选择、贝叶斯优化等）
    FEATURE_SELECTION_METHOD = 'auto'  # 特征选择方法 ('boruta', 'genetic', 'stability', 'auto', 'none')
    USE_BAYESIAN_OPTIMIZATION = False  # 是否使用贝叶斯优化（暂不启用以加快速度）
    BAYESIAN_N_TRIALS = 20  # 贝叶斯优化试验次数（减少以加快速度）
    BAYESIAN_TIMEOUT = 300  # 贝叶斯优化超时时间（秒）
    AUTO_MODEL_UPDATE = True  # 是否启用自动模型更新
    PERFORMANCE_DROP_THRESHOLD = 0.1  # 性能下降阈值（触发重新训练）
    MODEL_VERSION_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model_versions")  # 模型版本目录
    PERFORMANCE_TRACKING_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model_tracking")  # 性能追踪目录
    
    # 测试配置
    TEST_STOCKS = ['sh.600036', 'sh.600519', 'sz.000858', 'sz.002594', 'sh.601318']  # 测试股票列表
    TEST_HISTORY_MONTHS = 6  # 测试使用的数据月数（减少以加快测试）


# ==================== 信号配置 ====================  
class SignalConfig:
    """交易信号配置（使用50个技术指标）"""
    STRONG_BUY_THRESHOLD = 20  # 使用更多指标，提高阈值
    BUY_THRESHOLD = 15
    HOLD_THRESHOLD = 8
    PRED_2D_WEIGHT = 5
    PRED_5D_WEIGHT = 4
    RSI_OVERSOLD = 30
    RSI_OVERBOUGHT = 70
    RSI_WEIGHT = 2
    VOL_RATIO_THRESHOLD = 1.5
    VOL_WEIGHT = 1
    # 模型质量阈值
    MIN_R2_2D = 0.05  # 2日预测模型最小R²
    MIN_R2_5D = 0.05  # 5日预测模型最小R²


# ==================== 风险配置 ====================
class RiskConfig:
    """风险管理配置"""
    STOP_LOSS_PCT = 0.05
    TAKE_PROFIT_PCT = 0.10
    MAX_POSITION_PCT = 0.10
    MAX_PORTFOLIO_RISK = 0.02  # 注意拼写：PORTFOLIO（L在I前）
    HIGH_RISK_THRESHOLD = 7
    MEDIUM_RISK_THRESHOLD = 4


# ==================== 回测配置 ====================
class BacktestConfig:
    """回测配置"""
    BACKTEST_DAYS = 60
    INITIAL_CAPITAL = 100000
    COMMISSION_RATE = 0.0003
    STAMP_TAX_RATE = 0.001
    SLIPPAGE = 0.001
    MIN_WIN_RATE = 0.5
    MIN_PROFIT_FACTOR = 1.5


# ==================== 输出配置 ====================
class OutputConfig:
    """输出配置"""
    OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
    PREDICTION_FILE = "stock_predictions_zz1000.json"
    BACKTEST_FILE = "backtest_report.html"
    REPORT_FILE = "trading_report.html"
    TOP_N_DISPLAY = 20
    MAX_STOCKS_ANALYZE = 0  # 0表示无限制，分析所有股票
    RANDOM_SEED = None  # None表示不随机采样
    
    # 特征重要性输出
    SAVE_FEATURE_IMPORTANCE = True
    FEATURE_IMPORTANCE_TOP_N = 15


# ==================== 并行配置 ====================
class ParallelConfig:
    """并行处理配置"""
    N_JOBS = -1
    CHUNK_SIZE = 5
    REQUEST_DELAY = 0.1


# ==================== 日志配置 ====================
class LogConfig:
    """日志配置"""
    LOG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")
    LOG_FILE = "trading_system.log"
    LOG_LEVEL = "INFO"
    LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    
    # 性能监控
    ENABLE_PERFORMANCE_LOG = True


# ==================== 全局配置 ====================
DATA_CONFIG = DataConfig()
MODEL_CONFIG = ModelConfig()
SIGNAL_CONFIG = SignalConfig()
RISK_CONFIG = RiskConfig()
BACKTEST_CONFIG = BacktestConfig()
OUTPUT_CONFIG = OutputConfig()
PARALLEL_CONFIG = ParallelConfig()
LOG_CONFIG = LogConfig()

# 确保目录存在
for directory in [DATA_CONFIG.CACHE_DIR, 
                 OUTPUT_CONFIG.OUTPUT_DIR, 
                 LOG_CONFIG.LOG_DIR]:
    os.makedirs(directory, exist_ok=True)

print("✅ 配置文件加载成功（优化版 v11.0）")
