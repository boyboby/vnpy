# A股AI预测系统 v11.0 使用指南

## 🚀 快速开始

### 运行系统
```bash
cd /Users/felix/Dev/vnpy
python stock_ai_v10.py
```

系统会自动：
1. 尝试使用优化版模型（集成学习）
2. 如果失败，回退到标准版模型
3. 分析完成后，输出性能统计和特征重要性分析

---

## 📊 新增功能

### 1. 集成学习（模型优化）
**原理**：同时使用Random Forest和Gradient Boosting，加权平均预测

**优势**：
- 减少过拟合
- 提升泛化能力
- 更准确的预测

**配置**（在 `config.py` 中）：
```python
class ModelConfig:
    USE_ENSEMBLE = True  # 是否使用集成学习
    ENSEMBLE_WEIGHTS = [0.6, 0.4]  # RF权重, GB权重
```

**禁用集成学习**（如果训练太慢）：
```python
USE_ENSEMBLE = False  # 只使用Random Forest
```

### 2. 特征重要性分析
**自动输出**：程序末尾自动对Top 1股票进行特征重要性分析

**输出内容**：
- Top 15重要特征（按重要性排序）
- 保存特征重要性到CSV文件（`feature_importance_XXX.csv`）

**用途**：
- 识别最重要的技术指标
- 为后续特征选择打下基础
- 理解模型预测逻辑

### 3. 性能监控
**自动统计**：
- 总耗时
- 分析股票数
- 平均每只股票耗时
- 开始和结束时间

**输出示例**：
```
⏱️ 性能统计
================================================================================
   总耗时: 120.5 秒
   分析股票数: 100
   平均每只耗时: 1.2 秒
   结束时间: 2026-04-28 15:30:45
```

### 4. 交叉验证（可选）
**功能**：使用5折交叉验证评估模型泛化能力

**配置**（在 `config.py` 中）：
```python
class ModelConfig:
    USE_CROSS_VALIDATION = True  # 是否进行交叉验证（耗时）
    CV_FOLDS = 5  # 交叉验证折数
```

**注意**：交叉验证会显著增加训练时间，默认禁用

---

## 📂 文件说明

### 核心文件
1. `stock_ai_v10.py` - 主程序（已优化）
2. `model_v11.py` - 优化版模型训练模块（新增）
3. `config.py` - 配置文件（已优化）
4. `feature_engineering.py` - 特征工程模块
5. `data_loader.py` - 数据加载模块

### 文档文件
1. `OPTIMIZATION_SUMMARY.md` - 优化总结文档（新增）
2. `USAGE_GUIDE.md` - 本使用指南（新增）

### 输出文件
1. `output/stock_predictions_zz1000.json` - 预测结果
2. `output/trading_report.html` - 交易报告（HTML可视化）
3. `output/feature_importance_XXX.csv` - 特征重要性分析（新增）

---

## ⚙️ 配置建议

### 速度优先（快速分析）
```python
# config.py
class ModelConfig:
    USE_ENSEMBLE = False  # 禁用集成学习
    USE_CROSS_VALIDATION = False  # 禁用交叉验证
    N_ESTIMATORS = 50  # 减少树的数量

class ParallelConfig:
    N_JOBS = -1  # 使用所有CPU

class OutputConfig:
    MAX_STOCKS_ANALYZE = 50  # 限制分析数量
```

### 准确性优先（最佳预测）
```python
# config.py
class ModelConfig:
    USE_ENSEMBLE = True  # 使用集成学习
    USE_CROSS_VALIDATION = True  # 启用交叉验证
    N_ESTIMATORS = 200  # 增加树的数量
    MAX_DEPTH = 15  # 增加树深度

class OutputConfig:
    MAX_STOCKS_ANALYZE = 0  # 分析所有股票
```

### 平衡模式（推荐）
```python
# config.py
class ModelConfig:
    USE_ENSEMBLE = True  # 使用集成学习
    USE_CROSS_VALIDATION = False  # 禁用交叉验证（太慢）
    N_ESTIMATORS = 100  # 默认值
    MAX_DEPTH = 10  # 默认值
```

---

## 📊 解读输出

### 1. 模型加载信息
```
✅ 模型模块加载成功（优化版 v11.0 - 集成学习）
```
- 如果看到此信息，表示正在使用优化版模型
- 如果看到"标准版 v10.0"，表示回退到原版模型

### 2. 特征重要性分析
```
🔍 对Top1股票 sh.600000 进行特征重要性分析...
================================================================================
   📊 Top 15 重要特征:
      rsi               : 0.0823
       macd_hist         : 0.0756
       kdj_k             : 0.0689
       ...

   💾 特征重要性已保存至: output/feature_importance_sh.600000.csv
```
- 重要性分数越高，该特征对预测的贡献越大
- 可用于后续特征选择（只保留重要特征）

### 3. 性能统计
```
⏱️ 性能统计
================================================================================
   总耗时: 120.5 秒
   分析股票数: 100
   平均每只耗时: 1.2 秒
   结束时间: 2026-04-28 15:30:45
```
- 如果平均耗时太长（> 5秒），考虑减少 `N_ESTIMATORS` 或禁用集成学习
- 如果分析股票数太少，检查 `MAX_STOCKS_ANALYZE` 配置

---

## 🔧 后续优化建议

### 1. 特征选择（提升速度）
根据特征重要性分析，只选择Top N特征（如Top 30）：
```python
# config.py
class ModelConfig:
    USE_FEATURE_SELECTION = True  # 启用特征选择
    N_FEATURES = 30  # 选择Top 30特征
```

### 2. 模型持久化（大幅提升速度）
保存训练好的模型，避免重复训练：
- 修改 `stock_ai_v10.py`，在训练后保存模型
- 下次分析时，直接加载模型
- **预期速度提升**：50-80%

### 3. 超参数优化（提升准确性）
使用随机搜索或贝叶斯优化，自动寻找最优超参数：
- 添加 `sklearn.model_selection.RandomizedSearchCV`
- 搜索空间：`n_estimators`, `max_depth`, `learning_rate` 等
- **预期准确性提升**：5-15%

---

## 🚨 故障排除

### 问题1：优化版模型加载失败
**现象**：
```
✅ 模型模块加载成功（标准版 v10.0）
```
**原因**：`model_v11.py` 导入失败（可能是scikit-learn版本太低）

**解决方案**：
1. 升级scikit-learn：`pip install -U scikit-learn`
2. 或者继续使用标准版（功能正常，只是没有集成学习）

### 问题2：训练速度太慢
**现象**：分析一只股票需要 > 5秒

**原因**：
- 启用了集成学习（`USE_ENSEMBLE = True`）
- 或者 `N_ESTIMATORS` 设置太高

**解决方案**：
```python
# config.py
class ModelConfig:
    USE_ENSEMBLE = False  # 禁用集成学习
    N_ESTIMATORS = 50  # 减少树的数量
```

### 问题3：特征重要性分析失败
**现象**：
```
⚠️ 特征重要性分析失败: ...
```
**原因**：通常是数据不足或模型训练失败

**解决方案**：
- 检查数据加载是否正常
- 检查 `HISTORY_MONTHS` 配置（建议 ≥ 12）
- 查看日志文件 `logs/trading_system.log`

---

## 📞 支持与反馈

如果你在使用过程中遇到问题，或者需要进一步优化特定功能，请随时反馈！

**已知问题**：
1. 交叉验证会显著增加训练时间，建议仅在调试时启用
2. 特征重要性分析仅针对Top 1股票，如需所有股票的分析，需手动修改代码

**下一步优化**：
建议优先实施"模型持久化"，可大幅提升分析速度。

---

**文档版本**：v1.0
**创建时间**：2026-04-28
**适用系统版本**：v11.0（优化版）
