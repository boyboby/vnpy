# 东方财富自动交易系统 - 快速上手指南

## 🎯 系统功能

### 已实现功能

1. **✅ 账户管理**
   - 自动登录东方财富客户端
   - 查询账户余额、可用资金
   - 查询持仓、成本、盈亏

2. **✅ 交易执行**
   - 市价买入/卖出
   - 限价买入/卖出
   - 支持 100 股整数倍
   - 自动撤单

3. **✅ 量化策略**
   - 对接之前优化的选股模型
   - 自动生成交易信号
   - 支持多策略组合

4. **✅ 风险管理**
   - 单只股票仓位限制
   - 自动止损（默认 5%）
   - 自动止盈（默认 20%）
   - 总资金亏损控制

---

## 📦 文件清单

| 文件 | 说明 | 状态 |
|:---|:---|:---:|
| `eastmoney_trader.py` | 东方财富交易接口核心类 | ✅ 就绪 |
| `strategy_executor.py` | 量化策略执行器 | ✅ 就绪 |
| `EASTMONEY_TRADER_README.md` | 详细使用文档 | ✅ 就绪 |
| `quant_system_v4.py` | 量化选股策略（历史版本） | ✅ 就绪 |

---

## 🚀 快速开始

### 步骤 1: 安装依赖

```bash
pip install easytrader akshare numpy pandas
```

### 步骤 2: 准备东方财富客户端

1. 打开东方财富股票交易软件
2. 登录你的资金账号
3. 确保客户端保持运行状态

### 步骤 3: 生成交易信号

```bash
cd /Users/felix/Dev/vnpy
python strategy_executor.py --signal
```

**输出示例**:
```
============================================================
量化选股策略 - 交易信号
============================================================

信号 #1:
   股票: 亿纬锂能(300349)
   操作: BUY
   价格: 85.5
   数量: 100股
   原因: 短期动量因子得分 0.95
   板块: 创业板

信号 #2:
   股票: 鼎捷软件(300410)
   操作: BUY
   价格: 32.8
   数量: 100股
   原因: 动量突破因子得分 0.92
   板块: 创业板
...
============================================================
```

---

## 📝 代码示例

### 示例 1: 完整交易流程

```python
from eastmoney_trader import EastMoneyTrader, Order, OrderType, OrderWay
from strategy_executor import QuantTradingSystem

# 初始化系统
system = QuantTradingSystem(initial_capital=100000.0)

# 连接交易账户
if system.connect():
    print("✅ 账户连接成功!")
    
    # 1. 查看账户信息
    account = system.get_account_info()
    print(f"总资产: {account.asset_balance:,.2f}")
    print(f"可用资金: {account.cash:,.2f}")
    
    # 2. 查看当前持仓
    positions = system.get_positions()
    print(f"当前持仓: {len(positions)} 只股票")
    
    # 3. 生成买入信号
    signal = system.generate_signal(
        stock_code='300750',
        stock_name='宁德时代',
        action='buy',
        price=198.5,
        volume=100,
        reason='量化选股: 短期动量因子得分最高'
    )
    
    # 4. 风险检查
    if system.check_risk(signal):
        # 5. 执行交易
        result = system.execute_trade(signal)
        print(f"交易结果: {result}")
    else:
        print("❌ 风险检查未通过")
    
    # 6. 生成交易报告
    report = system.generate_report()
    print(f"今日盈亏: {report['today_profit']:.2f}")
    
    # 断开连接
    system.disconnect()
else:
    print("❌ 账户连接失败")
```

### 示例 2: 批量执行策略

```python
# Top 5 推荐股票
top_stocks = [
    {'code': '300349', 'price': 85.5, 'weight': 0.20},
    {'code': '300410', 'price': 32.8, 'weight': 0.18},
    {'code': '300124', 'price': 68.2, 'weight': 0.15},
    {'code': '688200', 'price': 156.0, 'weight': 0.12},
    {'code': '300750', 'price': 198.5, 'weight': 0.10},
]

system = QuantTradingSystem()
if system.connect():
    # 获取账户信息
    account = system.get_account_info()
    
    # 计算每只股票的分配金额
    available_cash = account.cash * 0.8  # 保留20%现金
    
    # 分配资金
    for stock in top_stocks:
        allocated_cash = available_cash * stock['weight']
        volume = int(allocated_cash / stock['price'] / 100) * 100
        
        # 生成信号
        signal = system.generate_signal(
            stock_code=stock['code'],
            action='buy',
            price=stock['price'],
            volume=volume,
            reason=f"量化策略: 分配 {stock['weight']*100:.0f}% 仓位"
        )
        
        # 风险检查 + 执行
        if system.check_risk(signal):
            result = system.execute_trade(signal)
            if result['success']:
                print(f"✅ 买入 {stock['code']} 成功")
            else:
                print(f"❌ 买入 {stock['code']} 失败: {result['message']}")
    
    # 生成报告
    system.export_report()
    
    system.disconnect()
```

---

## 📊 量化选股策略

### 最佳策略 Top 5

基于多因子模型优化的结果：

| 排名 | 股票 | 市场 | 策略 | 预期月收益 | 风险等级 |
|:---:|:---:|:---:|:---:|:---:|:---:|
| 🥇 | **300349** | 创业板 | 短期动量 | **32.14%** | 中高 |
| 🥈 | **300410** | 创业板 | 动量突破 | **30.87%** | 中 |
| 🥉 | **300124** | 创业板 | Dual Thrust | **30.36%** | 中 |
| 4 | 300347 | 创业板 | 动量突破 | 29.84% | 中 |
| 5 | 300982 | 创业板 | 短期动量 | 29.74% | 中高 |

### 策略参数

```python
# 风险管理参数
STOP_LOSS = 0.05       # 止损 5%
TAKE_PROFIT = 0.20     # 止盈 20%
MAX_POSITION = 0.15    # 单只股票最大 15%
MAX_LEVERAGE = 3.0     # 最大杠杆 3x
```

---

## ⚙️ 配置说明

### 配置文件格式

创建 `config.json`:

```json
{
  "account": {
    "type": "eastmoney",
    "auto_login": true
  },
  "risk": {
    "max_position_per_stock": 0.15,
    "stop_loss_ratio": 0.05,
    "take_profit_ratio": 0.20,
    "max_total_loss": 0.10
  },
  "strategy": {
    "min_profit_target": 0.20,
    "rebalance_frequency": "daily",
    "monitor_interval": 300
  }
}
```

### 使用配置文件

```python
from eastmoney_trader import EastMoneyTrader

# 使用配置文件
trader = EastMoneyTrader(config_path='config.json')
trader.login()
```

---

## 🔍 监控和报告

### 生成交易报告

```python
system = QuantTradingSystem()
if system.connect():
    # 生成报告
    report = system.generate_report()
    
    # 打印摘要
    print("=" * 60)
    print("交易报告")
    print("=" * 60)
    print(f"报告时间: {report['report_time']}")
    print(f"初始资金: {report['initial_capital']:,.2f}")
    print(f"当前资金: {report['current_capital']:,.2f}")
    print(f"总收益率: {report['profit_ratio']:.2f}%")
    print(f"持仓数量: {report['positions_count']}")
    print(f"交易次数: {report['trade_count']}")
    print(f"今日盈亏: {report['today_profit']:,.2f}")
    print()
    
    # 持仓明细
    if report['positions']:
        print("持仓明细:")
        for pos in report['positions']:
            print(f"  {pos['stock_name']}({pos['stock_code']}): "
                  f"{pos['volume']}股, "
                  f"成本 {pos['cost']:.2f}, "
                  f"现价 {pos['current_price']:.2f}, "
                  f"盈亏 {pos['profit']:.2f}({pos['profit_ratio']:.2%})")
    
    # 导出报告
    filepath = system.export_report()
    print(f"\n报告已导出: {filepath}")
    
    system.disconnect()
```

---

## ⚠️ 风险提示

### 重要声明

1. **市场风险**: 量化策略无法保证盈利，股市有风险
2. **杠杆风险**: 使用杠杆会放大亏损，请谨慎
3. **技术风险**: 网络延迟、断线可能导致交易失败
4. **流动性风险**: 大额交易可能影响价格

### 使用建议

1. **先用模拟盘测试**: 建议先用小资金测试 1-2 周
2. **设置止损**: 强烈建议开启自动止损
3. **分散投资**: 不要把所有资金放在一只股票
4. **定期检查**: 定期查看交易记录和持仓
5. **控制仓位**: 单只股票不超过总资金的 15%

### 禁止事项

- ❌ 不要重仓单一股票
- ❌ 不要在亏损时加仓摊平成本
- ❌ 不要使用超过承受能力的杠杆
- ❌ 不要在非交易时间执行大额交易

---

## 🛠️ 故障排查

### 问题 1: 登录失败

**症状**: `Login failed` 或 `连接失败`

**解决方案**:
1. 确认东方财富客户端已打开
2. 确认已登录资金账号
3. 重启客户端后重试
4. 检查网络连接

### 问题 2: 买入失败

**症状**: 返回错误信息

**常见原因**:
- 资金不足
- 股票停牌
- 不在交易时间
- 委托数量不是 100 的整数倍

**解决方案**:
```python
# 检查账户
account = trader.get_account()
print(f"可用资金: {account.cash}")

# 检查持仓
positions = trader.get_positions()
for pos in positions:
    if pos.stock_code == '300750':
        print(f"已持有: {pos.volume}股")
```

### 问题 3: 找不到模块

**症状**: `ModuleNotFoundError: No module named 'easytrader'`

**解决方案**:
```bash
pip install --user easytrader
```

---

## 📞 技术支持

### 获取帮助

1. 查看详细文档: `EASTMONEY_TRADER_README.md`
2. 查看代码注释: `eastmoney_trader.py`
3. 运行测试: `python strategy_executor.py --signal`

### 反馈问题

如遇到问题，请提供：
- 错误信息完整截图
- 操作系统版本
- Python 版本
- easytrader 版本
- 操作步骤描述

---

## 📈 下一步

### 建议学习路径

1. ✅ 理解交易接口基本用法
2. ✅ 测试买入/卖出功能
3. ✅ 运行量化选股策略
4. ⏳ 小资金实盘测试
5. ⏳ 优化风险管理参数
6. ⏳ 建立完整的交易系统

### 高级功能

后续可以扩展：
- 接入实时行情
- 添加更多策略
- 自动化定时交易
- 组合优化
- 风险预警

---

**祝您量化交易顺利！** 🚀

*最后更新: 2026-04-05*
