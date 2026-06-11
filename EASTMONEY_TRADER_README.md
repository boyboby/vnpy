# 东方财富自动交易接口使用指南

## 功能概览

本系统已对接东方财富交易接口，实现：
- ✅ 账户登录/登出
- ✅ 账户信息查询（持仓、资金）
- ✅ 买卖下单（市价/限价）
- ✅ 撤单操作
- ✅ 成交查询
- ✅ 量化策略信号自动执行
- ✅ 风险管理和止损止盈

## 安装依赖

```bash
pip install easytrader akshare numpy pandas
```

**注意**: easytrader 需要在 Windows 或 Mac 上配合东方财富客户端使用。

## 文件说明

| 文件 | 说明 |
|:---|:---|
| `eastmoney_trader.py` | 东方财富交易接口核心类 |
| `strategy_executor.py` | 量化策略执行器 |
| `quant_system_v4.py` | 量化选股策略（之前创建的） |

## 快速开始

### 1. 连接交易账户

```python
from eastmoney_trader import EastMoneyTrader

# 初始化
trader = EastMoneyTrader()

# 连接 (需要东方财富客户端已登录)
if trader.login():
    print("登录成功!")
    
    # 查询账户
    account = trader.get_account()
    print(f"总资产: {account.asset_balance}")
    print(f"可用资金: {account.cash}")
    
    # 查询持仓
    positions = trader.get_positions()
    for pos in positions:
        print(pos)
    
    # 登出
    trader.logout()
```

### 2. 买入股票

```python
from eastmoney_trader import Order, OrderType, OrderWay

# 创建订单
order = Order(
    stock_code='300750',      # 股票代码
    stock_name='宁德时代',     # 股票名称
    price=200.0,              # 委托价格 (市价为0)
    volume=100,               # 数量 (100的整数倍)
    order_type=OrderType.BUY, # 买入
    order_way=OrderWay.LIMIT   # 限价委托
)

# 执行买入
result = trader.buy(order)
print(result)
```

### 3. 卖出股票

```python
# 卖出
order = Order(
    stock_code='300750',
    stock_name='宁德时代',
    price=210.0,
    volume=100,
    order_type=OrderType.SELL,
    order_way=OrderWay.LIMIT
)

result = trader.sell(order)
print(result)
```

### 4. 撤单

```python
# 撤所有单
result = trader.cancel_order()

# 撤指定单
result = trader.cancel_order(order_id='合同编号')
```

### 5. 量化策略执行

```python
from strategy_executor import QuantTradingSystem

# 初始化系统
system = QuantTradingSystem(initial_capital=100000.0)

# 连接账户
if system.connect():
    # 生成交易信号
    signal = system.generate_signal(
        stock_code='300750',
        action='buy',
        reason='量化选股策略: 短期动量因子得分最高',
        price=200.0,
        volume=100
    )
    
    # 风险检查
    if system.check_risk(signal):
        # 执行交易
        result = system.execute_trade(signal)
        print(result)
    
    # 生成报告
    report = system.generate_report()
    print(report)
    
    # 断开连接
    system.disconnect()
```

## 量化选股策略

### Top 10 推荐股票

基于之前优化的多因子模型：

| 排名 | 股票 | 市场 | 策略 | 预期月收益 |
|:---:|:---:|:---:|:---:|:---:|
| 🥇 | 300349 | 创业板 | 短期动量 | 32.14% |
| 🥈 | 300410 | 创业板 | 动量突破 | 30.87% |
| 🥉 | 300124 | 创业板 | Dual Thrust | 30.36% |
| 4 | 300347 | 创业板 | 动量突破 | 29.84% |
| 5 | 300982 | 创业板 | 短期动量 | 29.74% |
| 6 | 688200 | 科创板 | 动量突破 | 26.41% |
| 7 | 300253 | 创业板 | 动量突破 | 28.35% |
| 8 | 300496 | 创业板 | 短期动量 | 26.80% |
| 9 | 688041 | 科创板 | 短期动量 | 25.34% |
| 10 | 300236 | 创业板 | Dual Thrust | 24.31% |

## 风险管理

系统内置以下风险管理机制：

| 参数 | 默认值 | 说明 |
|:---|:---:|:---|
| `max_position_per_stock` | 15% | 单只股票最大仓位 |
| `stop_loss_ratio` | 5% | 止损线 |
| `take_profit_ratio` | 20% | 止盈线 |
| `max_total_loss` | 10% | 总资金最大亏损 |

## 自动交易示例

### 定时执行策略

```python
import schedule
import time

def daily_trading():
    system = QuantTradingSystem()
    
    if system.connect():
        # 1. 获取最新选股信号
        signals = get_latest_signals()  # 你的选股函数
        
        # 2. 执行交易
        for signal in signals:
            if system.check_risk(signal):
                system.execute_trade(signal)
        
        # 3. 检查持仓风险
        system.monitor_and_trade()
        
        # 4. 生成报告
        system.generate_report()
        
        system.disconnect()

# 每天开盘前运行
schedule.every().day.at("09:25").do(daily_trading)

while True:
    schedule.run_pending()
    time.sleep(60)
```

### 实时监控

```python
def real_time_monitor():
    system = QuantTradingSystem()
    
    if system.connect():
        while True:
            # 检查持仓
            positions = system.get_positions()
            
            for pos in positions:
                # 获取最新价格
                price = get_realtime_price(pos.stock_code)
                
                # 止损检查
                profit_ratio = (price - pos.cost) / pos.cost
                if profit_ratio < -0.05:
                    system.execute_trade({
                        'action': 'sell',
                        'stock_code': pos.stock_code,
                        'volume': pos.available_volume,
                        'reason': '止损'
                    })
                
                # 止盈检查
                elif profit_ratio > 0.20:
                    # 部分止盈
                    system.execute_trade({
                        'action': 'sell',
                        'stock_code': pos.stock_code,
                        'volume': pos.available_volume // 2,
                        'reason': '止盈'
                    })
            
            time.sleep(300)  # 每5分钟检查一次

# 在交易时间运行
if __name__ == "__main__":
    real_time_monitor()
```

## 注意事项

### ⚠️ 风险提示

1. **杠杆风险**: 使用杠杆会放大亏损
2. **流动性风险**: 大额交易可能影响价格
3. **系统性风险**: 市场整体下跌无法避免
4. **技术风险**: 网络延迟、断线等

### 📋 使用前提

1. 已安装东方财富客户端
2. 已登录资金账号
3. 客户端交易时间正常运行
4. 网络连接稳定

### 🛡️ 安全建议

1. 不要将交易密码硬编码在代码中
2. 使用配置文件存储敏感信息
3. 开启客户端的资金密码
4. 定期检查交易记录

## 常见问题

### Q: 登录失败怎么办？

**A**: 请检查：
1. 东方财富客户端是否打开
2. 是否已登录资金账号
3. 网络是否正常
4. easytrader 版本是否正确

### Q: 买入失败的原因？

**A**: 常见原因：
1. 资金不足
2. 股票停牌
3. 不在交易时间
4. 委托数量不符合规则（100股整数倍）

### Q: 如何获取实时行情？

**A**: 使用 AkShare 获取实时数据：

```python
import akshare as ak

# 获取实时价格
df = ak.stock_zh_a_spot_em()
print(df[df['代码'] == '300750'])
```

## 版本历史

- v1.0 (2026-04-05): 初始版本，支持买卖下单、持仓查询、风险控制

## 联系方式

如有问题，请在项目 Issue 中反馈。
