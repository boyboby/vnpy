# 🚀 vnpy + 东方财富 - 最快上手指南

## ⚡ 5分钟完成第一笔交易

### 你需要

1. ✅ 东方财富客户端已安装
2. ✅ 已登录资金账号
3. ✅ Python 环境（已有）

---

## 📦 第一步：安装依赖

```bash
pip install easytrader akshare numpy pandas
```

---

## 💻 第二步：运行代码

在终端执行：

```bash
cd /Users/felix/Dev/vnpy
python -c "
from eastmoney_trader import EastMoneyTrader, Order, OrderType, OrderWay

print('正在连接东方财富...')
trader = EastMoneyTrader()

if trader.login():
    print('✅ 连接成功!')
    
    # 显示账户信息
    account = trader.get_account()
    print(f'总资产: {account.asset_balance:,.2f}')
    print(f'可用资金: {account.cash:,.2f}')
    
    # 买入示例
    print('\n正在下单买入宁德时代...')
    order = Order('300750', '宁德时代', 200.0, 100, OrderType.BUY, OrderWay.LIMIT)
    result = trader.buy(order)
    
    if result['success']:
        print('✅ 买入成功!')
        print(f'委托编号: {result.get(\"order_id\", \"\")}')
    else:
        print(f'❌ 买入失败: {result[\"message\"]}')
    
    # 显示持仓
    print('\n当前持仓:')
    positions = trader.get_positions()
    for pos in positions[:5]:
        print(f'  {pos.stock_name}: {pos.volume}股, 盈亏{pos.profit:.2f}')
    
    trader.logout()
else:
    print('❌ 连接失败，请检查客户端是否打开')
"
```

---

## 📊 如果成功，你会看到

```
正在连接东方财富...
✅ 连接成功!
总资产: 100,000.00
可用资金: 95,000.00

正在下单买入宁德时代...
✅ 买入成功!
委托编号: 12345

当前持仓:
宁德时代: 100股, 盈亏0.00
```

---

## 🔧 常用交易命令

### 买入

```python
from eastmoney_trader import EastMoneyTrader, Order, OrderType, OrderWay

trader = EastMoneyTrader()
trader.login()

# 买入 100 股宁德时代，价格 200 元
order = Order('300750', '宁德时代', 200.0, 100, OrderType.BUY, OrderWay.LIMIT)
result = trader.buy(order)

print('买入结果:', result)
trader.logout()
```

### 卖出

```python
# 卖出全部持仓
order = Order('300750', '宁德时代', 210.0, 100, OrderType.SELL, OrderWay.LIMIT)
result = trader.sell(order)

print('卖出结果:', result)
```

### 市价买入

```python
# 市价单（以最快成交价格）
order = Order('300750', '宁德时代', 0, 100, OrderType.BUY, OrderWay.MARKET)
result = trader.buy(order)
```

---

## 🛡️ 安全提示

### ⚠️ 重要

1. **程序只是遥控器**
   - ❌ 不需要提供密码
   - ✅ 只是控制已登录的客户端

2. **风险控制**
   - ✅ 设置止损
   - ✅ 不要满仓
   - ✅ 保留现金

3. **先测试**
   - ✅ 先用小资金
   - ✅ 验证后再加仓

---

## 🎯 推荐流程

```
新手推荐顺序：

1️⃣ 今天：用东方财富完成第一笔交易
   └─ 简单、快速、有界面

2️⃣ 本周：学习量化选股
   └─ python quant_system_v4.py
   └─ 查看 best_strategy_v4.json

3️⃣ 下周：开始回测
   └─ 使用 vnpy 回测模块
   └─ 验证策略有效性

4️⃣ 下月：开始实盘
   └─ 小资金开始
   └─ 逐步增加
```

---

## 📞 帮助

### 连接失败？

```bash
# 检查客户端
1. 东方财富客户端是否打开？
2. 是否已登录资金账号？
3. 网络是否正常？
```

### 买入失败？

```bash
# 常见原因
- 资金不足
- 股票停牌
- 不在交易时间
- 涨跌停限制
```

---

## 📚 相关文档

| 文档 | 内容 |
|:---|:---|
| `QUICK_START_GUIDE.md` | 快速开始指南 |
| `PROJECT_SUMMARY.md` | 项目总结 |
| `VNPY_FIRST_TRADE.md` | vnpy详细指南 |
| `production_trading_system.py` | 实盘交易系统 |

---

**现在开始你的量化交易之旅！** 🚀

**有问题随时问我！**
