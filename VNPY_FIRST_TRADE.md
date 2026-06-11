# vnpy 完成第一笔交易 - 完整指南

## 📅 日期：2026-04-12

## 🎯 概述

vnpy（VeighNa）是一套功能强大的开源量化交易框架，**当前项目**包含：
- ✅ vnpy 核心框架
- ✅ 我们开发的量化选股策略（quant_system_v4.py）
- ✅ 东方财富交易接口（eastmoney_trader.py）
- ✅ 实盘交易系统（production_trading_system.py）

---

## 🛤️ 两条交易路径

### 路径一：东方财富（你已有账号）⭐ 推荐

```
优点：
✅ 操作简单
✅ 你已有账号
✅ 界面熟悉
✅ ETF免佣金

缺点：
❌ 需要安装 easytrader
❌ Windows/Mac 客户端
❌ 不支持期货
```

**对应文件**：`eastmoney_trader.py` 和 `production_trading_system.py`

---

### 路径二：vnpy 原生（更强大）

```
优点：
✅ 功能更全面
✅ 支持期货、期权、股票
✅ 回测+实盘一体化
✅ 社区活跃

缺点：
❌ 需要注册 SimNow 仿真账号
❌ 配置复杂
❌ 需要安装多个接口
```

**对应文件**：`examples/` 目录下的示例

---

## 🎯 路径一：东方财富交易（5分钟完成）

### 步骤 1：安装依赖

```bash
pip install easytrader akshare numpy pandas
```

### 步骤 2：打开东方财富客户端并登录

```
1. 打开东方财富股票交易软件
2. 输入账号密码登录
3. 确保客户端保持运行
```

### 步骤 3：运行代码

```python
from eastmoney_trader import EastMoneyTrader, Order, OrderType, OrderWay

# 1. 创建交易对象
trader = EastMoneyTrader()

# 2. 连接客户端（程序只是控制已登录的客户端）
if trader.login():
    print("✅ 连接成功!")
    
    # 3. 查看账户
    account = trader.get_account()
    print(f"总资产: {account.asset_balance:,.2f}")
    print(f"可用资金: {account.cash:,.2f}")
    
    # 4. 买入示例
    order = Order(
        stock_code='300750',    # 宁德时代
        stock_name='宁德时代',
        price=200.0,           # 限价200元
        volume=100,             # 100股
        order_type=OrderType.BUY,
        order_way=OrderWay.LIMIT
    )
    
    result = trader.buy(order)
    print(f"买入结果: {result}")
    
    # 5. 查看持仓
    positions = trader.get_positions()
    for pos in positions:
        print(f"{pos.stock_name}: {pos.volume}股")
    
    # 6. 登出
    trader.logout()
```

### 完整脚本

```bash
cd /Users/felix/Dev/vnpy
python -c "
from eastmoney_trader import EastMoneyTrader, Order, OrderType, OrderWay

trader = EastMoneyTrader()
if trader.login():
    # 买入宁德时代
    order = Order('300750', '宁德时代', 200.0, 100, OrderType.BUY, OrderWay.LIMIT)
    result = trader.buy(order)
    print('买入成功!' if result['success'] else f'失败: {result[\"message\"]}')
    trader.logout()
else:
    print('连接失败，请检查客户端')
"
```

---

## 🎯 路径二：vnpy 原生交易

### 步骤 1：注册 SimNow 仿真账号

```
1. 访问 http://www.simnow.com.cn/
2. 点击"立即注册"
3. 填写信息：
   - 用户名：你的用户名
   - 手机号：你的手机号
   - 密码：设置密码
4. 注册成功后，登录获取：
   - 账号（7位数字）
   - 密码
   - 经纪商代码
   - 交易服务器地址
   - 行情服务器地址
```

### 步骤 2：安装 vnpy 和 CTP 接口

```bash
# 安装 vnpy 核心
pip install vnpy

# 安装 CTP 接口（期货）
pip install vnpy_ctp

# 安装证券接口（股票）
pip install vnpy_tora    # 华鑫奇点
# 或
pip install vnpy_xtp     # 中泰XTP
```

### 步骤 3：配置连接信息

编辑 `examples/no_ui/run.py`，填入你的 SimNow 信息：

```python
ctp_setting = {
    "用户名": "你的SimNow账号",
    "密码": "你的SimNow密码",
    "经纪商代码": "9999",  # SimNow 经纪商代码
    "交易服务器": "tcp://218.202.237.33:10202",
    "行情服务器": "tcp://218.202.237.34:10211",
    "产品名称": "simnow_client",
    "授权编码": "0",
    "产品信息": ""
}
```

### 步骤 4：运行示例

```bash
# 运行图形界面版本
cd /Users/felix/Dev/vnpy
python examples/veighna_trader/run.py

# 或运行命令行版本（无界面）
python examples/no_ui/run.py
```

### 步骤 5：界面操作

```
┌─────────────────────────────────────────┐
│ VeighNa Trader                         │
├─────────────────────────────────────────┤
│                                         │
│ [连接]  →  选择 CTP/XTP 接口            │
│         →  填入账号密码                 │
│         →  点击连接                     │
│                                         │
│ [账号]  →  查看持仓、资金               │
│         →  查看委托、成交               │
│                                         │
│ [交易]  →  选择合约                     │
│         →  填写价格数量                 │
│         →  点击买入/卖出                │
│                                         │
└─────────────────────────────────────────┘
```

---

## 📊 vnpy 支持的交易接口

### 股票接口

| 接口 | 说明 | 安装命令 | 适用 |
|:---|:---|:---|:---|
| **vnpy_tora** | 华鑫奇点 | `pip install vnpy_tora` | A股 |
| **vnpy_xtp** | 中泰XTP | `pip install vnpy_xtp` | A股 |
| **vnpy_emt** | 东方财富EMT | `pip install vnpy_emt` | A股 |

### 期货接口

| 接口 | 说明 | 安装命令 |
|:---|:---|:---|
| **vnpy_ctp** | CTP（推荐） | `pip install vnpy_ctp` |
| **vnpy_mini** | CTP Mini | `pip install vnpy_mini` |
| **vnpy_femas** | 飞马 | `pip install vnpy_femas` |

---

## 🔧 vnpy 基本概念

### 1. Gateway（交易接口）

```python
# 添加接口
main_engine.add_gateway(CtpGateway)      # CTP
main_engine.add_gateway(ToraStockGateway) # 华鑫奇点
```

### 2. App（应用模块）

```python
# CTA策略模块
main_engine.add_app(CtaStrategyApp)

# 回测模块
main_engine.add_app(CtaBacktesterApp)

# 数据管理
main_engine.add_app(DataManagerApp)
```

### 3. 核心对象

```python
# Tick行情
tick = engine.get_tick("IF2506.CFFEX")

# Contract合约信息
contract = engine.get_contract("300750.SZ")

# Account账户信息
account = engine.get_account()

# Position持仓信息
position = engine.get_position("IF2506.CFFEX")
```

---

## 📝 vnpy 脚本策略示例

创建文件 `my_first_trade.py`：

```python
"""
vnpy 第一笔交易脚本
"""
from time import sleep
from vnpy_scripttrader import ScriptEngine


def run(engine: ScriptEngine):
    """
    脚本策略主函数
    """
    # 1. 订阅行情
    vt_symbols = ["300750.SZ"]  # 宁德时代
    engine.subscribe(vt_symbols)
    print(f"已订阅: {vt_symbols}")
    
    # 2. 获取合约信息
    for vt_symbol in vt_symbols:
        contract = engine.get_contract(vt_symbol)
        print(f"合约信息: {contract.name} {contract.gateway_name}")
    
    # 3. 等待行情
    sleep(2)
    
    # 4. 获取行情
    for vt_symbol in vt_symbols:
        tick = engine.get_tick(vt_symbol)
        if tick:
            print(f"最新价: {tick.last_price}")
            print(f"买一: {tick.bid_price_1}")
            print(f"卖一: {tick.ask_price_1}")
    
    # 5. 买入
    print("\n正在下单...")
    vt_orderid = engine.buy(
        vt_symbol="300750.SZ",
        price=200.0,
        volume=100
    )
    print(f"委托单号: {vt_orderid}")
    
    # 6. 等待成交
    sleep(5)
    
    # 7. 检查持仓
    position = engine.get_position("300750.SZ")
    if position:
        print(f"持仓: {position.volume}股")
        print(f"成本: {position.avg_price}")
    
    # 8. 卖出
    print("\n卖出...")
    engine.sell(
        vt_symbol="300750.SZ",
        price=210.0,
        volume=100
    )
    
    print("\n✅ 交易完成!")
```

---

## ⚙️ vnpy GUI 启动配置

创建 `run_trading.py`：

```python
from vnpy.event import EventEngine
from vnpy.trader.engine import MainEngine
from vnpy.trader.ui import MainWindow, create_qapp

# 导入接口
from vnpy_ctp import CtpGateway
from vnpy_tora import ToraStockGateway

# 导入应用
from vnpy_ctastrategy import CtaStrategyApp
from vnpy_ctabacktester import CtaBacktesterApp
from vnpy_datamanager import DataManagerApp
from vnpy_riskmanager import RiskManagerApp


def main():
    qapp = create_qapp()
    
    event_engine = EventEngine()
    main_engine = MainEngine(event_engine)
    
    # 添加交易接口
    main_engine.add_gateway(CtpGateway)         # CTP（期货）
    main_engine.add_gateway(ToraStockGateway)   # 华鑫奇点（股票）
    
    # 添加应用模块
    main_engine.add_app(CtaStrategyApp)        # CTA策略
    main_engine.add_app(CtaBacktesterApp)      # 回测
    main_engine.add_app(DataManagerApp)        # 数据管理
    main_engine.add_app(RiskManagerApp)        # 风险管理
    
    # 启动GUI
    main_window = MainWindow(main_engine, event_engine)
    main_window.showMaximized()
    
    qapp.exec()


if __name__ == "__main__":
    main()
```

运行：

```bash
python run_trading.py
```

---

## 🎯 vnpy 第一笔交易操作步骤

### 图形界面操作

```
1. 启动程序
   └─ python run_trading.py

2. 连接接口
   └─ 点击菜单栏 "系统" → "连接CTP/XTP"
   └─ 输入账号密码
   └─ 点击"连接"

3. 查看账户
   └─ 点击菜单栏 "账号"
   └─ 查看资金、持仓

4. 下单交易
   └─ 选择合约（双击行情窗口）
   └─ 选择"买入"或"卖出"
   └─ 填写价格（如 200.0）
   └─ 填写数量（如 1 手 = 100股）
   └─ 点击"委托"

5. 查看成交
   └─ 点击菜单栏 "成交"
   └─ 确认成交状态

6. 查看持仓
   └─ 点击菜单栏 "持仓"
   └─ 确认持仓变化
```

---

## 🆚 对比：东方财富 vs vnpy

| 特性 | 东方财富 + easytrader | vnpy 原生 |
|:---|:---:|:---:|
| **易用性** | ⭐⭐⭐⭐⭐ | ⭐⭐⭐ |
| **功能** | ⭐⭐⭐ | ⭐⭐⭐⭐⭐ |
| **股票** | ✅ | ✅ |
| **期货** | ❌ | ✅ |
| **期权** | ❌ | ✅ |
| **回测** | ❌ | ✅ |
| **实盘** | ✅ | ✅ |
| **社区** | 一般 | 活跃 |
| **文档** | 中文 | 中文 |

---

## ⚠️ 重要提醒

### 风险提示

1. **先仿真后实盘**
   - ✅ 先用 SimNow 仿真账号测试
   - ✅ 验证策略有效后再用真实资金

2. **小资金起步**
   - ✅ 初期用 1-2 万资金
   - ✅ 验证后再逐步增加

3. **严格止损**
   - ✅ 设置止损规则
   - ✅ 不要扛单

### 账号安全

1. **不要泄露密码**
   - ❌ 不要把密码写在代码里
   - ✅ 使用配置文件或环境变量

2. **注意账号状态**
   - ✅ SimNow 仿真账号有时效
   - ✅ 真实账号注意资金安全

---

## 📦 你的项目当前状态

### 已创建的文件

| 文件 | 用途 | 推荐度 |
|:---|:---|:---:|
| `eastmoney_trader.py` | 东方财富交易 | ⭐⭐⭐⭐⭐ |
| `production_trading_system.py` | 实盘交易系统 | ⭐⭐⭐⭐⭐ |
| `quant_system_v4.py` | 量化选股策略 | ⭐⭐⭐⭐ |

### 下一步建议

```
选项 A：快速开始（推荐新手）
  └─ 使用东方财富 + easytrader
  └─ 已有账号，立即可用
  └─ 参考 QUICK_START_GUIDE.md

选项 B：全面学习（推荐进阶）
  └─ 注册 SimNow 仿真账号
  └─ 学习 vnpy 框架
  └─ 体验完整量化流程
```

---

## ✅ 总结

### 5分钟完成第一笔交易

```
1. 打开东方财富客户端并登录 ✅
2. 安装依赖: pip install easytrader ✅
3. 运行代码 ✅
4. 完成交易 ✅
```

### 30分钟完成 vnpy 配置

```
1. 注册 SimNow 账号 ✅
2. 安装 vnpy: pip install vnpy ✅
3. 安装接口: pip install vnpy_ctp ✅
4. 配置连接信息 ✅
5. 运行示例 ✅
6. 完成交易 ✅
```

---

**选择适合你的路径，开始你的量化交易之旅！** 🚀

---

**作者**: Quant Engineer  
**日期**: 2026-04-12  
**版本**: 1.0
