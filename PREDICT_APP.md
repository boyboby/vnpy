# 股票预测小程序 (predict_app.py)

复用生产多周期收益模型 + 方向分类器,提供两个功能。

## 用法

```bash
# 交互式菜单
python3 predict_app.py

# 功能1：按概念预测（预测该概念全部成分股）
python3 predict_app.py concept 高带宽内存
python3 predict_app.py concept 人工智能

# 功能2：按股票预测（名称或代码均可）
python3 predict_app.py stock 300475
python3 predict_app.py stock 香农芯创
python3 predict_app.py stock 比亚迪

# 指定数据截止日（默认今天）
python3 predict_app.py concept 存储芯片 --end-date 20260612
```

## 说明

- **概念解析**：东方财富 suggest 接口（关键词→板块代码 BKxxxx），再拉成分股。
- **股票解析**：纯数字按代码处理；中文按名称经腾讯 smartbox 解析，多义时列出候选让你用代码指定。
- **数据（每次预测前强制更新到最新交易日）**：自动探测最新交易日（上证指数行情），每次预测前都重新拉取该日数据（东方财富，失败自动回退新浪），并核对每只股票是否到达最新日，未到则告警。可用 `--end-date YYYYMMDD` 手动指定历史日期回测。概念成分股经东财行情镜像（push2delay）容错获取。
- **模型覆盖**：训练于创业板+科创板+北交所。概念里的主板成分股会被跳过并提示；单只主板股可预测但标注为「外推，仅供参考」。
- **读数口径**：百分比为**相对当日全池均值的超额收益预期**（非绝对涨幅）；`P`=跑赢大盘概率，`✓3H`=5/10/20 日方向一致。方向可信度：高置信看跌 CV 精确率约 70%，看涨约 57%。
- **输出**：结果同时保存到 `output/app_concept_*.json` 或 `output/app_stock_*.json`。

## 如需真正的微信小程序前端

本程序可直接作为后端：在 `run_concept` / `run_stock` 外包一层 HTTP API（FastAPI），微信小程序前端调用即可。需要时可继续扩展。
