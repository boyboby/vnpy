#!/bin/bash
# 中证1000成分股全量批量预测后台运行脚本

cd /Users/felix/Dev/vnpy

LOG_FILE="logs/zz1000_full_prediction_$(date +%Y%m%d_%H%M%S).log"

echo "=========================================="
echo "启动中证1000成分股全量批量预测"
echo "开始时间: $(date '+%Y-%m-%d %H:%M:%S')"
echo "日志文件: $LOG_FILE"
echo "=========================================="

# 运行预测脚本并将输出保存到日志文件
python3 zz1000_stock_predictor.py > "$LOG_FILE" 2>&1

echo ""
echo "=========================================="
echo "预测完成"
echo "结束时间: $(date '+%Y-%m-%d %H:%M:%S')"
echo "日志文件: $LOG_FILE"
echo "=========================================="
