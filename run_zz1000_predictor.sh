#!/bin/bash
# 中证1000成分股批量预测后台运行脚本

cd /Users/felix/Dev/vnpy

echo "=========================================="
echo "启动中证1000成分股批量预测"
echo "开始时间: $(date '+%Y-%m-%d %H:%M:%S')"
echo "=========================================="

# 运行预测脚本并将输出保存到日志文件
nohup python3 zz1000_stock_predictor.py > logs/zz1000_prediction_$(date +%Y%m%d_%H%M%S).log 2>&1 &

PID=$!
echo "预测进程已启动，PID: $PID"
echo $PID > /tmp/zz1000_predictor.pid
echo ""
echo "查看日志: tail -f logs/zz1000_prediction_*.log"
echo "停止进程: kill $PID"
