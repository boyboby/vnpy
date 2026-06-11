#!/bin/bash
# 批量预测1000只基金的后台运行脚本

cd /Users/felix/Dev/vnpy

echo "=========================================="
echo "🚀 启动1000只基金批量预测"
echo "⏰ 开始时间: $(date '+%Y-%m-%d %H:%M:%S')"
echo "=========================================="

# 运行预测并记录日志
nohup python batch_fund_prediction.py > batch_1000_output.log 2>&1 &
PID=$!

echo "📊 进程ID: $PID"
echo "📝 日志文件: batch_1000_output.log"
echo ""
echo "查看进度: tail -f batch_1000_output.log"
echo "停止进程: kill $PID"
echo ""

# 保存PID到文件
echo $PID > batch_1000.pid

echo "✅ 批量预测已在后台启动"
