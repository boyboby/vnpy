#!/usr/bin/env bash
# Deploy the stock-prediction API to a remote server.
#
# Usage (key file, recommended — Tencent Cloud Ubuntu instance logs in as `ubuntu`):
#   KEY=~/Downloads/Hermes.pem ./deploy.sh ubuntu@111.231.20.251
# Or with password:
#   SSHPASS='密码' ./deploy.sh root@111.231.20.251
# Or with the local default key already authorized on the server:
#   ./deploy.sh ubuntu@111.231.20.251 --key
#
# Transfers only code + the active models (NOT the multi-GB cache, which the
# server rebuilds on demand), installs deps into a venv, runs as a systemd service.
set -euo pipefail

TARGET="${1:?用法: KEY=私钥路径 ./deploy.sh ubuntu@IP   (或 SSHPASS=密码 ./deploy.sh root@IP)}"
REMOTE_DIR="/opt/stock-predict"
PORT="${PORT:-8000}"
API_KEY="$(cat "$(dirname "$0")/.api_key" 2>/dev/null || true)"

# Non-root users need sudo for /opt, apt, and systemd.
if [[ "${TARGET%%@*}" == "root" ]]; then SUDO=""; else SUDO="sudo"; fi

OPTS="-o StrictHostKeyChecking=accept-new"
if [[ -n "${KEY:-}" ]]; then
  SSH="ssh $OPTS -i $KEY"
  RSYNC_E="ssh $OPTS -i $KEY"
elif [[ "${2:-}" == "--key" ]]; then
  SSH="ssh $OPTS"
  RSYNC_E="ssh $OPTS"
else
  : "${SSHPASS:?请通过 KEY=私钥路径 或 SSHPASS=密码 提供凭据}"
  SSH="sshpass -e ssh $OPTS"
  RSYNC_E="sshpass -e ssh $OPTS"
fi

echo "==> [1/5] 创建远程目录 $REMOTE_DIR（归当前用户所有）"
$SSH "$TARGET" "$SUDO mkdir -p $REMOTE_DIR/models_v14 $REMOTE_DIR/cache/bse $REMOTE_DIR/output $REMOTE_DIR/logs && $SUDO chown -R \$(whoami) $REMOTE_DIR"

echo "==> [2/5] 传输代码与活跃模型（排除缓存/备份）"
rsync -az -e "$RSYNC_E" \
  api_server.py predict_app.py multi_horizon_predict.py update_pool_data.py \
  update_hbm_data.py sentiment_overlay.py \
  sentiment_scores.json full_stock_pool.txt stock_pool_names.json holdings.txt \
  requirements-api.txt \
  "$TARGET:$REMOTE_DIR/"
rsync -az -e "$RSYNC_E" \
  --include='xgb_5d.joblib' --include='xgb_10d.joblib' --include='xgb_20d.joblib' \
  --include='lgb_5d.joblib' --include='lgb_10d.joblib' --include='lgb_20d.joblib' \
  --include='scaler_5d.joblib' --include='scaler_10d.joblib' --include='scaler_20d.joblib' \
  --include='dir_*.joblib' --include='feature_cols_multi_horizon.joblib' \
  --include='meta_multi_horizon.json' --include='meta_direction.json' \
  --exclude='*' \
  models_v14/ "$TARGET:$REMOTE_DIR/models_v14/"

echo "==> [3/5] 安装系统依赖与 Python 虚拟环境"
$SSH "$TARGET" "$SUDO bash -s" <<REMOTE
set -e
cd $REMOTE_DIR
if command -v apt-get >/dev/null; then
  apt-get update -qq && apt-get install -y -qq python3 python3-venv python3-pip libgomp1 >/dev/null
elif command -v yum >/dev/null; then
  yum install -y -q python3 python3-pip libgomp >/dev/null
fi
python3 -m venv venv
./venv/bin/pip install -q --upgrade pip
./venv/bin/pip install -q -r requirements-api.txt
REMOTE

echo "==> [4/5] 安装 systemd 服务"
$SSH "$TARGET" "$SUDO tee /etc/systemd/system/stock-predict.service >/dev/null" <<UNIT
[Unit]
Description=Stock Prediction API
After=network.target

[Service]
Type=simple
WorkingDirectory=$REMOTE_DIR
Environment=NO_PROXY=*
Environment=API_KEY=$API_KEY
ExecStart=$REMOTE_DIR/venv/bin/uvicorn api_server:app --host 0.0.0.0 --port $PORT
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
UNIT

echo "==> [5/5] 启动/重启服务（restart 确保加载新代码与配置）"
$SSH "$TARGET" "$SUDO systemctl daemon-reload && $SUDO systemctl enable stock-predict && $SUDO systemctl restart stock-predict && sleep 5 && $SUDO systemctl --no-pager status stock-predict | head -6 && echo '--- health ---' && curl -s http://127.0.0.1:$PORT/health"

echo ""
echo "✅ 部署完成。接口（预测接口需带请求头 X-API-Key）："
HOST="${TARGET#*@}"
echo "   curl http://$HOST:$PORT/health"
echo "   curl -H 'X-API-Key: $API_KEY' 'http://$HOST:$PORT/predict/stock?q=300475'"
echo "   curl -H 'X-API-Key: $API_KEY' 'http://$HOST:$PORT/predict/concept?name=高带宽内存'"
echo "   交互文档： http://$HOST:$PORT/docs"
echo "🔑 API Key: $API_KEY"
echo "⚠️  记得在云控制台安全组放行 $PORT 端口。"
