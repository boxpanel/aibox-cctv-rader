#!/usr/bin/env bash
# CCTV Radar 删除程序
# 停止服务并删除：虚拟环境、端口配置、启动日志、运行时缓存
# 注意：models/ 模型、certs/ 证书、uploads/ 上传数据会保留
set -e
# readlink -f 解析软链接真实路径，保证通过全局命令 cctv-radar-uninstall 执行时 SCRIPT_DIR 指向仓库目录
SCRIPT_DIR="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"

echo "=========================================="
echo " CCTV Radar 删除程序"
echo "=========================================="
echo "将删除以下内容："
echo "  - 服务进程（如正在运行）"
echo "  - 开机自启服务 cctv-radar.service 与全局命令"
echo "  - venv 虚拟环境"
echo "  - .cctv_port 端口配置"
echo "  - cctv-radar-start.log 启动日志"
echo "  - 运行时缓存（__pycache__）"
echo "  （保留 models/ 模型、certs/ 证书、uploads/ 上传数据）"
echo "=========================================="

ANS=""
if [ -t 0 ]; then
  read -r -p "确定继续删除？[y/N] " ANS || true
else
  read -r -p "确定继续删除？[y/N] " ANS < /dev/tty 2>/dev/null || true
fi
case "$ANS" in
  y|Y|yes|YES) ;;
  *) echo "已取消删除。"; exit 0 ;;
esac

echo "[1/3] 停止服务…"
bash "$SCRIPT_DIR/stop.sh" || true
sleep 1

# 移除开机自启服务（如已注册）
UNINSTALL_SUDO=""
if [ "$(id -u)" -ne 0 ] && command -v sudo &>/dev/null; then UNINSTALL_SUDO="sudo"; fi
if [ -f "/etc/systemd/system/cctv-radar.service" ]; then
  echo "  - 移除开机自启服务 cctv-radar …"
  $UNINSTALL_SUDO systemctl stop cctv-radar 2>/dev/null || true
  $UNINSTALL_SUDO systemctl disable cctv-radar 2>/dev/null || true
  $UNINSTALL_SUDO rm -f /etc/systemd/system/cctv-radar.service
  $UNINSTALL_SUDO systemctl daemon-reload 2>/dev/null || true
fi
# 移除全局启动命令软链接
$UNINSTALL_SUDO rm -f /usr/local/bin/cctv-radar /usr/local/bin/cctv-radar-stop /usr/local/bin/cctv-radar-uninstall 2>/dev/null || true

echo "[2/3] 删除程序文件…"
rm -rf "$SCRIPT_DIR/venv"
rm -f "$SCRIPT_DIR/.cctv_port" "$SCRIPT_DIR/cctv-radar-start.log"
find "$SCRIPT_DIR" -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true

echo "[3/3] 清理完成。"
echo ""
echo " 仓库代码目录保留在：$SCRIPT_DIR"
echo " 如需彻底删除整个程序目录，请执行："
echo "   cd ~ && rm -rf '$SCRIPT_DIR'"
