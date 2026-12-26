#!/usr/bin/env bash
# CCTV Radar 停止服务
set -e
# readlink -f 解析软链接真实路径，保证通过全局命令 cctv-radar-stop 执行时 SCRIPT_DIR 指向仓库目录
SCRIPT_DIR="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"

PIDS="$(pgrep -f 'python.* -m app\.main' || true)"
if [ -n "$PIDS" ]; then
  echo "正在停止 CCTV Radar 服务（PID: $(echo "$PIDS" | tr '\n' ' ')）…"
  # shellcheck disable=SC2086
  kill $PIDS 2>/dev/null || true
  sleep 1
  PIDS_LEFT="$(pgrep -f 'python.* -m app\.main' || true)"
  if [ -n "$PIDS_LEFT" ]; then
    # shellcheck disable=SC2086
    kill -9 $PIDS_LEFT 2>/dev/null || true
  fi
  echo "服务已停止。"
else
  echo "CCTV Radar 服务未在运行。"
fi
