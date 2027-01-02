#!/usr/bin/env bash
# CCTV Radar 客户端启动脚本（Linux）
# 用法：
#   ./start.sh                 使用 .cctv_port 中设定的 Web 页面端口（默认 8443）
#   ./start.sh --port 9000     临时指定 Web 页面端口
#   PORT=9000 ./start.sh       通过环境变量临时指定端口
#
# 端口说明：Web 页面端口按 HTTPS 监听（手机浏览器调用摄像头必须 HTTPS），
# 并自动额外开一个 HTTP 兼容入口（默认 8001，可用 CCTV_HTTP_COMPAT_PORT 修改），
# 方便桌面浏览器免证书警告访问。
set -e
# readlink -f 解析软链接真实路径，保证通过全局命令 cctv-radar 执行时 SCRIPT_DIR 指向仓库目录
SCRIPT_DIR="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
cd "$SCRIPT_DIR"

# ---------- 解析参数 ----------
ARG_PORT=""
while [ "$#" -gt 0 ]; do
  case "$1" in
    --port)
      if [ -z "${2:-}" ]; then echo "[错误] --port 需要指定端口号"; exit 1; fi
      ARG_PORT="$2"; shift 2 ;;
    --port=*)
      ARG_PORT="${1#*=}"; shift ;;
    -h|--help)
      echo "用法: ./start.sh [--port 端口]"
      echo "  --port 端口   临时指定 Web 页面端口（默认读取 .cctv_port，未配置为 8443）"
      exit 0 ;;
    *)
      echo "未知参数：$1（可用：--port 端口）"; shift ;;
  esac
done

# ---------- 读取 Web 页面端口 ----------
PORT_FILE="$SCRIPT_DIR/.cctv_port"
if [ -n "$ARG_PORT" ]; then
  PORT="$ARG_PORT"
elif [ -n "${PORT:-}" ]; then
  PORT="$PORT"
elif [ -f "$PORT_FILE" ]; then
  PORT="$(tr -d '[:space:]' < "$PORT_FILE")"
else
  PORT="8443"
fi
if [ -z "$PORT" ]; then PORT="8443"; fi
case "$PORT" in
  ''|*[!0-9]*) echo "[错误] 端口无效：$PORT（.cctv_port 应为纯数字）"; exit 1 ;;
esac
if [ "$PORT" -lt 1 ] || [ "$PORT" -gt 65535 ]; then
  echo "[错误] 端口超出范围（1-65535）：$PORT"; exit 1
fi
export PORT
# 页面端口即 HTTPS 端口（main.py 按 PORT==CCTV_HTTPS_PORT 进入 HTTPS 主监听 + HTTP 兼容入口）
export CCTV_HTTPS_PORT="${CCTV_HTTPS_PORT:-$PORT}"

# 云端模型服务器地址：环境变量 CLOUD_URL > .cctv_cloud（安装时写入）> 默认值
# 需要显式关闭云端同步时设置 CLOUD_URL=（空串），或在 .cctv_cloud 中写入空内容
CLOUD_FILE="$SCRIPT_DIR/.cctv_cloud"
if [ -z "${CLOUD_URL+x}" ] && [ -f "$CLOUD_FILE" ]; then
  CLOUD_URL="$(tr -d '[:space:]' < "$CLOUD_FILE" 2>/dev/null || true)"
fi
export CLOUD_URL="${CLOUD_URL-http://127.0.0.1:8100}"
# 车牌国家：客户端安装时选定并写入 .cctv_country（环境变量 PLATE_COUNTRY 优先，默认 CN）
COUNTRY_FILE="$SCRIPT_DIR/.cctv_country"
if [ -z "${PLATE_COUNTRY:-}" ] && [ -f "$COUNTRY_FILE" ]; then
  PLATE_COUNTRY="$(tr -d '[:space:]' < "$COUNTRY_FILE" 2>/dev/null || true)"
fi
export PLATE_COUNTRY="${PLATE_COUNTRY:-CN}"
export CLOUD_DEVICE_ID="${CLOUD_DEVICE_ID:-$(hostname 2>/dev/null || echo cctv-client)}"
# RKNN 量化精度：默认 int8（RK3568 NPU 吞吐约为 fp16 的 2 倍）；
# 云端没有 int8 产物时服务端会自动回退下发 fp16。
export CCTV_RKNN_QUANT="${CCTV_RKNN_QUANT:-int8}"
export PYTHONUNBUFFERED=1
export RKNN_LOG_LEVEL="${RKNN_LOG_LEVEL:-1}"

# 安装时由 tools/probe_hardware.py 自动写入的设备档位（用户显式设置 CCTV_PROFILE 时优先）
PROFILE_FILE="$SCRIPT_DIR/.cctv_profile"
if [ -f "$PROFILE_FILE" ] && [ -z "${CCTV_PROFILE+x}" ]; then
  set -a
  # shellcheck disable=SC1090
  . "$PROFILE_FILE" 2>/dev/null || true
  set +a
fi
if [ -n "${CCTV_PROFILE:-}" ] && [ -z "${CCTV_PROFILE_LOGGED:-}" ]; then
  echo "设备档位: profile=${CCTV_PROFILE} backend=${CCTV_BACKEND:-auto} decode=${CCTV_DECODE:-auto}"
  export CCTV_PROFILE_LOGGED=1
fi

# 大核 CPU 性能调频（CCTV_CPU_GOVERNOR=ondemand 可关闭）：
# big.LITTLE 上 ondemand 升频有滞后，跟踪/推送线程绑到大核后仍会因降频抖动；
# 仅对 cpu_capacity 处于最高档的大核设置，读取失败或非 root 时静默跳过。
CPUGOV="${CCTV_CPU_GOVERNOR:-performance}"
if [ "$CPUGOV" != "ondemand" ] && [ -d /sys/devices/system/cpu/cpufreq ]; then
  maxcap=0
  for f in /sys/devices/system/cpu/cpu*/cpu_capacity; do
    [ -r "$f" ] || continue
    cap="$(cat "$f" 2>/dev/null || echo 0)"
    [ "${cap:-0}" -gt "$maxcap" ] && maxcap="$cap"
  done
  if [ "$maxcap" -gt 0 ]; then
    for f in /sys/devices/system/cpu/cpu*/cpu_capacity; do
      [ -r "$f" ] || continue
      cap="$(cat "$f" 2>/dev/null || echo 0)"
      cpu="${f%/cpu_capacity}"; cpu="${cpu##*/}"; cpu="${cpu#cpu}"
      govf="/sys/devices/system/cpu/cpu${cpu}/cpufreq/scaling_governor"
      if [ $((cap * 5)) -ge $((maxcap * 4)) ] && [ -w "$govf" ]; then
        echo "$CPUGOV" > "$govf" 2>/dev/null || true
      fi
    done
  fi
fi

# ---------- Python 环境 ----------
VENV_PY="$SCRIPT_DIR/venv/bin/python"
if [ ! -x "$VENV_PY" ]; then
  if ! command -v python3 &>/dev/null; then
    echo "未检测到 python3，请先安装 Python 3.10+。"
    echo "Ubuntu/Debian:  sudo apt install -y python3 python3-pip python3-venv"
    echo "CentOS/RHEL:    sudo dnf install -y python3 python3-pip"
    exit 1
  fi
  echo "未找到虚拟环境，正在创建并安装依赖（推荐先执行 bash install.sh）…"
  python3 -m venv "$SCRIPT_DIR/venv" || {
    echo "创建虚拟环境失败，请先运行 bash install.sh"
    exit 1
  }
  "$VENV_PY" -m pip install --upgrade pip
  COMPAT_STR=""
  if [ -r /proc/device-tree/compatible ]; then
    COMPAT_STR="$(tr '\0' ' ' < /proc/device-tree/compatible 2>/dev/null || true)"
  fi
  case "${COMPAT_STR} $(uname -m)" in
    *rk356*|*rk358*|*rockchip*)
      echo "检测到瑞芯微平台，安装板端精简依赖（RKNN 推理，不安装 torch）…"
      "$VENV_PY" -m pip install "fastapi>=0.110" "uvicorn[standard]>=0.29" "opencv-python>=4.9" \
        "numpy>=1.26" "pillow>=10.0" "python-multipart>=0.0.9" "requests>=2.31.0" "pyserial>=3.5" \
        "cryptography>=41.0" "yt-dlp>=2025.1.1" || {
        echo "安装依赖失败，请检查网络后重试"; exit 1; }
      "$VENV_PY" -m pip install "onnxruntime>=1.17" || echo "[提示] onnxruntime 安装失败（不影响 RKNN 推理）"
      "$VENV_PY" -m pip install "pyav-rkmpp>=18.1.0" \
        || echo "[提示] pyav-rkmpp 安装失败（需 Python 3.10+ aarch64）；视频解码继续使用 CPU 软解"
      "$VENV_PY" -m pip install "rknn-toolkit-lite2>=2.3.0" \
        || echo "[警告] rknn-toolkit-lite2 安装失败，请按板端文档手动安装（否则无法使用 NPU 推理）"
      "$VENV_PY" -m pip install "pybind11>=2.11" \
        || echo "[提示] pybind11 安装失败，跳过 rk_fast_det.so 编译"
      if [ -f "$SCRIPT_DIR/tools/build_fastdet.sh" ]; then
        bash "$SCRIPT_DIR/tools/build_fastdet.sh" \
          || echo "[提示] 原生扩展编译失败，回退 Python 路径"
      fi
      ;;
    *)
      "$VENV_PY" -m pip install -r requirements.txt || {
        echo "安装依赖失败，请检查网络后重试"; exit 1; }
      ;;
  esac
fi

# ---------- 服务是否已在运行 ----------
probe_ready() {
  local port="$1"
  if command -v curl &>/dev/null; then
    curl -kfsS --max-time 2 "https://127.0.0.1:${port}/api/status" >/dev/null 2>&1 && return 0
    curl -fsS --max-time 2 "http://127.0.0.1:${port}/api/status" >/dev/null 2>&1 && return 0
    return 1
  fi
  "$VENV_PY" -c '
import ssl, sys, urllib.request
port = sys.argv[1]
ctx = ssl._create_unverified_context()
for scheme in ("https", "http"):
    try:
        urllib.request.urlopen(f"{scheme}://127.0.0.1:{port}/api/status", context=ctx, timeout=2).read(1)
        sys.exit(0)
    except Exception:
        pass
sys.exit(1)
' "$port" >/dev/null 2>&1
}
if probe_ready "$PORT"; then
  echo "CCTV Radar 已在运行：https://127.0.0.1:${PORT}/"
  echo "如需重启，请先停止：cd \"$SCRIPT_DIR\" && ./stop.sh && ./start.sh"
  exit 0
fi

echo "正在启动 CCTV Radar（Web 端口 ${PORT}，HTTPS）… 云端：${CLOUD_URL:-已关闭} 国家：${PLATE_COUNTRY} 设备：${CLOUD_DEVICE_ID}"
# 大核亲和（RK3576 4×A72 + 4×A53 等大小核）：Python 检测/跟踪/推送/取帧线程被 Linux
# 调度到小核时单线程计算与 JSON 序列化耗时接近翻倍，还会拉高「后处理→Python 取帧」
# 的排队 p95；按 cpu_capacity 识别最高档核心并整进程绑定（CCTV_NO_CPU_PIN=1 可关闭）
if [ -z "${CCTV_NO_CPU_PIN:-}" ] && command -v taskset >/dev/null 2>&1 \
    && [ -d /sys/devices/system/cpu ]; then
  maxcap=0
  for f in /sys/devices/system/cpu/cpu*/cpu_capacity; do
    [ -r "$f" ] || continue
    cap="$(cat "$f" 2>/dev/null || echo 0)"
    [ "${cap:-0}" -gt "$maxcap" ] && maxcap="$cap"
  done
  BIG_CPUS=""
  if [ "$maxcap" -gt 0 ]; then
    for f in /sys/devices/system/cpu/cpu*/cpu_capacity; do
      [ -r "$f" ] || continue
      cap="$(cat "$f" 2>/dev/null || echo 0)"
      cpu="${f%/cpu_capacity}"; cpu="${cpu##*/}"; cpu="${cpu#cpu}"
      if [ $((cap * 5)) -ge $((maxcap * 4)) ]; then
        BIG_CPUS="${BIG_CPUS:+$BIG_CPUS,}$cpu"
      fi
    done
  fi
  if [ -n "$BIG_CPUS" ] && [ "$BIG_CPUS" != "0" ]; then
    echo "进程绑定大核: taskset -c ${BIG_CPUS}"
    exec taskset -c "$BIG_CPUS" "$VENV_PY" -u -m app.main
  fi
fi
exec "$VENV_PY" -u -m app.main
