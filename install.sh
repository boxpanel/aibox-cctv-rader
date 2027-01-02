#!/usr/bin/env bash
# ============================================================
# CCTV Radar 一键安装脚本（Linux 客户端）
# 支持两种执行方式：
#   1. 远程一键（推荐）：curl -fsSL https://raw.githubusercontent.com/boxpanel/aibox-cctv-rader/main/install.sh | bash
#      - 自动克隆/更新仓库到 ~/aibox-cctv-rader（目录已存在时自动 git pull，不会报错）
#   2. 仓库内执行：bash install.sh [--port=端口] [--cloud=云端地址] [--country=CN|KR|JP] [--no-sudo] [--skip-rknn]
#
# 安装内容：
#   - Web 服务依赖 → 项目 venv 虚拟环境
#       桌面/服务器：requirements.txt（ultralytics / easyocr / onnxruntime 等）
#       瑞芯微开发板（RK3568/RK3588 等）：板端精简依赖 + rknn-toolkit-lite2
#   - 交互设定 Web 页面端口（默认 8443，写入 .cctv_port）
#   - 交互设定云端模型服务器地址（写入 .cctv_cloud，启动后自动按平台拉取模型）
#   - 交互选择车牌国家 CN/KR/JP（写入 .cctv_country，客户端固定按该国家上报/拉取模型）
#   - 不设置登录账号和密码，浏览器打开页面即可使用
#   - 开机自启（systemd）与全局命令 cctv-radar / cctv-radar-stop / cctv-radar-uninstall
# ============================================================
set -e

# 兼容所有 locale：强制 C locale，保证 apt-cache policy 等输出为英文，
# 避免中文、日文等系统环境下英文关键字解析失败
export LC_ALL=C
export LANG=C
export LANGUAGE=C

# ---------- 自引导：在仓库外执行时，先获取/更新仓库代码 ----------
REPO_URL="https://github.com/boxpanel/aibox-cctv-rader.git"
SCRIPT_PATH="${BASH_SOURCE[0]:-$0}"
SCRIPT_DIR="$(cd "$(dirname "$SCRIPT_PATH")" 2>/dev/null && pwd || pwd)"
if [ ! -f "$SCRIPT_DIR/app/main.py" ] || [ ! -f "$SCRIPT_DIR/requirements.txt" ]; then
  REPO_DIR="${CCTV_RADAR_DIR:-$HOME/aibox-cctv-rader}"
  if [ -d "$REPO_DIR/.git" ]; then
    echo "[引导] 检测到已存在的仓库 $REPO_DIR，正在拉取最新代码…"
    if ! git -C "$REPO_DIR" pull --ff-only; then
      echo "[引导][错误] 拉取最新代码失败（仓库内有本地修改与更新冲突，或网络异常）。"
      echo "         可先丢弃本地修改再重新执行安装："
      echo "           git -C \"$REPO_DIR\" checkout -- . && git -C \"$REPO_DIR\" pull --ff-only"
      exit 1
    fi
  else
    # 引导克隆依赖 git：缺失时自动安装（root 直接装，非 root 尝试 sudo）
    if ! command -v git &>/dev/null; then
      echo "[引导] 未检测到 git，正在自动安装…"
      GIT_INSTALL_OK=0
      if command -v apt-get &>/dev/null; then
        if [ "$(id -u)" -eq 0 ]; then apt-get update -y && apt-get install -y git && GIT_INSTALL_OK=1
        elif command -v sudo &>/dev/null; then sudo apt-get update -y && sudo apt-get install -y git && GIT_INSTALL_OK=1
        fi
      elif command -v dnf &>/dev/null; then
        if [ "$(id -u)" -eq 0 ]; then dnf install -y git && GIT_INSTALL_OK=1
        elif command -v sudo &>/dev/null; then sudo dnf install -y git && GIT_INSTALL_OK=1
        fi
      fi
      if [ "$GIT_INSTALL_OK" != "1" ]; then
        echo "[引导][错误] git 自动安装失败，请先手动安装后重新执行："
        echo "  sudo apt-get update -y && sudo apt-get install -y git"
        exit 1
      fi
      echo "[引导] git 安装完成"
    fi
    echo "[引导] 正在克隆仓库到 $REPO_DIR …"
    mkdir -p "$(dirname "$REPO_DIR")"
    git clone "$REPO_URL" "$REPO_DIR"
  fi
  echo "[引导] 继续执行安装…"
  exec bash "$REPO_DIR/install.sh" "$@"
fi
cd "$SCRIPT_DIR"

SKIP_RKNN=0
NO_SUDO=0
SET_PORT=""
SET_CLOUD=""
SET_COUNTRY=""
for arg in "$@"; do
  case "$arg" in
    --skip-rknn) SKIP_RKNN=1 ;;
    --no-sudo)   NO_SUDO=1 ;;
    --port=*)    SET_PORT="${arg#*=}" ;;
    --cloud=*)   SET_CLOUD="${arg#*=}" ;;
    --country=*) SET_COUNTRY="${arg#*=}" ;;
    *) echo "未知参数：$arg（可用：--port=端口 / --cloud=云端地址 / --country=CN|KR|JP / --no-sudo / --skip-rknn）" ;;
  esac
done

# 是否需要 sudo（root 直接执行）
SUDO=""
if [ "$(id -u)" -ne 0 ] && command -v sudo &>/dev/null; then
  SUDO="sudo"
fi

echo "=========================================="
echo " CCTV Radar 依赖安装"
echo "=========================================="

# ---------- 1. 检测 Python ----------
if ! command -v python3 &>/dev/null; then
  echo "[错误] 未检测到 python3，请先安装 Python 3.10-3.12："
  echo "  Ubuntu/Debian: sudo apt install -y python3 python3-pip python3-venv"
  echo "  CentOS/RHEL:   sudo dnf install -y python3 python3-pip"
  exit 1
fi
echo "[1/6] Python: $(python3 --version)（架构 $(uname -m)）"

# ---------- 1.5 硬件探测与设备档位选择 ----------
# 复用 app/hardware.py 的能力探测：识别瑞芯微 NPU / Jetson / NVIDIA / AMD / Intel / 纯 CPU，
# 选择对应 profile 与依赖安装方案；安装完依赖后还会再探测一次写入 .cctv_profile。
echo "[硬件探测] 自动识别设备硬件并选择对应档位…"
HW_EVAL="$(python3 "$SCRIPT_DIR/tools/probe_hardware.py" --shell 2>/dev/null || true)"
if [ -n "$HW_EVAL" ]; then eval "$HW_EVAL"; fi
: "${HW_DEVICE_KIND:=cpu}" "${HW_PROFILE:=cpu}" "${HW_BACKEND:=cpu}" "${HW_DECODE:=soft}"
: "${HW_SOC:=}" "${HW_ARCH:=$(uname -m)}" "${HW_MEM_MB:=0}" "${HW_NPU_CORES:=0}"
: "${HW_GPU_VENDOR:=}" "${HW_GPU_NAME:=}" "${HW_GPU_VRAM_MB:=0}"
: "${HW_IS_ROCKCHIP:=0}" "${HW_IS_JETSON:=0}"
echo "  设备类型: ${HW_DEVICE_KIND} | SoC: ${HW_SOC:-无} | 架构: ${HW_ARCH} | 内存: ${HW_MEM_MB}MB"
if [ -n "${HW_GPU_NAME:-}" ]; then
  echo "  GPU: ${HW_GPU_NAME}（${HW_GPU_VENDOR:-未知}，显存 ${HW_GPU_VRAM_MB}MB）"
fi
if [ "$HW_IS_ROCKCHIP" = "1" ]; then
  echo "  NPU: 瑞芯微 ${HW_SOC:-unknown}（${HW_NPU_CORES:-1} 核）"
elif [ "$HW_IS_JETSON" = "1" ]; then
  echo "  NPU/GPU: NVIDIA Jetson（CUDA/TensorRT）"
fi
echo "  → 选定档位: profile=${HW_PROFILE} backend=${HW_BACKEND} decode=${HW_DECODE}"

# ---------- 2. 安装系统级依赖 ----------
# apt 包名在不同 Ubuntu 版本有差异（如 24.04 为 libglib2.0-0t64），
# 安装前逐个检查是否有安装候选，不可用的包自动跳过，避免整体安装失败。
install_apt_pkgs() {
  local pkgs=()
  for pkg in "$@"; do
    if LC_ALL=C apt-cache policy "$pkg" 2>/dev/null | grep -q "^  Candidate: ."; then
      pkgs+=("$pkg")
    else
      echo "  [跳过] 当前系统无可用包：$pkg"
    fi
  done
  if [ "${#pkgs[@]}" -gt 0 ]; then
    $SUDO apt-get install -y "${pkgs[@]}"
  fi
}
EXTRA_DEV_PKGS=()
if [ "${HW_IS_ROCKCHIP:-0}" = "1" ]; then
  # 编译原生零拷贝检测扩展（MPP+RGA+RKNN）需要 C++ 工具链
  EXTRA_DEV_PKGS=(g++ make)
fi
if [ "$NO_SUDO" = "0" ] && { [ "$(id -u)" -eq 0 ] || [ -n "$SUDO" ]; }; then
  if command -v apt-get &>/dev/null; then
    echo "[2/6] 安装系统依赖（apt）…"
    $SUDO apt-get update
    install_apt_pkgs \
      python3-dev python3-pip python3-venv \
      libglib2.0-0 libglib2.0-0t64 libsm6 libgl1 libxext6 libxrender1 \
      zlib1g curl wget git \
      "${EXTRA_DEV_PKGS[@]}"
  elif command -v dnf &>/dev/null; then
    echo "[2/6] 安装系统依赖（dnf）…"
    DNF_EXTRA=""
    if [ "${HW_IS_ROCKCHIP:-0}" = "1" ]; then DNF_EXTRA="gcc-c++ make"; fi
    $SUDO dnf install -y \
      python3-devel python3-pip \
      glib2-devel libSM libXext libXrender mesa-libGL \
      zlib-devel curl wget git $DNF_EXTRA
  else
    echo "[2/6][警告] 未识别的包管理器，请手动安装系统依赖"
  fi
else
  echo "[2/6] 已跳过系统依赖安装（--no-sudo 或无 sudo 权限）"
fi

# ---------- 3. 创建虚拟环境并安装 Python 依赖 ----------
# 使用 venv 避免 Ubuntu 24.04+（PEP 668）禁止系统级 pip 安装的问题
echo "[3/6] 创建虚拟环境并安装依赖…"
VENV_PY="$SCRIPT_DIR/venv/bin/python"
if [ ! -x "$VENV_PY" ] || ! "$VENV_PY" -m pip --version >/dev/null 2>&1; then
  echo "  创建虚拟环境（已清理旧的残缺环境）…"
  rm -rf "$SCRIPT_DIR/venv"
  python3 -m venv "$SCRIPT_DIR/venv" || {
    echo "[错误] 创建虚拟环境失败，请确认已安装 python3-venv：sudo apt install -y python3-venv"
    exit 1
  }
fi
# 兜底：venv 仍无 pip（如 ensurepip 未随 venv 生成）时用 ensurepip 安装
if ! "$VENV_PY" -m pip --version >/dev/null 2>&1; then
  echo "  虚拟环境缺少 pip，正在通过 ensurepip 安装…"
  "$VENV_PY" -m ensurepip --upgrade || {
    echo "[错误] venv 缺少 pip，请先安装系统 python3-venv 后重试：sudo apt install -y python3-venv"
    exit 1
  }
fi
"$VENV_PY" -m pip install --upgrade pip

# 识别瑞芯微平台（RK3566/RK3568/RK3576/RK3588 等）：板端用 RKNN NPU 推理，不安装 torch/easyocr 等大依赖
IS_ROCKCHIP="${HW_IS_ROCKCHIP:-0}"
if [ "$IS_ROCKCHIP" != "1" ]; then
  COMPAT_STR=""
  if [ -r /proc/device-tree/compatible ]; then
    COMPAT_STR="$(tr '\0' ' ' < /proc/device-tree/compatible 2>/dev/null || true)"
  fi
  case "${COMPAT_STR} $(uname -m)" in
    *rk356*|*rk357*|*rk358*|*rockchip*) IS_ROCKCHIP=1 ;;
  esac
fi
if [ "$IS_ROCKCHIP" = "1" ]; then
  echo "  检测到瑞芯微平台（$(uname -m)），安装板端精简依赖（RKNN 推理）…"
  "$VENV_PY" -m pip install \
    "fastapi>=0.110" "uvicorn[standard]>=0.29" "opencv-python>=4.9" \
    "numpy>=1.26" "pillow>=10.0" "python-multipart>=0.0.9" "requests>=2.31.0" \
    "pyserial>=3.5" "cryptography>=41.0" "yt-dlp>=2025.1.1" \
    || { echo "[错误] 安装 Python 依赖失败，请检查网络后重试"; exit 1; }
  "$VENV_PY" -m pip install "onnxruntime>=1.17" \
    || echo "  [提示] onnxruntime 安装失败（不影响 RKNN 推理）"
  # VPU 硬件解码（RKMPP / ffmpeg-rockchip）：安装成功后视频解码走硬解，失败自动回退 CPU 软解
  "$VENV_PY" -m pip install "pyav-rkmpp>=18.1.0" \
    || echo "  [提示] pyav-rkmpp 安装失败（需 Python 3.10+ 与 aarch64 wheel）；视频解码将继续使用 CPU 软解"
  if [ "$SKIP_RKNN" = "0" ]; then
    "$VENV_PY" -m pip install "rknn-toolkit-lite2>=2.3.0" \
      || echo "  [警告] rknn-toolkit-lite2 安装失败，请按板端文档手动安装（否则无法使用 NPU 推理）"
    "$VENV_PY" -m pip install "pybind11>=2.11" \
      || echo "  [提示] pybind11 安装失败，稍后将跳过 rk_fast_det.so 编译（回退 ctypes/libfastdet.so）"
    if [ -f "$SCRIPT_DIR/tools/build_fastdet.sh" ]; then
      echo "  编译原生零拷贝检测扩展（MPP+RGA+RKNN，pybind11）…"
      if bash "$SCRIPT_DIR/tools/build_fastdet.sh"; then
        echo "  → 原生扩展编译完成：app/native/rk_fast_det.so / libfastdet.so"
      else
        echo "  [提示] 原生扩展编译失败（缺少 librknnrt/librga/MPP 头文件或工具链），将回退 Python 路径"
      fi
    fi
  fi
else
  "$VENV_PY" -m pip install -r requirements.txt \
    || { echo "[错误] 安装 Python 依赖失败，请检查网络后重试"; exit 1; }
  # Jetson / NVIDIA / AMD / Intel / CPU：补充对应加速运行时提示（不强制安装，避免污染已有 JetPack/CUDA 环境）
  case "${HW_DEVICE_KIND:-cpu}" in
    jetson)
      echo "  [提示] Jetson 建议使用 JetPack 自带 CUDA/TensorRT 版 PyTorch（如已安装可忽略）；"
      echo "         当前档位 ${HW_PROFILE}，推理路径 ${HW_DECODE}" ;;
    desktop_nvidia)
      echo "  [提示] 如需 GPU 加速，可安装 CUDA 版 PyTorch："
      echo "         $VENV_PY -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130" ;;
    desktop_intel)
      "$VENV_PY" -m pip install "openvino>=2024.0" >/dev/null 2>&1 \
        && echo "  → 已安装 OpenVINO（Intel GPU/CPU 加速）" \
        || echo "  [提示] OpenVINO 安装失败，将使用 ONNX Runtime 可用执行提供者" ;;
    desktop_amd)
      echo "  [提示] AMD GPU 将优先使用 ROCm（如已装 torch+ROCm）或 ONNXRuntime 可用提供者" ;;
    *)
      "$VENV_PY" -m pip install "openvino>=2024.0" >/dev/null 2>&1 \
        && echo "  → 已安装 OpenVINO（CPU 加速）" \
        || true ;;
  esac
fi

# 安装完依赖后重新探测（此时能看到 torch/CUDA、ONNXRuntime EP、OpenVINO），
# 写入设备档位配置供 start.sh / 运行时路由读取
echo "[硬件探测] 写入设备档位配置（.cctv_profile / .cctv_hardware.json）…"
if [ -x "$VENV_PY" ] && [ -f "$SCRIPT_DIR/tools/probe_hardware.py" ]; then
  "$VENV_PY" "$SCRIPT_DIR/tools/probe_hardware.py" --write "$SCRIPT_DIR" >/dev/null 2>&1 || true
  HW_EVAL2="$("$VENV_PY" "$SCRIPT_DIR/tools/probe_hardware.py" --shell 2>/dev/null || true)"
  if [ -n "$HW_EVAL2" ]; then eval "$HW_EVAL2"; fi
  echo "  → 最终档位: profile=${HW_PROFILE} backend=${HW_BACKEND} decode=${HW_DECODE}"
fi

# ---------- 4. 创建默认工作目录 ----------
echo "[4/6] 创建默认工作目录（uploads / models / certs）…"
mkdir -p "$SCRIPT_DIR/uploads" "$SCRIPT_DIR/models/rknn" "$SCRIPT_DIR/certs"

# ---------- 5. 询问 Web 页面端口（不设置登录账号和密码） ----------
# 提示用 printf 输出（read -p 在管道执行下不显示提示）；
# 优先从 /dev/tty 读取（管道执行时 stdin 不可交互）；检测不到交互终端时用默认值。
ask_value() {
  local prompt="$1" default="$2"
  printf '%s' "$prompt"
  ASK_VALUE=""
  if [ -t 0 ]; then
    read -r ASK_VALUE || true
  elif [ -e /dev/tty ]; then
    read -r ASK_VALUE < /dev/tty 2>/dev/null || true
  else
    echo "  （检测不到交互终端，使用默认值）"
  fi
  if [ -z "$ASK_VALUE" ]; then ASK_VALUE="$default"; fi
}
echo "[5/6] Web 页面配置（不设置登录账号和密码）"
DEFAULT_PORT="8443"
if [ -f "$SCRIPT_DIR/.cctv_port" ]; then
  OLD_PORT="$(tr -d '[:space:]' < "$SCRIPT_DIR/.cctv_port" 2>/dev/null || true)"
  case "$OLD_PORT" in
    ''|*[!0-9]*) ;;
    *) if [ "$OLD_PORT" -ge 1 ] && [ "$OLD_PORT" -le 65535 ]; then DEFAULT_PORT="$OLD_PORT"; fi ;;
  esac
fi
echo "  提示：该端口以 HTTPS 监听（手机浏览器调用摄像头必须使用 HTTPS）；"
echo "        同时会自动开启 HTTP 兼容入口（默认 8001），桌面浏览器可免证书警告访问。"
if [ -n "$SET_PORT" ]; then
  WEB_PORT="$SET_PORT"
else
  ask_value "  Web 页面端口 [${DEFAULT_PORT}]: " "$DEFAULT_PORT"
  WEB_PORT="$ASK_VALUE"
fi
case "$WEB_PORT" in
  ''|*[!0-9]*) echo "  端口无效，已使用默认 ${DEFAULT_PORT}"; WEB_PORT="$DEFAULT_PORT" ;;
esac
if [ "$WEB_PORT" -lt 1 ] || [ "$WEB_PORT" -gt 65535 ]; then
  echo "  端口超出范围（1-65535），已使用默认 ${DEFAULT_PORT}"; WEB_PORT="$DEFAULT_PORT"
elif [ "$WEB_PORT" = "8001" ]; then
  echo "  8001 保留给桌面 HTTP 兼容入口，已使用默认 8443"; WEB_PORT="8443"
fi
echo "$WEB_PORT" > "$SCRIPT_DIR/.cctv_port"
echo "  → Web 页面端口：${WEB_PORT}（已写入 .cctv_port）"
echo "  → 未设置登录账号与密码，浏览器打开页面即可使用"
if [ "$WEB_PORT" -lt 1024 ]; then
  echo "  [提示] 端口 ${WEB_PORT} 低于 1024，服务需以 root 身份运行（建议：sudo cctv-radar）"
fi

# 云端模型服务器地址：客户端启动后自动按 平台/后端 向该服务器请求匹配的模型产物
# （RK 板拉 .rknn、无 GPU 拉 .onnx、桌面 GPU 拉 .pt/.pth），下载校验后热加载。
DEFAULT_CLOUD="http://192.168.1.223"
if [ -f "$SCRIPT_DIR/.cctv_cloud" ]; then
  OLD_CLOUD="$(tr -d '[:space:]' < "$SCRIPT_DIR/.cctv_cloud" 2>/dev/null || true)"
  if [ -n "$OLD_CLOUD" ]; then DEFAULT_CLOUD="$OLD_CLOUD"; fi
fi
echo "  云端模型服务器：客户端启动后自动从这里拉取与设备匹配的模型（输入 off 可关闭云端同步）。"
if [ -n "$SET_CLOUD" ]; then
  CLOUD_ADDR="$SET_CLOUD"
else
  ask_value "  云端模型服务器地址 [${DEFAULT_CLOUD}]: " "$DEFAULT_CLOUD"
  CLOUD_ADDR="$ASK_VALUE"
fi
case "$CLOUD_ADDR" in
  off|OFF|none|None|NONE|0|-)
    CLOUD_ADDR="" ;;
  '')
    CLOUD_ADDR="" ;;
  http://*|https://*) ;;
  *)
    CLOUD_ADDR="http://${CLOUD_ADDR}" ;;
esac
# 去掉末尾斜杠
while [ -n "$CLOUD_ADDR" ] && [ "${CLOUD_ADDR%/}" != "$CLOUD_ADDR" ]; do
  CLOUD_ADDR="${CLOUD_ADDR%/}"
done
echo "$CLOUD_ADDR" > "$SCRIPT_DIR/.cctv_cloud"
if [ -n "$CLOUD_ADDR" ]; then
  echo "  → 云端模型服务器：${CLOUD_ADDR}（已写入 .cctv_cloud）"
else
  echo "  → 云端同步：已关闭（需要时写入 .cctv_cloud 后重启）"
fi
echo "---------------------------------------------------------------"

# 车牌国家：安装时选定（写入 .cctv_country），客户端固定按该国家上报样本/训练归档、拉取对应国家模型
DEFAULT_COUNTRY="CN"
if [ -n "${PLATE_COUNTRY:-}" ]; then DEFAULT_COUNTRY="$PLATE_COUNTRY"; fi
if [ -f "$SCRIPT_DIR/.cctv_country" ]; then
  OLD_COUNTRY="$(tr -d '[:space:]' < "$SCRIPT_DIR/.cctv_country" 2>/dev/null | tr '[:lower:]' '[:upper:]' || true)"
  if [ -n "$OLD_COUNTRY" ]; then DEFAULT_COUNTRY="$OLD_COUNTRY"; fi
fi
echo "  车牌国家：客户端按该国家上报车牌样本/训练归档，并自动下载对应国家的车牌模型。"
echo "            可选：CN=中国 / KR=韩国 / JP=日本；之后修改 .cctv_country 并重启服务即可更换。"
if [ -n "$SET_COUNTRY" ]; then
  COUNTRY="$SET_COUNTRY"
else
  ask_value "  车牌国家 [CN/KR/JP，默认 ${DEFAULT_COUNTRY}]: " "$DEFAULT_COUNTRY"
  COUNTRY="$ASK_VALUE"
fi
COUNTRY="$(printf '%s' "$COUNTRY" | tr -d '[:space:]' | tr '[:lower:]' '[:upper:]')"
case "$COUNTRY" in
  CN|KR|JP) ;;
  *)
    echo "  国家代码无效（${COUNTRY:-空}），已使用默认 CN"
    COUNTRY="CN" ;;
esac
echo "$COUNTRY" > "$SCRIPT_DIR/.cctv_country"
echo "  → 车牌国家：${COUNTRY}（已写入 .cctv_country）"
echo "---------------------------------------------------------------"

# 硬件适配检查：查询云端是否已有本「机型+平台」已固化的设备优化模板
# （硬件不同 → 模型输入/量化/运行时参数不同，均由服务端模板按机型+平台区分下发）
ADAPT_STATUS="未检查（未配置云端或缺少硬件绑定文件）"
if [ -n "$CLOUD_ADDR" ] && [ -f "$SCRIPT_DIR/.cctv_device.json" ]; then
  ADAPT_STATUS="$(python3 - "$SCRIPT_DIR/.cctv_device.json" "$CLOUD_ADDR" <<'PY'
import json
import sys
import urllib.parse
import urllib.request

try:
    with open(sys.argv[1], encoding="utf-8") as f:
        info = json.load(f)
    base = str(info.get("device_model") or "")
    soc = str(info.get("soc") or info.get("platform") or "").strip().lower()
    # 完整型号 = 型号名-CPU型号（NPU 核数随 CPU 固定，内存不作为区分维度）
    model = f"{base}-{soc}" if (base and soc and soc not in base.lower()) else (base or soc)
    plat = str(info.get("platform") or "")
    query = urllib.parse.urlencode({"device_model": model, "platform": plat})
    url = sys.argv[2].rstrip("/") + "/api/label/device/template?" + query
    raw = urllib.request.urlopen(url, timeout=6).read().decode("utf-8", "replace")
    tmpl = (json.loads(raw) or {}).get("template")
    if isinstance(tmpl, dict) and isinstance(tmpl.get("config"), dict):
        det = (tmpl["config"].get("models") or {}).get("det") or {}
        hw = (tmpl["config"].get("model_params") or {}).get("input_hw") or []
        hw_text = f" 输入 {hw[0]}×{hw[1]}" if len(hw) == 2 else ""
        ver = det.get("display_version") or det.get("version") or "-"
        print(f"已适配（{model}/{plat}，模板已固化{hw_text}，det={ver}），启动后将自动拉取")
    else:
        print(f"未适配（服务端暂无 {model}/{plat} 已固化的设备优化模板）：启动后先按自动档运行，"
              f"请在服务端「设备优化模板」页优化并固化后重启")
except Exception as exc:
    print(f"未检查（查询云端失败：{exc}）")
PY
)" || ADAPT_STATUS="未检查（查询云端失败）"
fi
echo "  → 硬件适配：${ADAPT_STATUS}"
echo "---------------------------------------------------------------"

# ---------- 6. 推理设备与加速确认 ----------
echo "[6/6] 推理设备与加速确认…"
case "${HW_DEVICE_KIND:-cpu}" in
  rockchip_npu)
    echo "  瑞芯微 NPU：${HW_SOC:-unknown}（${HW_NPU_CORES:-1} 核）→ profile=${HW_PROFILE}，解码/前处理 ${HW_DECODE}"
    ;;
  jetson)
    echo "  NVIDIA Jetson：${HW_GPU_NAME:-Jetson} → profile=${HW_PROFILE}（CUDA/TensorRT 加速：${HW_DECODE}）"
    ;;
  desktop_nvidia)
    echo "  NVIDIA GPU：${HW_GPU_NAME:-GPU}（${HW_GPU_VRAM_MB:-0}MB）→ profile=${HW_PROFILE}（${HW_DECODE}）"
    echo "  [提示] 如需 PyTorch GPU 加速，可安装 CUDA 版："
    echo "         $VENV_PY -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130"
    ;;
  desktop_amd|desktop_intel|desktop_gpu)
    echo "  GPU：${HW_GPU_NAME:-unknown}（${HW_GPU_VENDOR:-unknown}）→ profile=${HW_PROFILE}，路径 ${HW_DECODE}"
    echo "  已启用的 ONNX Runtime 提供者: ${HW_PROVIDERS:-CPUExecutionProvider}"
    ;;
  *)
    echo "  未检测到 GPU/NPU，使用 CPU 推理 → profile=${HW_PROFILE}（${HW_DECODE}）"
    echo "  [提示] 可安装 OpenVINO 加速：$VENV_PY -m pip install openvino"
    ;;
esac

# ---------- 配置开机自启（systemd） ----------
# 服务器重启后自动启动服务；不使用 systemd 的环境可跳过（失败不影响当前启动）
SERVICE_NAME="cctv-radar"
SERVICE_FILE="/etc/systemd/system/${SERVICE_NAME}.service"
SVC_OK=0
write_service_unit() {
  printf '%s\n' \
    "[Unit]" \
    "Description=CCTV Radar Client" \
    "After=network-online.target" \
    "Wants=network-online.target" \
    "" \
    "[Service]" \
    "Type=simple" \
    "WorkingDirectory=$SCRIPT_DIR" \
    "ExecStart=/bin/bash $SCRIPT_DIR/start.sh" \
    "Restart=on-failure" \
    "RestartSec=5" \
    "" \
    "[Install]" \
    "WantedBy=multi-user.target"
}
if [ "$(id -u)" -eq 0 ]; then
  if write_service_unit > "$SERVICE_FILE" 2>/dev/null \
     && systemctl daemon-reload 2>/dev/null \
     && systemctl enable "$SERVICE_NAME" >/dev/null 2>&1; then
    SVC_OK=1
  fi
elif [ -n "$SUDO" ]; then
  if write_service_unit | $SUDO tee "$SERVICE_FILE" >/dev/null 2>&1 \
     && $SUDO systemctl daemon-reload 2>/dev/null \
     && $SUDO systemctl enable "$SERVICE_NAME" >/dev/null 2>&1; then
    SVC_OK=1
  fi
fi

# ---------- 创建全局启动命令（任意目录可用） ----------
chmod +x "$SCRIPT_DIR/start.sh" "$SCRIPT_DIR/stop.sh" "$SCRIPT_DIR/uninstall.sh" 2>/dev/null || true
if [ "$(id -u)" -eq 0 ] || [ -n "$SUDO" ]; then
  $SUDO ln -sf "$SCRIPT_DIR/start.sh" /usr/local/bin/cctv-radar 2>/dev/null || true
  $SUDO ln -sf "$SCRIPT_DIR/stop.sh" /usr/local/bin/cctv-radar-stop 2>/dev/null || true
  $SUDO ln -sf "$SCRIPT_DIR/uninstall.sh" /usr/local/bin/cctv-radar-uninstall 2>/dev/null || true
fi

# ---------- 自动启动并等待服务就绪 ----------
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

START_LOG="$SCRIPT_DIR/cctv-radar-start.log"
echo "  正在自动启动服务…"
# 先停掉旧实例，避免重复占用端口
bash "$SCRIPT_DIR/stop.sh" >/dev/null 2>&1 || true
nohup bash "$SCRIPT_DIR/start.sh" > "$START_LOG" 2>&1 &
START_OK=0
for i in $(seq 1 60); do
  if probe_ready "$WEB_PORT"; then
    START_OK=1
    break
  fi
  sleep 1
done
if [ "$START_OK" = "0" ]; then
  echo "  [警告] 服务未就绪，最近日志："
  tail -n 15 "$START_LOG" 2>/dev/null | sed 's/^/    /' || true
  echo "  [提示] 启动命令: cctv-radar（或 bash \"$SCRIPT_DIR/start.sh\"）"
  if grep -qiE "address already in use|bind on address|errno 98" "$START_LOG" 2>/dev/null; then
    echo "  [提示] 端口 ${WEB_PORT} 已被占用，请更换端口后重试："
    echo "         echo 9000 > \"$SCRIPT_DIR/.cctv_port\" && cctv-radar-stop && cctv-radar"
  elif [ "$WEB_PORT" -lt 1024 ] && [ "$(id -u)" -ne 0 ]; then
    echo "  [提示] 端口 ${WEB_PORT} 低于 1024，普通用户无法直接绑定，请用："
    echo "         sudo cctv-radar"
  fi
fi

# ---------- 安装完成信息 ----------
SERVER_IP="$(hostname -I 2>/dev/null | awk '{print $1}')"
if [ -z "$SERVER_IP" ]; then SERVER_IP="localhost"; fi
echo ""
echo "=========================================="
echo " CCTV Radar 安装完成！"
echo "=========================================="
echo "  页面地址（HTTPS）:  https://${SERVER_IP}:${WEB_PORT}"
echo "  本机访问（HTTPS）:  https://127.0.0.1:${WEB_PORT}"
echo "  桌面 HTTP 兼容入口: http://localhost:8001（无需接受自签名证书）"
echo "  手机摄像头: 手机打开 https://${SERVER_IP}:${WEB_PORT}/ ，自签名证书点“高级 → 继续前往”"
echo "  登录账号:   无（未设置账号密码，打开页面即可使用）"
echo ""
echo "  仓库目录:   $SCRIPT_DIR"
echo "  硬件档位:   profile=${HW_PROFILE} / backend=${HW_BACKEND} / ${HW_DECODE}"
echo "  硬件适配:   ${ADAPT_STATUS}"
echo "  设备清单:   $SCRIPT_DIR/.cctv_hardware.json（重新探测可运行 python3 tools/probe_hardware.py --write）"
echo "  启动服务:   cctv-radar"
echo "  停止服务:   cctv-radar-stop"
echo "  删除程序:   cctv-radar-uninstall"
echo "  更换端口:   修改 $SCRIPT_DIR/.cctv_port，然后 cctv-radar-stop && cctv-radar"
echo "  云端服务器: ${CLOUD_ADDR:-未启用（写入 $SCRIPT_DIR/.cctv_cloud 后重启生效）}"
echo "  车牌国家:   ${COUNTRY:-CN}（写入 $SCRIPT_DIR/.cctv_country，修改后重启 cctv-radar 生效）"
echo "  启动日志:   $START_LOG"
if ! find "$SCRIPT_DIR/models" -type f \( -name '*.pt' -o -name '*.pth' -o -name '*.onnx' -o -name '*.rknn' \) -print -quit 2>/dev/null | grep -q .; then
  if [ -n "$CLOUD_ADDR" ]; then
    echo "  [提示] models/ 暂无模型权重：服务启动约 10 秒后会自动从云端按平台拉取（之后缺模型时每 60 秒重试）"
  else
    echo "  [提示] models/ 暂无模型权重且未配置云端服务器：请在页面/日志中确认模型或配置 .cctv_cloud"
  fi
fi
if [ "$SVC_OK" = "1" ]; then
  echo "  开机自启:   已启用（systemd: ${SERVICE_NAME}.service）"
else
  echo "  开机自启:   未启用（无 systemd 或权限不足）"
  echo "              如需开机自启：sudo systemctl enable cctv-radar"
fi
if [ "$START_OK" = "1" ]; then
  echo "  服务状态:   已启动 ✓"
else
  echo "  服务状态:   未就绪（见上方日志提示）"
fi
echo "=========================================="
