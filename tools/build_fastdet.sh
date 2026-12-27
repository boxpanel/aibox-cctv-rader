#!/bin/sh
# 在 RK3568/RK3576/RK3588 板端编译原生零拷贝检测后端：
#   app/native/libfastdet.so  —— ctypes 兼容层（C ABI）
#   app/native/rk_fast_det.so —— pybind11 扩展（DetectorBackend，统一接口）
# 依赖：g++、librknnrt、librockchip_mpp、librga 及头文件（/usr/include/{rknn_api.h,rga,rockchip}）
# pybind11：板端 venv 里 pip install pybind11（缺失时只编译 ctypes 兼容层）
set -e
DIR=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
INC="-I/usr/include/rga -I/usr/include/rockchip -I$DIR/app/native"
LIBS="-lrknnrt -lrockchip_mpp -lrga -lpthread"

g++ -O2 -std=c++17 -shared -fPIC \
    -o "$DIR/app/native/libfastdet.so" "$DIR/app/native/fastdet.cpp" \
    $INC $LIBS
echo "built $DIR/app/native/libfastdet.so"

PY="$DIR/venv/bin/python"
if [ ! -x "$PY" ]; then PY=python3; fi
PY_INC=$("$PY" -c 'import pybind11, sysconfig; print("-I" + pybind11.get_include() + " -I" + sysconfig.get_paths()["include"])' 2>/dev/null || true)
if [ -n "$PY_INC" ]; then
    g++ -O2 -std=c++17 -shared -fPIC \
        -o "$DIR/app/native/rk_fast_det.so" \
        "$DIR/app/native/rk_fast_det.cpp" "$DIR/app/native/fastdet.cpp" \
        $INC $PY_INC $LIBS
    echo "built $DIR/app/native/rk_fast_det.so"
else
    echo "[warn] 未找到 pybind11，跳过 rk_fast_det.so（pip install pybind11 后重试）"
fi
