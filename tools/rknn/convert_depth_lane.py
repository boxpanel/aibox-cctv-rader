# -*- coding: utf-8 -*-
"""把 TwinLiteNet / 度量深度导出成 RK3588 的 .rknn 模型。

在装有 rknn-toolkit2 的 x86 机器或 RK3588 板子上运行（Python 建议 3.9–3.11，
按 rknn-toolkit2 2.3.x 的要求装依赖）：

    python tools/rknn/convert_depth_lane.py                 # 全部（FP，不量化）
    python tools/rknn/convert_depth_lane.py --only lane
    python tools/rknn/convert_depth_lane.py --only depth280 --quantize --dataset calib.txt

说明：
- 归一化写入模型（mean / std），设备端直接喂 uint8 RGB、NHWC 的 numpy 数组：
    lane     : (x - 0) / 255                  -> 输入 640×360
    depth280 : (x - ImageNet均值*255) / (std*255) -> 输入 280×154
    depth224 : 同上                            -> 输入 224×126
- `--quantize` 走 INT8，需要 dataset.txt（每行一个图片路径，建议 50–200 帧真实道路画面）；
  不传则导出 FP16（RKNN 内部计算精度，最稳）。
- 小输入深度 ONNX 由 _probe/export_depth_small.py 从
  models/depth_anything_v2_metric_outdoor_small/model.safetensors 导出。
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
MODELS = ROOT / "models"
EXPORT_DIR = ROOT / "_probe" / "depth_export"

IMAGENET_MEAN = [123.675, 116.28, 103.53]
IMAGENET_STD = [58.395, 57.12, 57.375]

PRESETS = {
    "lane": {
        "onnx": MODELS / "twinlitenet.onnx",
        "rknn": MODELS / "twinlitenet_rk3588.rknn",
        "mean": [[0.0, 0.0, 0.0]],
        "std": [[255.0, 255.0, 255.0]],
    },
    "depth280": {
        "onnx": EXPORT_DIR / "depth_metric_280x154.onnx",
        "rknn": MODELS / "depth_metric_280x154_rk3588.rknn",
        "mean": [IMAGENET_MEAN],
        "std": [IMAGENET_STD],
    },
    "depth224": {
        "onnx": EXPORT_DIR / "depth_metric_224x126.onnx",
        "rknn": MODELS / "depth_metric_224x126_rk3588.rknn",
        "mean": [IMAGENET_MEAN],
        "std": [IMAGENET_STD],
    },
}


def convert(name: str, quantize: bool, dataset: str | None, target: str) -> bool:
    from rknn.api import RKNN

    cfg = PRESETS[name]
    onnx_path, out_path = cfg["onnx"], cfg["rknn"]
    if not Path(onnx_path).exists():
        print(f"[{name}] 找不到 ONNX: {onnx_path}")
        return False
    if quantize and not dataset:
        print(f"[{name}] --quantize 需要同时给 --dataset calib.txt")
        return False

    print(f"[{name}] {onnx_path} -> {out_path}  (target={target}, "
          f"{'INT8' if quantize else 'FP16'})")
    rknn = RKNN(verbose=False)
    ret = rknn.config(
        mean_values=cfg["mean"],
        std_values=cfg["std"],
        target_platform=target,
    )
    if ret != 0:
        print(f"[{name}] config 失败: {ret}")
        return False
    ret = rknn.load_onnx(model=str(onnx_path))
    if ret != 0:
        print(f"[{name}] load_onnx 失败: {ret}")
        return False
    ret = rknn.build(do_quantization=quantize, dataset=dataset if quantize else None)
    if ret != 0:
        print(f"[{name}] build 失败: {ret}")
        return False
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    ret = rknn.export_rknn(str(out_path))
    if ret != 0:
        print(f"[{name}] export_rknn 失败: {ret}")
        return False
    print(f"[{name}] 已生成: {out_path} ({os.path.getsize(out_path) / 1e6:.1f} MB)")
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="lane,depth280,depth224",
                    help="逗号分隔: lane,depth280,depth224")
    ap.add_argument("--quantize", action="store_true", help="INT8 量化（需 --dataset）")
    ap.add_argument("--dataset", default=None, help="INT8 校准图片清单 txt，每行一个路径")
    ap.add_argument("--target", default="rk3588", help="target_platform")
    args = ap.parse_args()
    names = [n.strip() for n in args.only.split(",") if n.strip()]
    ok = True
    for n in names:
        if n not in PRESETS:
            print(f"未知预设: {n}（可选: {', '.join(PRESETS)}）")
            ok = False
            continue
        ok = convert(n, args.quantize, args.dataset, args.target) and ok
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
