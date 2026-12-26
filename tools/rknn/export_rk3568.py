# -*- coding: utf-8 -*-
"""把当前三个模型导出为 ONNX（RK3568 转换的中间产物，开发机 Windows 也能跑）。

在装有 PyTorch + Ultralytics 的机器上运行，产物写到 models/rknn/：
    yolo26s_640.onnx + yolo26s_640.meta.json          主检测（YOLO26s，1x3x640x640）
    plate_pose_640.onnx + plate_pose_640.meta.json    车牌检测（YOLO26s-pose，1x3x640x640）
    plate_rec.onnx + plate_rec.meta.json              车牌识别 CRNN（1x3x48x168）

用法（项目根目录）：
    python tools/rknn/export_rk3568.py                  # 全部导出
    python tools/rknn/export_rk3568.py --what det
    python tools/rknn/export_rk3568.py --what plate_det,plate_rec
    # 换轻量主检测模型（RK3568 0.8TOPS 更推荐 n 级模型）
    python tools/rknn/export_rk3568.py --what det --det-weights yolo11n.pt --det-name yolo11n_640

之后把 models/rknn/ 和 tools/rknn/ 拷到 Linux 服务器，用 convert_rk3568.py 转 .rknn
（见 convert_rk3568.py 头部说明）。
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _write_meta(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def export_yolo(name: str, weights: str, imgsz: int, out_dir: Path, opset: int = 12) -> Path:
    from ultralytics import YOLO

    wpath = Path(weights)
    if not wpath.is_absolute():
        wpath = ROOT / wpath
    if not wpath.exists():
        raise FileNotFoundError(f"权重不存在: {wpath}")
    print(f"[{name}] 导出 ONNX：{wpath.name} imgsz={imgsz} opset={opset}", flush=True)
    model = YOLO(str(wpath))
    names = {int(k): str(v) for k, v in model.names.items()}
    # Ultralytics 会把 onnx 写在权重旁边；先记下是否已存在，避免误删用户文件
    sidecar = wpath.with_suffix(".onnx")
    sidecar_existed = sidecar.exists()
    produced = Path(model.export(format="onnx", imgsz=imgsz, opset=opset, simplify=True))
    dst = out_dir / f"{name}.onnx"
    dst.parent.mkdir(parents=True, exist_ok=True)
    if produced.resolve() != dst.resolve():
        shutil.copy2(produced, dst)
        if not sidecar_existed:
            try:
                produced.unlink()
            except OSError:
                pass
    meta = {
        "task": str(getattr(model, "task", "") or ""),
        "imgsz": int(imgsz),
        "opset": int(opset),
        "num_classes": len(names),
        "names": {str(k): v for k, v in names.items()},
    }
    _write_meta(out_dir / f"{name}.meta.json", meta)
    print(f"[{name}] -> {dst} ({dst.stat().st_size / 1e6:.1f} MB)，类别数 {len(names)}", flush=True)
    return dst


def export_plate_rec(name: str, out_dir: Path) -> Path:
    import torch

    from app.plate import COLORS, MEAN, PLATE_CHARS, REC_WEIGHTS, STD
    from app.plate_net import myNet_ocr_color

    if not REC_WEIGHTS.exists():
        raise FileNotFoundError(f"权重不存在: {REC_WEIGHTS}")
    print(f"[{name}] 导出 ONNX：{REC_WEIGHTS.name} 输入 1x3x48x168", flush=True)
    ckpt = torch.load(str(REC_WEIGHTS), map_location="cpu")
    net = myNet_ocr_color(
        num_classes=len(PLATE_CHARS), export=True,
        cfg=ckpt.get("cfg"), color_num=len(COLORS),
    )
    net.load_state_dict(ckpt["state_dict"], strict=False)
    net.eval()
    dst = out_dir / f"{name}.onnx"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.zeros(1, 3, 48, 168)
    kwargs = dict(
        input_names=["x"], output_names=["chars", "color"],
        opset_version=12, do_constant_folding=True,
    )
    try:
        torch.onnx.export(net, dummy, str(dst), dynamo=False, **kwargs)
    except TypeError:
        # 旧版 torch 没有 dynamo 参数
        torch.onnx.export(net, dummy, str(dst), **kwargs)
    meta = {
        "task": "plate_rec",
        "input": [1, 3, 48, 168],
        "mean": float(MEAN),
        "std": float(STD),
        "mean_255": round(float(MEAN) * 255.0, 3),
        "std_255": round(float(STD) * 255.0, 3),
        "chars": len(PLATE_CHARS),
        "colors": len(COLORS),
    }
    _write_meta(out_dir / f"{name}.meta.json", meta)
    print(f"[{name}] -> {dst} ({dst.stat().st_size / 1e6:.2f} MB)", flush=True)
    return dst


def main() -> None:
    ap = argparse.ArgumentParser(description="导出 RK3568 用 ONNX 模型")
    ap.add_argument("--what", default="all", help="all 或逗号分隔：det,plate_det,plate_rec")
    ap.add_argument("--out-dir", default=str(ROOT / "models" / "rknn"))
    ap.add_argument("--opset", type=int, default=12)
    ap.add_argument("--det-weights", default="yolo26s.pt")
    ap.add_argument("--det-imgsz", type=int, default=640)
    ap.add_argument("--det-name", default="yolo26s_640")
    ap.add_argument("--plate-pose-weights", default="models/yolo26s-plate-detect.pt")
    ap.add_argument("--plate-pose-imgsz", type=int, default=640)
    ap.add_argument("--plate-pose-name", default="plate_pose_640")
    ap.add_argument("--plate-rec-name", default="plate_rec")
    args = ap.parse_args()

    labels = ["det", "plate_det", "plate_rec"] if args.what == "all" else [
        s.strip() for s in args.what.split(",") if s.strip()
    ]
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = (ROOT / out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    for item in labels:
        if item == "det":
            export_yolo(args.det_name, args.det_weights, args.det_imgsz, out_dir, args.opset)
        elif item == "plate_det":
            export_yolo(args.plate_pose_name, args.plate_pose_weights, args.plate_pose_imgsz,
                        out_dir, args.opset)
        elif item == "plate_rec":
            export_plate_rec(args.plate_rec_name, out_dir)
        else:
            raise SystemExit(f"未知模型: {item}（可选 det / plate_det / plate_rec）")
    print("完成。下一步：python tools/rknn/make_calib.py --input <视频或图片目录> "
          "生成校准集，再在 Linux 上运行 tools/rknn/convert_rk3568.py")


if __name__ == "__main__":
    main()
