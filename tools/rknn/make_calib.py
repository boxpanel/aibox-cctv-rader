# -*- coding: utf-8 -*-
"""从真实道路视频 / 图片目录抽校准集（RK3568 INT8 量化用）。

需要 PyTorch + Ultralytics（在开发机上跑，Windows 也可以）。输出：
    models/rknn/calib/det/*.jpg          主检测校准图（letterbox 到模型输入尺寸）
    models/rknn/calib/plate_det/*.jpg    车牌检测校准图（车辆区域 letterbox 后的图，无车时用整帧）
    models/rknn/calib/plate_rec/*.jpg    车牌识别 CRNN 校准图（168x48 车牌裁图）

用法（项目根目录）：
    python tools/rknn/make_calib.py --input uploads/traffic.mp4 --count 120
    python tools/rknn/make_calib.py --input D:/road_frames --count 100
    python tools/rknn/make_calib.py --input uploads/traffic.mp4 --count 80 --no-vehicle-crop

说明：
- det/plate_det 的校准图已按模型输入尺寸 letterbox 好，转换脚本直接引用目录即可；
- plate_rec 校准图靠主检测找车 + 车牌检测模型找牌后裁出；如果素材里没有车牌会警告，
  可换一段有车的视频，或把现有车牌裁图放到 models/rknn/calib/plate_rec/ 里；
- 建议 80–200 帧，覆盖白天/夜间、远/近、不同车型，校准集分布越接近现场越准。
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.edge_infer import letterbox  # noqa: E402

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VEHICLE_CLASSES = {"car", "bus", "truck", "motorcycle", "bicycle"}


def iter_frames(src: Path, count: int):
    """从视频或图片目录均匀取约 count 帧，yield (名字, BGR 图)。"""
    if src.is_dir():
        files = sorted(f for f in src.iterdir() if f.suffix.lower() in IMG_EXT)
        if not files:
            raise SystemExit(f"目录里没有图片: {src}")
        if count and len(files) > count:
            step = len(files) / count
            files = [files[int(i * step)] for i in range(count)]
        for f in files:
            im = cv2.imread(str(f))
            if im is not None:
                yield f.stem, im
        return
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise SystemExit(f"无法打开视频: {src}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if total > 0:
        n = max(1, int(count))
        idxs = [int(i * total / n) for i in range(n)]
        for k, idx in enumerate(idxs):
            cap.set(cv2.CAP_PROP_POS_FRAMES, min(idx, max(0, total - 1)))
            ok, im = cap.read()
            if ok:
                yield f"frame_{k:04d}", im
    else:
        # 拿不到总帧数：顺序读，隔帧抽样
        step = max(1, 30)
        got = 0
        frame_i = 0
        while got < max(1, count):
            ok, im = cap.read()
            if not ok:
                break
            if frame_i % step == 0:
                yield f"frame_{got:04d}", im
                got += 1
            frame_i += 1
    cap.release()


def _vehicle_crops(det_model, frame: np.ndarray, device: str, conf: float = 0.35):
    """用主检测模型裁车辆区域（带边距）；没检出车辆时返回空列表。"""
    res = det_model.predict(frame, imgsz=960 if device == "cuda" else 640,
                            conf=conf, verbose=False, device=device)[0]
    h, w = frame.shape[:2]
    crops = []
    for box in res.boxes:
        name = res.names[int(box.cls[0])]
        if name not in VEHICLE_CLASSES:
            continue
        x1, y1, x2, y2 = (float(v) for v in box.xyxy[0].tolist())
        bw, bh = x2 - x1, y2 - y1
        if bw < 24 or bh < 16:
            continue
        px, py = bw * 0.10, bh * 0.12
        u0, v0 = max(0, int(x1 - px)), max(0, int(y1 - py))
        u1, v1 = min(w, int(x2 + px)), min(h, int(y2 + py))
        if u1 - u0 >= 16 and v1 - v0 >= 12:
            crops.append(frame[v0:v1, u0:u1])
    return crops


def _plate_crops(pose_model, crop: np.ndarray, device: str, pose_imgsz: int, conf: float = 0.15):
    """在车辆区域里找车牌并裁出 CRNN 输入图。"""
    res = pose_model.predict(crop, imgsz=pose_imgsz, conf=conf, verbose=False, device=device)[0]
    h, w = crop.shape[:2]
    out = []
    for box in res.boxes:
        x1, y1, x2, y2 = (float(v) for v in box.xyxy[0].tolist())
        bw, bh = x2 - x1, y2 - y1
        if bw < 12 or bh < 6:
            continue
        u0 = max(0, int(x1 - bw * 0.08))
        v0 = max(0, int(y1 - bh * 0.18))
        u1 = min(w, int(x2 + bw * 1.08))
        v1 = min(h, int(y2 + bh * 1.18))
        if u1 - u0 < 16 or v1 - v0 < 8:
            continue
        out.append(cv2.resize(crop[v0:v1, u0:u1], (168, 48)))
    return out


def _reset_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="生成 RK3568 INT8 校准集")
    ap.add_argument("--input", required=True, help="视频文件或图片目录")
    ap.add_argument("--count", type=int, default=100, help="抽帧数量（建议 80-200）")
    ap.add_argument("--out", default=str(ROOT / "models" / "rknn" / "calib"))
    ap.add_argument("--det-imgsz", type=int, default=640)
    ap.add_argument("--plate-imgsz", type=int, default=640)
    ap.add_argument("--det-weights", default="yolo26s.pt")
    ap.add_argument("--plate-pose-weights", default="models/yolo26n-plate-detect.pt")
    ap.add_argument("--no-vehicle-crop", action="store_true", help="车牌校准集直接用整帧，不做车辆裁剪")
    args = ap.parse_args()

    src = Path(args.input)
    if not src.is_absolute():
        src = (ROOT / src).resolve()
    if not src.exists():
        raise SystemExit(f"找不到输入: {src}")
    out_root = Path(args.out)
    if not out_root.is_absolute():
        out_root = (ROOT / out_root).resolve()
    det_dir = out_root / "det"
    pdet_dir = out_root / "plate_det"
    prec_dir = out_root / "plate_rec"
    for d in (det_dir, pdet_dir, prec_dir):
        _reset_dir(d)

    import torch
    from ultralytics import YOLO

    device = "cuda" if torch.cuda.is_available() else "cpu"
    det_w = Path(args.det_weights)
    if not det_w.is_absolute():
        det_w = ROOT / det_w
    pose_w = Path(args.plate_pose_weights)
    if not pose_w.is_absolute():
        pose_w = ROOT / pose_w
    print(f"设备: {device}")
    det_model = YOLO(str(det_w)) if det_w.exists() else None
    pose_model = YOLO(str(pose_w)) if pose_w.exists() else None
    if det_model is None:
        print(f"警告: 找不到主检测权重 {det_w}，plate_det 校准集将使用整帧")
    if pose_model is None:
        print(f"警告: 找不到车牌检测权重 {pose_w}，无法生成 plate_rec 校准图")

    n_frames = 0
    n_plate = 0
    for name, frame in iter_frames(src, args.count):
        n_frames += 1
        # 1) 主检测校准图
        lb, _, _ = letterbox(frame, args.det_imgsz)
        cv2.imwrite(str(det_dir / f"{n_frames:04d}.jpg"), lb, [cv2.IMWRITE_JPEG_QUALITY, 90])
        # 2) 车牌检测校准图：车辆区域（无车/检不出车用整帧兜底）
        crops = []
        if det_model is not None and not args.no_vehicle_crop:
            crops = _vehicle_crops(det_model, frame, device)
        if not crops:
            crops = [frame]
        for j, crop in enumerate(crops[:4]):
            lbp, _, _ = letterbox(crop, args.plate_imgsz)
            suffix = "" if len(crops) == 1 else f"_{j}"
            cv2.imwrite(str(pdet_dir / f"{n_frames:04d}{suffix}.jpg"), lbp,
                        [cv2.IMWRITE_JPEG_QUALITY, 90])
        # 3) 车牌识别 CRNN 校准图
        if pose_model is not None:
            for crop in crops[:4]:
                for plate in _plate_crops(pose_model, crop, device, args.plate_imgsz):
                    cv2.imwrite(str(prec_dir / f"{n_plate:05d}.jpg"), plate,
                                [cv2.IMWRITE_JPEG_QUALITY, 95])
                    n_plate += 1
        if n_frames % 20 == 0:
            print(f"  已处理 {n_frames} 帧，车牌裁图 {n_plate} 张", flush=True)

    print(f"完成：det {len(list(det_dir.glob('*.jpg')))} 张，"
          f"plate_det {len(list(pdet_dir.glob('*.jpg')))} 张，"
          f"plate_rec {n_plate} 张 -> {out_root}")
    if n_plate < 10:
        print("提示: plate_rec 校准图太少，建议换有清晰车牌的视频重新生成，"
              "或把已有车牌裁图（168x48）放进 models/rknn/calib/plate_rec/")


if __name__ == "__main__":
    main()
