# -*- coding: utf-8 -*-
"""在 Linux（Ubuntu x86_64）上用 rknn-toolkit2 把 ONNX 转成 RK3568 的 .rknn。

环境准备（建议 Ubuntu 22.04 + Python 3.10，rknn-toolkit2 2.x）：
    python3 -m venv ~/rknn && source ~/rknn/bin/activate
    pip install rknn-toolkit2==2.3.2      # 版本按 Rockchip 发布页/现有 wheel 调整
    pip install numpy
    # 若提示 target_platform 不支持 rk3568，改用 --target rk3566（两者 NPU 相同）

前置产物（在开发机用 export_rk3568.py 导出，或从已有文件复制）：
    models/rknn/yolo26s_640.onnx
    models/rknn/plate_pose_640.onnx
    models/rknn/plate_rec.onnx
    models/rknn/calib/{det,plate_det,plate_rec}/*.jpg   （用 make_calib.py 生成）

用法（项目根目录，Linux 上）：
    python tools/rknn/convert_rk3568.py --all
    python tools/rknn/convert_rk3568.py --model det
    python tools/rknn/convert_rk3568.py --model det --no-quant          # 不量化试转
    python tools/rknn/convert_rk3568.py --model plate_rec --calib models/rknn/calib/plate_rec
    python tools/rknn/convert_rk3568.py --all --verify                  # 转完用模拟器跑一次

产物（拷到板端项目的 models/rknn/ 下）：
    yolo26s_640_<target>.rknn
    plate_pose_640_<target>.rknn
    plate_rec_<target>.rknn
    例：--target rk3576 → yolo26s_640_rk3576.rknn / plate_pose_640_rk3576.rknn / plate_rec_rk3576.rknn
    *.meta.json（板端后端需要 imgsz / names，务必一起拷）

板端部署要点：
    1. 板端安装 rknn-toolkit-lite2（或 rknn_toolkit_lite2，aarch64 wheel，Python 版本匹配），
       保证 librknnrt 版本 >= 转换所用 rknn-toolkit2 版本；
    2. 应用依赖只需 fastapi uvicorn opencv-python-headless numpy pillow requests（无需 torch）；
    3. 把本目录 models/rknn/ 整个目录（含 .rknn、.meta.json）拷到板端项目同路径；
    4. 启动： PORT=8001 python -m app.main；/api/status 的 device 会显示 NPU · RK3568/RK3576，
       模型名应显示 *_rk3576.rknn（RK3576 板卡，需 --target rk3576）或 *_rk3568.rknn（旧 RK3568）；
    5. 若量化后精度明显下降：用 --no-quant 先对比，再增加/更换校准集（真实道路帧，80-200 张）
       或检查 rknn.build 日志里的不支持算子回退。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
# INT8 校准至少需要的图片数：太少会把量化尺度卡死到极窄范围，精度崩掉
MIN_CALIB = 10

# mean/std 与训练/推理预处理一致（RKNN 中按 0-255 像素尺度）：
# - YOLO 系：输入 RGB，/255
# - 车牌 CRNN：输入 BGR，(x/255 - 0.588) / 0.193 -> mean=149.94 std=49.215
MEAN_REC = round(0.588 * 255.0, 3)
STD_REC = round(0.193 * 255.0, 3)

SPECS = {
    "det": {
        "onnx": "yolo26s_640.onnx",
        "rknn": "yolo26s_640",
        "calib": "det",
        "mean": [0.0, 0.0, 0.0],
        "std": [255.0, 255.0, 255.0],
    },
    "plate_det": {
        "onnx": "plate_pose_640.onnx",
        "rknn": "plate_pose_640",
        "calib": "plate_det",
        "mean": [0.0, 0.0, 0.0],
        "std": [255.0, 255.0, 255.0],
    },
    "plate_rec": {
        "onnx": "plate_rec.onnx",
        "rknn": "plate_rec",
        "calib": "plate_rec",
        "mean": [MEAN_REC, MEAN_REC, MEAN_REC],
        "std": [STD_REC, STD_REC, STD_REC],
    },
}


def _resolve(path: str) -> Path:
    p = Path(path).expanduser()
    return p if p.is_absolute() else (ROOT / p).resolve()


def _dataset(calib_arg: str | None, sub: str, calib_root: Path, work_dir: Path) -> Path | None:
    """返回 dataset.txt 路径：可以是图片目录（自动生成清单）、txt 清单或单张图片。"""
    base = _resolve(calib_arg) if calib_arg else calib_root / sub
    if not base.exists():
        return None
    if base.is_dir():
        files = sorted(f for f in base.iterdir() if f.suffix.lower() in IMG_EXT)
        if not files:
            return None
        if len(files) < MIN_CALIB:
            print(f"[{sub}] 校准集 {base} 只有 {len(files)} 张图（至少 {MIN_CALIB} 张），"
                  f"请用 make_calib.py 换素材重新生成")
            return None
        txt = work_dir / f"_dataset_{sub}.txt"
        txt.write_text("\n".join(str(f.resolve()) for f in files) + "\n", encoding="utf-8")
        print(f"[{sub}] 校准集: {base}（{len(files)} 张）")
        return txt
    print(f"[{sub}] 校准集: {base}")
    return base


def _dummy_input(name: str, onnx_dir: Path) -> np.ndarray:
    if name == "plate_rec":
        return np.zeros((48, 168, 3), dtype=np.uint8)
    imgsz = 640
    meta_name = "yolo26s_640.meta.json" if name == "det" else "plate_pose_640.meta.json"
    try:
        import json
        meta = json.loads((onnx_dir / meta_name).read_text(encoding="utf-8"))
        imgsz = int(meta.get("imgsz") or 640)
    except Exception:
        pass
    return np.zeros((imgsz, imgsz, 3), dtype=np.uint8)


def convert_one(name: str, args, calib_root: Path, onnx_dir: Path, out_dir: Path,
                only_one: bool) -> bool:
    from rknn.api import RKNN

    spec = SPECS[name]
    onnx_path = onnx_dir / spec["onnx"]
    # 输出文件名后缀跟随目标平台（rk3566 与 rk3568 NPU 同代，沿用 rk3568 后缀）
    target_suffix = "rk3576" if args.target == "rk3576" else "rk3568"
    out_path = out_dir / f"{spec['rknn']}_{target_suffix}.rknn"
    if not onnx_path.exists():
        print(f"[{name}] 找不到 ONNX: {onnx_path}")
        return False
    ds = None
    if not args.no_quant:
        ds = _dataset(args.calib if only_one else None, spec["calib"], calib_root, out_dir)
        if ds is None:
            print(f"[{name}] 找不到校准集 {calib_root / spec['calib']}，"
                  f"先用 make_calib.py 生成，或加 --no-quant 试转")
            return False

    print(f"[{name}] {onnx_path.name} -> {out_path.name}  target={args.target}  "
          f"{'不量化' if args.no_quant else 'INT8'}", flush=True)
    rknn = RKNN(verbose=args.verbose)
    try:
        try:
            ret = rknn.config(
                mean_values=[spec["mean"]],
                std_values=[spec["std"]],
                target_platform=args.target,
            )
        except Exception as exc:
            print(f"[{name}] config 失败: {exc}")
            if args.target == "rk3568":
                print("  提示：部分 rknn-toolkit2 版本用 rk3566 表示该 NPU，可加 --target rk3566 重试")
            return False
        if ret != 0:
            print(f"[{name}] config 失败({ret})；若平台名不被支持可尝试 --target rk3566")
            return False
        ret = rknn.load_onnx(model=str(onnx_path))
        if ret != 0:
            print(f"[{name}] load_onnx 失败({ret})")
            return False
        ret = rknn.build(do_quantization=not args.no_quant,
                         dataset=str(ds) if ds else None)
        if ret != 0:
            print(f"[{name}] build 失败({ret})，看上面的 build 日志")
            return False
        out_path.parent.mkdir(parents=True, exist_ok=True)
        ret = rknn.export_rknn(str(out_path))
        if ret != 0:
            print(f"[{name}] export_rknn 失败({ret})")
            return False
        print(f"[{name}] 生成 {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)", flush=True)
        if args.verify:
            try:
                ret = rknn.init_runtime()
                if ret != 0:
                    print(f"[{name}] init_runtime 失败({ret})，跳过模拟器验证")
                else:
                    outs = rknn.inference(inputs=[_dummy_input(name, onnx_dir)])
                    shapes = [tuple(np.asarray(o).shape) for o in (outs or [])]
                    print(f"[{name}] 模拟器推理成功，输出形状: {shapes}")
            except Exception as exc:
                print(f"[{name}] 模拟器验证失败（不影响板端使用）: {exc}")
        return True
    finally:
        rknn.release()


def main() -> None:
    ap = argparse.ArgumentParser(description="把 ONNX 转成 RK3568 .rknn（rknn-toolkit2）")
    ap.add_argument("--model", default="all", help="all 或逗号分隔：det,plate_det,plate_rec")
    ap.add_argument("--all", action="store_true", help="等价于 --model all")
    ap.add_argument("--onnx-dir", default=str(ROOT / "models" / "rknn"))
    ap.add_argument("--out-dir", default=str(ROOT / "models" / "rknn"))
    ap.add_argument("--calib-root", default=str(ROOT / "models" / "rknn" / "calib"))
    ap.add_argument("--calib", default=None,
                    help="仅单个模型时可用：指定图片目录 / dataset.txt / 单张图")
    ap.add_argument("--target", default="rk3568", help="目标平台，默认 rk3568（个别版本用 rk3566）")
    ap.add_argument("--no-quant", action="store_true", help="不量化（FP16/FP），用于排查精度问题")
    ap.add_argument("--verify", action="store_true", help="转完用 PC 模拟器跑一次推理检查输出")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    try:
        import rknn.api  # noqa: F401
    except Exception as exc:
        raise SystemExit(
            "当前 Python 无法导入 rknn-toolkit2（from rknn.api import RKNN）。\n"
            "请在 Ubuntu x86_64 上安装：pip install rknn-toolkit2==2.3.2（Python 3.8-3.11），"
            f"再运行本脚本。原始错误: {exc}"
        )

    labels = ["det", "plate_det", "plate_rec"] if (args.all or args.model == "all") else [
        s.strip() for s in args.model.split(",") if s.strip()
    ]
    for item in labels:
        if item not in SPECS:
            raise SystemExit(f"未知模型: {item}（可选 det / plate_det / plate_rec）")
    if args.calib and len(labels) != 1:
        raise SystemExit("--calib 只能配合单个 --model 使用；多模型请用 --calib-root 目录结构")

    onnx_dir = _resolve(args.onnx_dir)
    out_dir = _resolve(args.out_dir)
    calib_root = _resolve(args.calib_root)
    out_dir.mkdir(parents=True, exist_ok=True)

    ok = 0
    for item in labels:
        if convert_one(item, args, calib_root, onnx_dir, out_dir, len(labels) == 1):
            ok += 1
    print(f"完成 {ok}/{len(labels)} 个模型。把 {out_dir} 下的 .rknn 和 *.meta.json 拷到 RK3568 板端"
          f" models/rknn/ 即可。")
    if ok != len(labels):
        sys.exit(1)


if __name__ == "__main__":
    main()
