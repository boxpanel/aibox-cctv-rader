# -*- coding: utf-8 -*-
"""C++ Tracker Core 离线 Golden Test：生成确定性检测序列 + Python 版跟踪基准。

用法：
  python tools/tracker_golden.py --out-dir _probe/golden
  # 再用 MSVC/g++ 编译 tools/tracker_core_harness.cpp，对同一输入生成 C++ 输出：
  tracker_core_harness _probe/golden/input.txt _probe/golden/cpp.txt
  python tools/tracker_golden.py --compare _probe/golden/expected.txt _probe/golden/cpp.txt

覆盖场景：匀速/加减速/静止再启动、检测抖动与尺寸变化、遮挡漏检后重连、低分框续接、
重复框查重、跨类投票、非车辆目标、出画失活、长时间丢失回收、批量丢帧后 KF 重置。
"""
from __future__ import annotations

import argparse
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def build_scenario():
    """返回 [(now, ts, [(cls, bbox, conf, label, source), ...]), ...]。"""
    frames = []
    ts = 1000.0
    dt = 1.0 / 60.0
    for i in range(600):
        ts = 1000.0 + i * dt
        now = ts + 0.02
        dets = []
        # car1：斜向匀速 + 小幅检测抖动 + 缓慢变大
        if i < 560:
            x = 120.0 + i * 2.1 + 1.5 * math.sin(i * 0.7)
            y = 420.0 - i * 0.15 + 1.2 * math.sin(i * 0.31 + 1.0)
            w = 120.0 + i * 0.08 + 2.0 * math.sin(i * 0.53)
            h = 90.0 + i * 0.06 + 1.6 * math.sin(i * 0.47 + 0.4)
            conf = 0.92 - 0.03 * (i % 7 == 0)
            dets.append(("car", [x, y, w, h], conf, "汽车", "coco"))
            # 每隔 40 帧额外输出一个与 car1 高度重叠的重复框（应被查重过滤）
            if i % 40 == 17 and i > 30:
                dets.append(("car", [x + 2.0, y + 1.0, w * 0.96, h * 0.97], 0.95, "汽车", "coco"))
        # car2：前 150 帧运动，150~300 帧静止（含抖动，触发静止锁），之后再起步
        if 10 <= i < 580:
            if i < 150:
                x2 = 900.0 - (i - 10) * 3.0
            elif i < 300:
                x2 = 480.0 + 1.8 * math.sin(i * 0.9)
            else:
                x2 = 480.0 - (i - 300) * 2.4
            y2 = 300.0 + 1.0 * math.sin(i * 0.37)
            w2 = 140.0 + 1.5 * math.sin(i * 0.61)
            h2 = 105.0 + 1.2 * math.sin(i * 0.43)
            cls2 = "truck" if (i % 23 == 0) else "car"
            dets.append((cls2, [x2, y2, w2, h2], 0.88, "卡车" if cls2 == "truck" else "汽车", "coco"))
        # car3：60 帧入画，250 帧起被遮挡约 0.3s 后重连；部分帧掉到低分
        if 60 <= i < 500 and not (250 <= i < 268):
            x3 = 1500.0 - (i - 60) * 1.4
            y3 = 620.0 + 0.8 * math.sin(i * 0.29)
            conf3 = 0.30 if (i % 31 in (3, 4)) else 0.80
            dets.append(("car", [x3, y3, 110.0 + 0.5 * math.sin(i * 0.5), 82.0], conf3, "汽车", "coco"))
        # 远景小车：宽 70，测试小框外推档位与失活窗口
        if 120 <= i < 360:
            dets.append(("car", [300.0 + i * 0.6, 150.0 + 0.3 * math.sin(i * 0.7), 70.0, 52.0],
                         0.62, "汽车", "coco"))
        # 非车辆固定目标：闪几帧后消失，测试非车辆确认时长与隐藏窗口
        if 200 <= i < 228:
            dets.append(("traffic_light", [1780.0, 60.0, 22.0, 48.0], 0.7,
                         "红绿灯", "coco"))
        # 出画目标：第 380 帧从右边缘驶出
        if 300 <= i < 420:
            dets.append(("car", [1650.0 + (i - 300) * 2.2, 500.0, 118.0, 88.0],
                         0.85, "汽车", "coco"))
        # 批量丢帧：400~405 帧全部无检测，测试漏检/失活/间隙重建
        if 400 <= i < 406:
            dets = []
        frames.append((now, ts, dets))
    return frames


def run_python_golden(frames):
    from app import tracker as tracker_mod
    tr = tracker_mod.Tracker(frame_size=(1920.0, 1080.0))
    out = []
    for idx, (now, ts, raw) in enumerate(frames):
        dets = []
        for cls, bbox, conf, label, source in raw:
            dets.append({
                "cls": cls, "bbox": list(bbox), "conf": float(conf),
                "label": label, "source": source,
            })
        tr.update(dets, now, ts)
        q = tr.quality_totals()
        out.append(f"F {idx} {tr._frame_dt!r}")
        for tid in sorted(tr.tracks):
            t = tr.tracks[tid]
            out.append("T " + " ".join([
                str(tid),
                repr(float(t.bbox[0])), repr(float(t.bbox[1])),
                repr(float(t.bbox[2])), repr(float(t.bbox[3])),
                repr(float(t.vel[0])), repr(float(t.vel[1])),
                "1" if t.active else "0",
                "1" if t.confirmed else "0",
                str(t.hits), str(t.frames),
                repr(float(t.detect_ts)), repr(float(t.last_seen)),
                repr(float(t.first_seen)),
                "1" if t._static else "0",
                repr(float(t.px_scale)), repr(float(t.frame_dt)),
                repr(float(t.vel_ts)), t.cls,
            ]))
            for qdt in (0.0, 0.05, 0.12):
                qts = ts + qdt
                pb = t.predict_bbox(qts)
                out.append("P " + " ".join([
                    str(tid), repr(float(qts)),
                    repr(float(pb[0])), repr(float(pb[1])),
                    repr(float(pb[2])), repr(float(pb[3])),
                ]))
        out.append("Q " + " ".join([
            repr(float(q["lag_sum"])), str(int(q["lag_n"])),
            repr(float(q["jit_sum"])), str(int(q["jit_n"])),
            str(int(q["hide_n"])), str(int(q["new_n"])), str(int(q["veh_n"])),
        ]))
    return "\n".join(out) + "\n"


def write_input(frames, path):
    lines = []
    for idx, (now, ts, raw) in enumerate(frames):
        lines.append(f"F {idx} {now!r} {ts!r} 0.0 0.0")
        for cls, bbox, conf, label, source in raw:
            src = source if source else "-"
            lines.append("D " + " ".join([
                cls, repr(float(bbox[0])), repr(float(bbox[1])),
                repr(float(bbox[2])), repr(float(bbox[3])),
                repr(float(conf)), src,
            ]))
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def compare(path_a, path_b, tol=1e-6):
    with open(path_a, encoding="utf-8") as f:
        a = f.read().splitlines()
    with open(path_b, encoding="utf-8") as f:
        b = f.read().splitlines()
    if len(a) != len(b):
        print(f"行数不一致: {len(a)} vs {len(b)}")
        return 1
    max_abs = 0.0
    max_rel = 0.0
    mismatches = 0
    for i, (la, lb) in enumerate(zip(a, b)):
        pa = la.split()
        pb = lb.split()
        if len(pa) != len(pb) or (pa and pa[0] != pb[0]):
            print(f"第 {i + 1} 行结构不一致:\n  A: {la}\n  B: {lb}")
            mismatches += 1
            if mismatches >= 10:
                break
            continue
        for k, (xa, xb) in enumerate(zip(pa, pb)):
            if xa == xb:
                continue
            try:
                va, vb = float(xa), float(xb)
            except ValueError:
                print(f"第 {i + 1} 行字段 {k} 不一致: {xa!r} vs {xb!r}")
                mismatches += 1
                break
            d = abs(va - vb)
            r = d / max(1.0, abs(va), abs(vb))
            max_abs = max(max_abs, d)
            max_rel = max(max_rel, r)
            if d > tol and r > tol:
                print(f"第 {i + 1} 行字段 {k} 超差: A={va!r} B={vb!r} diff={d:.3g}")
                mismatches += 1
                break
        if mismatches >= 10:
            break
    if mismatches:
        print(f"FAIL: {mismatches} 处不一致（max_abs={max_abs:.3g}, max_rel={max_rel:.3g}）")
        return 1
    print(f"PASS: {len(a)} 行一致（max_abs={max_abs:.3g}, max_rel={max_rel:.3g}）")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="_probe/golden")
    ap.add_argument("--compare", nargs=2, default=None)
    args = ap.parse_args()
    if args.compare:
        sys.exit(compare(args.compare[0], args.compare[1]))
    os.makedirs(args.out_dir, exist_ok=True)
    frames = build_scenario()
    in_path = os.path.join(args.out_dir, "input.txt")
    exp_path = os.path.join(args.out_dir, "expected.txt")
    write_input(frames, in_path)
    golden = run_python_golden(frames)
    with open(exp_path, "w", encoding="utf-8") as f:
        f.write(golden)
    print(f"wrote {in_path} / {exp_path} ({len(frames)} frames)")


if __name__ == "__main__":
    main()
