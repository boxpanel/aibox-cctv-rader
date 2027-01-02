# -*- coding: utf-8 -*-
"""视频分析管线：采集、检测、绘制编码、车牌 OCR 各自独立线程，互不阻塞。

线程模型：
- 采集线程（Pipeline 本身）：读流/解码，按源帧率节流，投递最新帧
- 检测线程：YOLO 推理 + 轨迹跟踪，只处理最新帧，落后时自动跳帧
- 渲染线程：画框 + 缩放到显示宽度 + JPEG 编码，始终用最新检测结果
- OCR 线程：车牌识别，独立队列

显示端把标注帧压成 JPEG 经 WebSocket 推送，浏览器用 WebCodecs 异步解码后送进 <video> 播放，
不依赖任何外部转码进程；4K 的帧率上限来自 4K 视频解码本身（约 30fps）。
"""
from __future__ import annotations

import logging
import os
import queue
import statistics
import threading
import time
from collections import deque
from pathlib import Path

import cv2

from . import cloud_sync
from . import radar as radar_mod
from .camera_src import camera_source
from .detector import DET_WEIGHTS, Detector
from .drawing import draw_annotations
from . import encoder as encoder_mod
from .ocr import extract_region, read_plate, read_plate_crop, warmup
from .state import state
from .timing import SegmentTimer, WindowFps
from .tracker import Tracker, plate_stale, project_plate

log = logging.getLogger(__name__)


def _release_fd_ctx(fd_ctx) -> None:
    """归还零拷贝抓帧槽位引用（relay 在 fd_ctx 里带引擎与槽位号，可重复调用无副作用）。"""
    if not fd_ctx:
        return
    try:
        eng = fd_ctx.get("_eng")
        slot = fd_ctx.get("_slot")
        if eng is not None and slot is not None:
            eng.release_snapshot_fd(int(slot))
    except Exception:
        pass
_timer_plate = SegmentTimer("OCR线程")
_timer_detect = SegmentTimer("检测管线")

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

PLATE_GOOD_CONF = 0.6  # 合法车牌达到该置信度后不再重复识别
PLATE_UPLOAD_CONF = 0.9  # 识别置信度低于该值的车牌结果作为难例上传云端
PLATE_VOTES_MAX = 7  # 每条轨迹保留的最近合法读牌次数，用于多帧投票

_detector: Detector | None = None
_detector_lock = threading.Lock()


def get_detector() -> Detector:
    global _detector
    if _detector is None:
        with _detector_lock:
            if _detector is None:
                _detector = Detector()
    return _detector


def reload_detector(weights_path: str | Path | None = None) -> bool:
    """热替换检测模型（云端下发后调用），失败保留旧模型。"""
    return get_detector().reload_model(weights_path or DET_WEIGHTS)


def _plate_rel_from(bbox, quad, ref_bbox):
    """把「取图那一帧」的车牌框换算成相对车辆框的归一化位置 {quad_rel, rel}。

    存归一化比例而不是像素偏移：车辆开近/开远时检测框会缩放，只有按比例
    投影，车牌框才会一直贴在车身上；用固定像素偏移的话，车一靠近框就歪到车外。
    ref_bbox 必须是同一帧的车辆框，否则车辆移动后算出的比例本身就是错的。
    车牌中心落到车身框外（比例超出 [0,1]）说明车辆框被画面边界裁过，比例不可信，
    返回 None 让调用方跳过，避免把车牌钉到车身外。
    """
    vx, vy, vw, vh = (float(v) for v in ref_bbox)
    if vw <= 0 or vh <= 0:
        return None
    # 车辆框被画面边界裁过时，用可见部分占真实尺寸的比例反推真实框，再做归一化
    vx, vy, vw, vh = _uncrop_bbox(vx, vy, vw, vh)
    quad_rel = None
    if quad and len(quad) == 4:
        quad_rel = [[(float(p[0]) - vx) / vw, (float(p[1]) - vy) / vh] for p in quad]
        cu = sum(p[0] for p in quad_rel) / 4
        cv = sum(p[1] for p in quad_rel) / 4
        if not (0.0 <= cu <= 1.0 and 0.0 <= cv <= 1.0):
            return None
        xs = [float(p[0]) for p in quad]
        ys = [float(p[1]) for p in quad]
        # 角点和矩形框始终一起给出：hint 复用与画框都依赖矩形偏移
        bbox = [min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)]
    if not bbox:
        return {"quad_rel": quad_rel, "rel": None}
    px, py, pw, ph = (float(v) for v in bbox)
    ru, rv = (px + pw * 0.5 - vx) / vw, (py + ph * 0.5 - vy) / vh
    if not (0.0 <= ru <= 1.0 and 0.0 <= rv <= 1.0):
        return None
    return {
        "quad_rel": quad_rel,
        "rel": [(px - vx) / vw, (py - vy) / vh, pw / vw, ph / vh],
    }


# 框贴到边界时，可见外接框大约只保住了物体面积的这个比例。
# 0.7 对应「行驶中的车多半只在水平方向露出一部分」；只用来估计被裁掉多少，
# 后续都会被归一化比例吸收，不需要精确。
_CROP_VISIBLE_RATIO = 0.7


def _uncrop_bbox(x, y, w, h, margin=2.0):
    """把贴到画面边界的检测框还原成「完整车身」的估计框。

    检测框贴边意味着目标有一截在画外，框只框住了可见部分。若直接按可见框算
    车牌归一化比例，比例会整体偏大：实测一辆车驶出右侧时 u 从 0.70 跳到 0.97，
    车牌框被顶到画面最右缘，车再回画内又跳回 0.70，画面里就是车牌框忽左忽右。
    这里按面积比例估计每条贴边被裁掉的长度，把框补回完整尺寸后再算比例。
    """
    W, H = state.status.get("width", 0), state.status.get("height", 0)
    if W <= 0 or H <= 0:
        return x, y, w, h
    grow = 1.0 / _CROP_VISIBLE_RATIO - 1.0
    if x <= margin:
        x, w = x - w * grow, w * (1.0 + grow)
    elif x + w >= W - margin:
        w = w * (1.0 + grow)
    if y <= margin:
        y, h = y - h * grow, h * (1.0 + grow)
    elif y + h >= H - margin:
        h = h * (1.0 + grow)
    return x, y, w, h


def _set_plate_bbox(track, bbox, ref_bbox=None, quad=None, rel_info=None) -> None:
    """记录车牌框（整帧坐标），同时缓存相对车辆框的偏移供重试复用和跟踪投影。

    bbox/quad 来自 OCR 取图那一帧，因此偏移必须用同一帧的车辆框 ref_bbox 计算；
    若用当前 track.bbox，OCR 耗时期间车辆已移动，车牌框会整体偏后跟不上车。
    有 4 角点时保存角点相对车辆框左上角的偏移，后续随车辆框整体平移；
    不保存相对宽高的比例——车辆靠近/远离时检测框会缩放，按比例投影会把
    车牌框拉扁、扭曲，看起来像框定在原地。
    rel_info 为 OCR 线程预先换算好的偏移，避免在结果返回时再用已过期的车辆框重算。
    """
    if not bbox and not quad:
        return
    vx, vy, vw, vh = ref_bbox if ref_bbox is not None else track.bbox
    if vw <= 0 or vh <= 0:
        return
    # 车辆框贴到画面边界时，目标有一截在画外，检测框只框住了可见部分。
    # _plate_rel_from 内部会先把贴边框还原成完整车身再算比例，这里不用再特殊处理，
    # 否则会把「车刚好压在画面边缘」时有效的新结果白白丢掉。
    info = rel_info or _plate_rel_from(bbox, quad, (vx, vy, vw, vh))
    if info is None:
        return
    rel = info.get("rel")
    quad_rel = info.get("quad_rel")
    if getattr(track, "plate_rel", None) is None and getattr(track, "plate_quad_rel", None) is None:
        # 首次定位直接落位
        track.plate_rel = rel
        track.plate_quad_rel = quad_rel
        track.plate_rel_target = None
        track.plate_quad_rel_target = None
        track.plate_rel_t = 0.0
    else:
        # 后续重新定位写成目标值，由 tracker.project_plate 按固定速度平滑滑过去，
        # 黄框不会一次跳半个车身，也不会因为限幅卡在旧位置
        track.plate_rel_target = rel
        track.plate_quad_rel_target = quad_rel
    # 记下定位时车辆框尺寸：车身框缩放/宽高比变化超过阈值后车辆视角已变，
    # 归一化位置不再准确，需要重新定位（见 tracker.plate_stale）
    track.plate_ref_w = float(vw)
    track.plate_ref_h = float(vh)
    # 立即按当前车辆框投影，避免结果落地瞬间还在旧位置
    project_plate(track)


def plate_hint_bbox(track):
    """按当前车辆框 + 归一化位置还原车牌框（整帧坐标）；没有定位记录时返回 None。"""
    rel = getattr(track, "plate_rel", None)
    if not rel:
        return None
    vx, vy, vw, vh = track.bbox
    ru, rv, rw, rh = rel
    return [vx + ru * vw, vy + rv * vh, rw * vw, rh * vh]


def plate_hint(track):
    """按当前车辆框还原车牌提示：带 4 角点时返回 {bbox, quad}，否则只返回 bbox。"""
    # 先用当前车辆框重建一次角点，保证 hint 和 bbox 是同一时刻的位置
    project_plate(track)
    bbox = plate_hint_bbox(track)
    if bbox is None:
        return None
    quad = getattr(track, "plate_quad", None)
    if quad:
        return {"bbox": bbox, "quad": [list(p) for p in quad]}
    return bbox


def apply_plate_result(track, result, ref_bbox=None) -> None:
    """保守择优：合法结果覆盖不合法结果，同类结果只接受置信度更高的。

    不做多帧投票；第一次读出的结果可以后续被更清晰帧的结果覆盖。
    ref_bbox 为 OCR 取图那一帧的车辆框，用于准确换算车牌相对位置。
    """
    if not result:
        return
    text = result.get("text") or ""
    rel_info = result.get("_rel")
    # 位置与文字解耦：只要这一轮在最新画面上定位到了车牌，就刷新相对位置。
    # 以前只有文字置信度更高才更新、读不出文字就只在首次记录，车辆驶近/驶远
    # 视角一变，旧位置就一直留在原地，黄框会飘到车顶或车尾外。
    loc_bbox, loc_quad = result.get("bbox"), result.get("quad")
    if (loc_bbox or loc_quad) and not result.get("from_hint"):
        # 读不出文字时只有定位置信度够高才接受，挡掉护栏/反光上的低分误定位
        det_conf = result.get("det_conf")
        has_old_loc = bool(getattr(track, "plate_quad_rel", None) or getattr(track, "plate_rel", None))
        accept_loc = bool(text or det_conf is None or float(det_conf) >= 0.3)
        stale = plate_stale(track)
        if accept_loc and has_old_loc:
            # 已有车牌框时收紧位置刷新：OCR 读不出字（纯检测框）不移动已有黄框，
            # 否则每轮重试都可能把它挪到车身另一处（实测框在车身上来回跳）；
            # 已读出高置信度合法车牌后，新定位必须读出同一车牌才允许挪位置，
            # 避免定位到相邻车辆/反光文字后把车牌框甩到别处。
            # 例外：车身框缩放明显（plate_stale，旧相对位置随视角失效）时，
            # 高置信的纯检测定位也接受，否则黄框会一直停在失效的旧位置。
            if not text:
                accept_loc = bool(stale and det_conf is not None and float(det_conf) >= 0.5)
            elif track.plate_valid and track.plate_conf >= PLATE_GOOD_CONF:
                old_txt = "".join(str(track.plate or "").split()).upper()
                new_txt = "".join(str(text).split()).upper()
                if old_txt and new_txt and old_txt != new_txt:
                    accept_loc = False
        elif accept_loc and not text and det_conf is not None and float(det_conf) < 0.5:
            # 首次定位且没读出文字：要求更高的检测置信度才画黄框
            accept_loc = False
        if accept_loc:
            _set_plate_bbox(track, loc_bbox, ref_bbox, loc_quad, rel_info)
    if not text:
        return
    conf = float(result.get("conf") or 0.0)
    valid = bool(result.get("valid"))
    norm = "".join(str(text).split()).upper()
    old_valid = bool(track.plate_valid)
    old_conf = float(track.plate_conf or 0.0)
    jpeg = result.get("image") or b""
    if not valid:
        # 非法结果只用于尚未有合法结果时占位，且置信度需更高
        if old_valid or (track.plate is not None and conf <= old_conf + 0.02):
            return
        track.plate = text
        track.plate_conf = conf
        track.plate_valid = False
        if jpeg:
            track.plate_jpeg = jpeg
            state.set_plate_image(track.id, jpeg)
        return
    # 合法结果做轨迹级多帧投票：最近若干次有效读牌按置信度求和，分高者胜，
    # 平局取出现次数多者。单帧误读会被后续一致读数票数压下去，避免文字反复跳变。
    votes = getattr(track, "plate_votes", None)
    if votes is None:
        votes = []
        track.plate_votes = votes
    votes.append((norm, conf, text))
    if len(votes) > PLATE_VOTES_MAX:
        del votes[:-PLATE_VOTES_MAX]
    agg: dict = {}
    for v_norm, v_conf, v_raw in votes:
        s, cnt, raw = agg.get(v_norm, (0.0, 0, v_raw))
        agg[v_norm] = (s + v_conf, cnt + 1, v_raw)
    best_norm, (_score, _cnt, best_raw) = max(
        agg.items(), key=lambda kv: (kv[1][0], kv[1][1]))
    best_conf = max(v_conf for v_norm, v_conf, _ in votes if v_norm == best_norm)
    if track.plate_valid and track.plate == best_raw and best_conf <= old_conf + 0.02:
        return
    track.plate = best_raw
    track.plate_conf = best_conf
    track.plate_valid = True
    if jpeg and (best_norm == norm or track.plate_jpeg is None):
        track.plate_jpeg = jpeg
        state.set_plate_image(track.id, jpeg)


class PlateWorker(threading.Thread):
    """独立线程做车牌 OCR，避免阻塞检测主循环造成卡顿。"""

    def __init__(self, sample_sink=None):
        super().__init__(daemon=True, name="plate-ocr")
        self._queue: queue.Queue = queue.Queue(maxsize=12)
        self._pending: set[int] = set()
        self._lock = threading.Lock()
        self._stop = threading.Event()
        # 传入 sample_sink 时把待上报的车牌样本交给外部后台线程处理（中继管线
        # 需要在最高画质帧上重裁车辆再上传，且等待高清关键帧不能阻塞 OCR 线程）；
        # 不传则沿用原逻辑在当前线程直接上报
        self._sample_sink = sample_sink

    def backlog(self) -> int:
        """待处理 OCR 任务数（用于背压：队列积压时不再继续收新任务，避免堆过期裁图）。"""
        try:
            return int(self._queue.qsize())
        except Exception:
            return 0

    def submit(self, track, crop, offset, hint=None, coord_scale: float = 1.0,
               ref_bbox=None, prepare=None) -> None:
        """提交一帧车辆裁图给 OCR。

        coord_scale = 显示坐标 / 裁图帧坐标（检测帧来自低分辨率流时 > 1）：
        hint 与 ref_bbox 都是显示坐标，而 crop/offset 在裁图帧坐标里，
        因此 hint 传进 OCR 前要按比例缩到裁图帧坐标，OCR 结果返回后再放大回显示坐标。
        ref_bbox 为裁图那一帧的车辆框（显示坐标）；不传时用 track.bbox。
        """
        with self._lock:
            if track.id in self._pending:
                return
            self._pending.add(track.id)
        # 记录取图时刻的车辆框：OCR 期间车辆还会移动，车牌相对位置必须以这一帧为准
        ref_bbox = list(ref_bbox) if ref_bbox is not None else list(track.bbox)
        scale = float(coord_scale or 1.0)
        # hint 是“取图这一帧”的车牌框，换算成相对车辆框的偏移；
        # 结果返回时车辆早已开走，不能再按旧偏移直接落到整帧坐标上
        hint_rel = None
        if isinstance(hint, dict):
            hint_bbox, hint_quad = hint.get("bbox"), hint.get("quad")
        else:
            hint_bbox, hint_quad = hint, None
        if hint_bbox:
            hint_rel = _plate_rel_from(hint_bbox, hint_quad, ref_bbox)
        # read_plate_crop 在裁图帧坐标里工作：把 hint 换算到裁图帧坐标
        hint_crop = hint
        if scale != 1.0 and hint is not None:
            if isinstance(hint, dict):
                hb = hint.get("bbox")
                hq = hint.get("quad")
                hint_crop = dict(hint)
                if hb:
                    hint_crop["bbox"] = [float(v) / scale for v in hb]
                if hq:
                    hint_crop["quad"] = [[float(p[0]) / scale, float(p[1]) / scale] for p in hq]
            else:
                hint_crop = [float(v) / scale for v in hint]
        try:
            self._queue.put_nowait(
                (track, crop, offset, hint_crop, ref_bbox, hint_rel, scale, prepare))
        except queue.Full:
            with self._lock:
                self._pending.discard(track.id)
            # OCR 跟不上时任务会被丢弃，多次丢弃会表现为「车牌一直读不出」
            log.debug("车牌 OCR 队列已满，跳过 #%d", track.id)

    def stop(self):
        self._stop.set()

    def run(self):
        while not self._stop.is_set():
            try:
                track, crop, offset, hint, ref_bbox, hint_rel, scale, prepare = \
                    self._queue.get(timeout=0.5)
            except queue.Empty:
                continue
            try:
                need_text = not (track.plate_valid and track.plate_conf >= PLATE_GOOD_CONF)
                # 文字已经够好但车身框尺寸变了很多（hint=None，车牌位置可能漂移）时，
                # 仍要做一次重新定位来刷新黄框位置；此时只定位不识别（省 ~100ms 的
                # CRNN 与预览编码，让运动中车辆的位置刷新更快、少抢 NPU）
                if need_text or hint is None:
                    locate_only = not need_text
                    fd_ctx = None
                    # 4K 主码流帧的下载/裁图推迟到 OCR 线程执行（reformat 4K 约 40~50ms），
                    # 不占用检测线程；裁图失败则跳过本次识别
                    if prepare is not None and crop is None:
                        try:
                            pres = prepare()
                        except Exception:
                            pres = None
                        if pres:
                            if len(pres) >= 4:
                                # 延迟裁图同时更新取图帧的车辆框与车牌提示（按快照时刻外推后）
                                crop, offset, ref_bbox, hint = pres[0], pres[1], pres[2], pres[3]
                            else:
                                crop, offset = pres[0], pres[1]
                            if len(pres) >= 5:
                                fd_ctx = pres[4]
                        else:
                            crop, offset = None, (0, 0)
                        if crop is None or getattr(crop, "size", 0) == 0:
                            _release_fd_ctx(fd_ctx)
                            continue
                    prev_plate = track.plate
                    t0 = time.perf_counter()
                    try:
                        if locate_only:
                            result = read_plate_crop(crop, offset, locate_only=True,
                                                     fd_ctx=fd_ctx)
                        else:
                            result = read_plate_crop(crop, offset, hint=hint, fd_ctx=fd_ctx)
                    finally:
                        # 零拷贝抓帧槽位的引用只在本次识别期间持有，识别一结束立刻归还
                        _release_fd_ctx(fd_ctx)
                    _timer_plate.add("识别", time.perf_counter() - t0)
                    track.ocr_attempts += 1
                    # 裁图帧可能是低分辨率检测流：把 OCR 结果坐标换算回显示坐标
                    if result and scale != 1.0:
                        rb = result.get("bbox")
                        rq = result.get("quad")
                        if rb:
                            result["bbox"] = [float(v) * scale for v in rb]
                        if rq:
                            result["quad"] = [[float(p[0]) * scale, float(p[1]) * scale]
                                              for p in rq]
                    # 结果坐标属于取图那一帧：统一换算成相对车辆框的偏移，
                    # 由 _set_plate_bbox 按车辆当前位置投影，否则车牌框会留在原地不跟车
                    if result:
                        quad = result.get("quad")
                        bbox = result.get("bbox")
                        if quad and len(quad) == 4:
                            rel = _plate_rel_from(bbox, quad, ref_bbox)
                        elif bbox:
                            rel = _plate_rel_from(bbox, None, ref_bbox)
                        else:
                            rel = None
                        result["_rel"] = rel
                    apply_plate_result(track, result, ref_bbox)
                    if locate_only:
                        # 纯位置刷新不是新的读牌样本，不上报云端（省一次上报开销）
                        continue
                    t0 = time.perf_counter()
                    if self._sample_sink is not None:
                        try:
                            from . import plate as plate_mod
                            weak = plate_mod.get_last_weak()
                            located, decoded = plate_mod.get_last_status()
                            self._sample_sink({
                                "track": track,
                                "crop": crop,
                                "result": result,
                                "prev_plate": prev_plate,
                                "weak": weak,
                                "located": located,
                                "decoded": decoded,
                                "conf": float(track.plate_conf or 0.0),
                            })
                        except Exception:
                            pass
                        _timer_plate.add("上报弱检出", time.perf_counter() - t0)
                    else:
                        try:
                            cloud_sync.report_result(
                                track, result, prev_plate=prev_plate, good_conf=PLATE_UPLOAD_CONF
                            )
                        except Exception:
                            pass
                        _timer_plate.add("上报结果", time.perf_counter() - t0)
                        t0 = time.perf_counter()
                        try:
                            from . import plate as plate_mod
                            weak = plate_mod.get_last_weak()
                            located, decoded = plate_mod.get_last_status()
                            cloud_sync.report_plate_detections(
                                crop, weak, located=located, decoded=decoded,
                                conf=float(track.plate_conf or 0.0),
                            )
                        except Exception:
                            pass
                        _timer_plate.add("上报弱检出", time.perf_counter() - t0)
            except Exception as exc:
                log.warning("车牌识别失败 #%d: %s", track.id, exc)
            finally:
                with self._lock:
                    self._pending.discard(track.id)
            self._stop.wait(0.05)


class Pipeline(threading.Thread):
    def __init__(self, source: str, source_type: str, conf: float = 0.35,
                 quality: str = "auto", direct: bool = False):
        super().__init__(daemon=True, name="pipeline")
        self.source = source
        self._open_url = source  # 实际打开的地址（web 源会先经 yt-dlp 解析成视频流直链）
        self.source_type = source_type  # file | rtsp | web | image
        self.conf = conf
        self.quality = quality
        self.direct = direct  # 直通模式：浏览器直接播原画，这里只做检测和坐标推送
        self.max_width = {"auto": 3840, "4k": 3840, "1440p": 2560, "1080p": 1920,
                          "720p": 1280, "480p": 854}.get(quality, 3840)
        self.stop_event = threading.Event()
        self._final_message = "已停止"
        self._start_ts = 0.0

        self._plate_worker = PlateWorker()
        self._plate_worker.start()

        # 采集 -> 检测：单帧最新值（检测落后时自然跳到最新帧）
        self._frame_cond = threading.Condition()
        self._detect_frame = None
        self._detect_seq = 0
        # 采集 -> 渲染：只留 1 帧，渲染忙则丢弃旧帧，避免延迟堆积
        self._render_queue: queue.Queue = queue.Queue(maxsize=1)
        # 检测 -> 渲染：最新检测结果
        self._result_lock = threading.Lock()
        self._latest_tracks: list = []
        self._latest_targets: list = []
        # 当前渲染帧所画检测结果对应的检测时刻，供前端把叠框对齐到播放帧
        self._latest_targets_ts = 0.0
        self._detect_fps = 0.0
        self._detect_fps_win = WindowFps(1.0)
        self._detect_fps_ts = 0.0
        self._detect_thread: threading.Thread | None = None
        self._render_thread: threading.Thread | None = None
        # 源分辨率（检测、标注、坐标都按它算）
        self._src_w = 0
        self._src_h = 0
        # H.264 编码器（按需创建；不可用时退回 JPEG 通道）
        self._h264 = None
        self._h264_failed = False
        # 流程耗时统计（/api/status.pipeline_timing）
        self._timing: dict[str, float] = {}
        self._timing_win: dict[str, deque] = {}
        # 检测视频源参数（/api/status.det_source）
        self._detector = None
        self._src_fps = 30.0

    def _ema_timing(self, key: str, ms: float, alpha: float = 0.2) -> None:
        try:
            v = float(ms)
        except Exception:
            return
        if v != v or v < 0.0 or v > 5000.0:
            return
        old = self._timing.get(key)
        self._timing[key] = v if old is None else old + (v - old) * alpha
        dq = self._timing_win.get(key)
        if dq is None:
            dq = deque(maxlen=120)
            self._timing_win[key] = dq
        dq.append(v)

    def _win_stat(self, key: str):
        """滑动窗口的均值 / p95 / 抖动(标准差)，无样本返回 None。"""
        dq = self._timing_win.get(key)
        if not dq:
            return None
        vs = list(dq)
        mean = sum(vs) / len(vs)
        sv = sorted(vs)
        p95 = sv[min(len(sv) - 1, int(len(sv) * 0.95))]
        std = statistics.pstdev(vs) if len(vs) > 1 else 0.0
        return round(mean, 2), round(p95, 2), round(std, 2)

    def _stat_fields(self, key: str) -> dict:
        ws = self._win_stat(key)
        if ws is None:
            return {"ms": None, "p95": None, "jitter": None}
        mean, p95, jit = ws
        return {"ms": mean, "p95": p95, "jitter": jit}

    def det_source_info(self) -> dict:
        det = self._detector
        ihw = getattr(det, "input_hw", None) or ()
        imgsz = int(getattr(det, "imgsz", 0) or 0)
        mw = int(ihw[1]) if isinstance(ihw, (tuple, list)) and len(ihw) == 2 else imgsz
        mh = int(ihw[0]) if isinstance(ihw, (tuple, list)) and len(ihw) == 2 else imgsz
        return {
            "width": int(self._src_w or 0),
            "height": int(self._src_h or 0),
            "fps": round(float(self._src_fps or 0.0), 1),
            "model_w": mw,
            "model_h": mh,
            "stream": "main",
        }

    def timing_info(self) -> dict:
        """检测/跟踪各段耗时（非中继模式；原生中继在 relay.py 提供更细的引擎分段）。"""
        stages = [
            {"from": "检测帧", "to": "AI 推理", **self._stat_fields("infer_ms")},
            {"from": "推理输出", "to": "跟踪/快照", **self._stat_fields("track_ms")},
        ]
        total_s = self._stat_fields("lag_ms")
        return {
            "available": total_s["ms"] is not None,
            "mode": "py",
            "stages": stages,
            "total_ms": total_s["ms"],
            "total_p95": total_s["p95"],
            "total_jitter": total_s["jitter"],
        }

    def stop(self):
        self.stop_event.set()
        self._plate_worker.stop()

    # ---------- 主流程 ----------
    def run(self):
        self._start_ts = time.time()
        state.set_status(
            running=True, source=self.source, source_type=self.source_type,
            message="模型加载中...", error="", fps=0.0, detect_fps=0.0,
            started_at=self._start_ts, elapsed=0.0,
        )
        cap = None
        try:
            detector = get_detector()
            self._detector = detector
            state.set_status(device=getattr(detector, "device_label", ""))
            state.set_status(message="模型加载中...")
            warmup(block=True)
            state.set_status(message="正在分析")

            if self.source_type == "web":
                # 网页视频链接（如 YouTube）必须先用 yt-dlp 解析成可直接读取的视频流直链；
                # 非中继模式此前直接拿网页 URL 给 FFmpeg 打开，只会访问到网页而打不开视频
                from .stream import resolve_stream
                state.set_status(message="正在解析视频地址...")
                try:
                    url, title, _vcodec = resolve_stream(self.source, self.quality)
                except Exception as exc:
                    raise RuntimeError(f"无法解析网络视频链接：{exc}") from exc
                if not url:
                    raise RuntimeError("无法解析出可播放的视频流地址")
                self._open_url = url
                state.set_status(title=title or "网络视频流", message="正在连接视频流...")

            if self.source_type == "image":
                frame = cv2.imread(self.source)
                if frame is None:
                    raise RuntimeError("无法读取图片文件")
                state.set_status(message="正在分析")
                self._run_image(detector, frame, self._start_ts)
                self._final_message = "图片分析完成"
                return

            if self.source_type == "camera":
                # 浏览器摄像头：前端本地预览并上传 JPEG 帧，这里只跑检测/跟踪/车牌/雷达
                state.set_status(message="等待摄像头画面…")
                self._detect_thread = threading.Thread(
                    target=self._detect_loop, args=(detector,), daemon=True, name="detect")
                self._detect_thread.start()
                self._camera_loop()
                self._final_message = "摄像头已停止"
                return

            state.set_status(message="正在分析")
            # 统一走重试：网络流首次连接经常因为延迟/握手慢直接失败，
            # 只尝试一次会让管线直接退出，页面上什么都不显示
            cap = self._open_retry(self._open_url, 20.0, self.source_type == "rtsp")

            if cap is not None and cap.isOpened():
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            if cap is None or not cap.isOpened():
                raise RuntimeError("无法打开视频源，请检查路径、RTSP 地址或网络视频链接")

            state.set_status(message="正在分析")
            self._detect_thread = threading.Thread(
                target=self._detect_loop, args=(detector,), daemon=True, name="detect")
            self._detect_thread.start()
            # 直通模式下浏览器播的是原画，服务端不画框、不编码，渲染线程不需要
            if not self.direct:
                self._render_thread = threading.Thread(
                    target=self._render_loop, daemon=True, name="render")
                self._render_thread.start()

            self._capture_loop(cap)
            self._final_message = "视频分析完成"
        except Exception as exc:
            log.exception("分析管线异常")
            state.set_status(message="分析异常", error=str(exc))
            self._final_message = "分析异常"
        finally:
            self.stop_event.set()
            self._plate_worker.stop()
            for thread in (self._detect_thread, self._render_thread):
                if thread is not None and thread.is_alive():
                    thread.join(timeout=2)
            if cap is not None:
                cap.release()
            state.set_status(
                running=False,
                message=self._final_message,
                elapsed=round(time.time() - self._start_ts, 1),
            )

    # ---------- 采集线程 ----------
    def _capture_loop(self, cap):
        src_fps = cap.get(cv2.CAP_PROP_FPS)
        if not (5 <= src_fps <= 61):
            src_fps = 30
        self._src_fps = float(src_fps)
        frame_budget = 1.0 / src_fps
        seq = 0

        while not self.stop_event.is_set():
            frame_start = time.time()
            ok, frame = cap.read()
            if not ok:
                if self.direct:
                    # 直通模式下推流/摄像头可能断开，一直等到恢复（stop 会中断）
                    state.set_status(message="视频流中断，正在重连...")
                    cap.release()
                    cap = self._open_retry(self._open_url, None)
                    if cap is None:
                        raise RuntimeError("视频流中断")
                    state.set_status(message="正在分析")
                    continue
                if self.source_type in ("rtsp", "web"):
                    raise RuntimeError("视频流中断")
                break

            frame = self._fit(frame)
            seq += 1

            # 给检测线程最新帧（不等待，检测忙就直接覆盖）
            with self._frame_cond:
                self._detect_frame = frame
                self._detect_seq = seq
                self._frame_cond.notify()

            # 渲染线程要原地画框，必须给独占副本
            self._src_w, self._src_h = frame.shape[1], frame.shape[0]
            if not self._render_queue.full():
                try:
                    self._render_queue.put_nowait(frame.copy())
                except queue.Full:
                    pass

            # 处理快于实时时按源帧率节流，避免视频“快进”
            wait = frame_budget - (time.time() - frame_start)
            if wait > 0:
                time.sleep(wait)

    # ---------- 浏览器摄像头采集 ----------
    def _camera_loop(self):
        """等待前端上传的摄像头帧，有新帧就交给检测线程（不编码、不推流）。"""
        seq = 0
        waiting = True
        still_since = time.time()
        while not self.stop_event.is_set():
            got = camera_source.wait_frame(seq, self.stop_event, 0.2)
            if got is None:
                if not waiting and time.time() - still_since > 1.5:
                    waiting = True
                    state.set_status(message="等待摄像头画面…")
                continue
            seq, frame, _ts = got
            if waiting:
                waiting = False
                state.set_status(message="正在分析")
            still_since = time.time()
            frame = self._fit(frame)
            self._src_w, self._src_h = frame.shape[1], frame.shape[0]
            with self._frame_cond:
                self._detect_frame = frame
                self._detect_seq += 1
                self._frame_cond.notify()

    # ---------- 检测线程 ----------
    def _detect_loop(self, detector: Detector):
        tracker = Tracker()
        # 模拟雷达（同协议）跟随画面车辆：活动车辆轨迹 + 检测器弱检出车辆
        radar_mod.manager.set_live_provider(
            radar_mod.make_track_provider(tracker, lambda: detector.last_weak))
        last_seq = 0

        while not self.stop_event.is_set():
            with self._frame_cond:
                if self._detect_seq == last_seq:
                    self._frame_cond.wait(0.1)
                    continue
                frame = self._detect_frame
                last_seq = self._detect_seq

            now = time.time()
            t_loop = time.perf_counter()
            t0 = time.perf_counter()
            detections = detector.detect(frame, conf=self.conf)
            if tracker.frame_size is None and getattr(frame, "shape", None) is not None:
                tracker.frame_size = (float(frame.shape[1]), float(frame.shape[0]))
            _timer_detect.add("YOLO检测", time.perf_counter() - t0)
            self._ema_timing("infer_ms", (time.perf_counter() - t0) * 1000.0)
            weak = detector.last_weak
            try:
                cloud_sync.report_detections(frame, detections, weak)
            except Exception:
                pass
            t0 = time.perf_counter()
            active = tracker.update(detections, now)
            # 雷达目标按地面位置匹配到活动车辆轨迹，挂上雷达 ID/距离/速度
            try:
                radar_mod.manager.match_tracker(tracker, now)
            except Exception:
                log.debug("雷达匹配失败", exc_info=True)
            self._queue_ocr(frame, tracker, last_seq)
            _timer_detect.add("跟踪+排队", time.perf_counter() - t0)
            self._ema_timing("track_ms", (time.perf_counter() - t0) * 1000.0)
            targets = self._snapshot(tracker, now)
            self._ema_timing("lag_ms", (time.perf_counter() - t_loop) * 1000.0)

            # 真实窗口帧率：窗口内完成检测的帧数 / 窗口真实时长，
            # 不再用 1/dt EWMA（结果脉冲式到达会把瞬时帧率放大到上百）
            fps = self._detect_fps_win.tick()
            self._detect_fps = fps
            self._detect_fps_ts = now

            with self._result_lock:
                self._latest_tracks = list(active)
                self._latest_targets = targets
                self._latest_targets_ts = now

            if self.direct:
                # 直通模式没有渲染线程：检测结果直接进共享状态，附带时间戳供前端对齐
                state.update_frame(None, None, targets, fps, frame.shape[1], frame.shape[0])
                state.set_status(
                    detect_fps=round(fps, 1), fps=round(fps, 1),
                    elapsed=round(now - self._start_ts, 1),
                )

            for tid in [k for k, v in tracker.tracks.items()
                        if not v.active and now - v.last_seen > 60]:
                tracker.tracks.pop(tid, None)

    # ---------- 渲染线程 ----------
    def _render_loop(self):
        fps = 0.0
        last_ts = time.time()

        while not self.stop_event.is_set():
            try:
                frame = self._render_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            with self._result_lock:
                tracks = list(self._latest_tracks)
                targets = list(self._latest_targets)

            now = time.time()
            dt = now - last_ts
            last_ts = now
            if dt > 0:
                inst = 1.0 / dt
                fps = inst if fps == 0 else fps * 0.85 + inst * 0.15

            annotated = draw_annotations(frame, tracks, fps)
            jpeg_viewers, h264_viewers = state.viewers()
            jpeg = self._encode(annotated) if jpeg_viewers else None
            if h264_viewers:
                self._push_h264(annotated, now, fps, det_ts=self._latest_targets_ts)
            state.update_frame(jpeg, None, targets, fps, self._src_w, self._src_h)
            # 检测线程停帧超过 2 秒时显示 0，避免页面一直停在旧帧率
            det_fps = self._detect_fps if now - self._detect_fps_ts < 2.0 else 0.0
            state.set_status(
                elapsed=round(now - self._start_ts, 1),
                detect_fps=round(det_fps, 1),
            )

    def _push_h264(self, frame, ts: float, fps: float, det_ts: float | None = None):
        """按需创建编码器并推送一帧；浏览器不支持时会退回 JPEG 通道，这里不做补偿。"""
        if self._h264_failed or not encoder_mod.available():
            return
        if self._h264 is None:
            h, w = frame.shape[:2]
            h264 = encoder_mod.H264Encoder(w, h, fps or 30.0)
            if h264.ctx is None:
                self._h264_failed = True
                return
            self._h264 = h264
        out = self._h264.encode(frame)
        if out is None:
            return
        data, key, codec = out
        h, w = frame.shape[:2]
        state.push_h264(ts, data, key, {"codec": codec, "w": w, "h": h}, det_ts=det_ts)

    # ---------- 静态图片 ----------
    def _run_image(self, detector: Detector, frame, started: float):
        tracker = Tracker()
        frame = self._fit(frame)
        now = time.time()
        active = tracker.update(detector.detect(frame, conf=self.conf), now)
        self._ocr_now(frame, tracker)
        annotated = draw_annotations(frame, active, 0.0)
        jpeg = self._encode(annotated)
        targets = self._snapshot(tracker, now)
        h, w = frame.shape[:2]
        state.update_frame(jpeg, None, targets, 0.0, w, h)
        state.set_status(elapsed=round(time.time() - started, 1), message="图片分析完成")

    # ---------- 辅助 ----------
    MIN_PLATE_WIDTH = 90  # 1080p 下的最小车辆宽度，4K 按比例放大；过大会漏掉远处车牌
    # 单核 NPU 上 OCR 和整车检测抢同一个核：重试间隔放宽、连续失败线性退避，
    # 每轮只优先提交车身最大的少量车辆
    OCR_RETRY_SEC = 1.5
    OCR_RETRY_BACKOFF = 0.5
    OCR_RETRY_BACKOFF_MAX = 5
    OCR_BATCH = 2
    OCR_MAX_ATTEMPTS = 16

    def _queue_ocr(self, frame, tracker: Tracker, frame_idx: int):
        """流模式：只投递任务，识别在独立线程完成。"""
        width = frame.shape[1]
        step = 6 if width >= 3600 else 3
        if frame_idx % step != 0:
            return
        # 太小/刚识别过的车跳过：太小的车不消耗尝试次数，等开近再识别
        min_width = self.MIN_PLATE_WIDTH * width / 1920
        now = time.time()
        pending = []
        for track in tracker.vehicles_needing_ocr(
            max_attempts=self.OCR_MAX_ATTEMPTS, min_good_conf=PLATE_GOOD_CONF
        ):
            if track.bbox[2] < min_width:
                continue
            attempts = max(0, int(getattr(track, "ocr_attempts", 0) or 0))
            interval = self.OCR_RETRY_SEC * (
                1.0 + self.OCR_RETRY_BACKOFF * min(attempts, self.OCR_RETRY_BACKOFF_MAX)
            )
            if now - track.ocr_last < interval:
                continue
            pending.append(track)
        pending.sort(key=lambda t: t.bbox[2], reverse=True)
        count = 0
        for track in pending:
            crop, offset = extract_region(frame, track.bbox)
            if crop is None:
                continue
            track.ocr_last = now
            hint = None if plate_stale(track) else plate_hint(track)
            self._plate_worker.submit(track, crop, offset, hint)
            count += 1
            if count >= self.OCR_BATCH:
                break

    def _ocr_now(self, frame, tracker: Tracker):
        """图片模式：同步识别一次，保证结果出现在唯一的标注帧里。"""
        min_width = self.MIN_PLATE_WIDTH * frame.shape[1] / 1920
        for track in tracker.vehicles_needing_ocr(
            max_attempts=8, min_good_conf=PLATE_GOOD_CONF
        ):
            if track.bbox[2] < min_width:
                continue
            result = read_plate(frame, track.bbox)
            track.ocr_attempts += 1
            apply_plate_result(track, result)

    def _open_retry(self, source: str, timeout: float | None, rtsp: bool = False):
        """反复尝试打开视频源；timeout 为 None 表示一直等（直通模式下等 MediaMTX 出流）。"""
        low = str(source or "").lower()
        opts: list[str] = []
        if rtsp:
            opts += ["rtsp_transport;tcp", "stimeout;5000000"]
        if low.startswith(("https://", "rtsps://", "rtmps://")):
            # 板端系统 CA 证书包可能偏旧（如缺 Google Trust Services 根证书），导致 FFmpeg 的
            # OpenSSL 报 certificate verify failed；改用 pip 自带较新的 certifi 证书包（仍正常校验证书）
            try:
                if not os.environ.get("SSL_CERT_FILE"):
                    import certifi
                    os.environ["SSL_CERT_FILE"] = certifi.where()
            except Exception:
                pass
        if self.source_type == "web" and low.startswith(("http://", "https://")):
            # 网络视频直链（如 googlevideo）不带 Range 会直接返回 403，这里补齐请求头
            opts.append(
                "headers;Range: bytes=0-\r\n"
                "User-Agent: Mozilla/5.0 (X11) AppleWebKit/537.36 Chrome/124.0 Safari/537.36\r\n"
                "Referer: https://www.youtube.com/\r\n"
            )
        if opts:
            os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "|".join(opts)
        else:
            os.environ.pop("OPENCV_FFMPEG_CAPTURE_OPTIONS", None)
        deadline = time.time() + timeout if timeout else None
        hw_tried = False
        while not self.stop_event.is_set():
            if deadline is not None and time.time() >= deadline:
                break
            if rtsp:
                state.set_status(message="等待视频流...")
            if not hw_tried:
                # RK3568/RK3588 优先用 RKMPP 硬解（VPU），不可用/失败时回退 OpenCV 软解
                hw_tried = True
                try:
                    from . import hwdecode
                    hw = hwdecode.open_hw_capture(source, self.source_type)
                except Exception as exc:
                    log.debug("硬件解码初始化异常: %s", exc)
                    hw = None
                if hw is not None:
                    return hw
            cap = cv2.VideoCapture(source, cv2.CAP_FFMPEG)
            if cap.isOpened():
                return cap
            cap.release()
            time.sleep(0.5)
        return None

    def _fit(self, frame):
        h, w = frame.shape[:2]
        if w > self.max_width:
            scale = self.max_width / w
            frame = cv2.resize(frame, (self.max_width, int(h * scale)), interpolation=cv2.INTER_AREA)
        return frame

    @staticmethod
    def _encode(frame) -> bytes:
        # 4K 全图编码开销大，略降质量换帧率；小画面保持高画质
        quality = 84 if frame.shape[1] >= 3600 else 90
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if not ok:
            raise RuntimeError("图像编码失败")
        return buf.tobytes()

    @staticmethod
    def _snapshot(tracker: Tracker, now: float, active_only: bool = False,
                  max_extrap: float | None = None) -> list[dict]:
        # 未过建轨确认的轨迹（单帧误检）不输出，否则前端会画出一闪而过的框。
        # 失活轨迹只再带 1.5 秒（前端 STALE_HIDE）：再久画面里已经淡没了，
        # 留在每条消息里只是白白拖慢推送。
        # active_only：/ws/targets 只推正在跟踪的目标，旧轨迹不占带宽、也不会
        # 让前端拿一堆凝固的框去猜哪条该画。
        # max_extrap：外推上限，中继推送要跨过一个检测周期，比默认值大。
        if active_only:
            # 只序列化活动目标：to_dict 会做外推（含光流），把大量失活/陈旧轨迹
            # 也算一遍会在密集车流里把快照推送拖到十几毫秒
            if max_extrap is None:
                tracks = [t.to_dict(now) for t in tracker.tracks.values()
                          if t.confirmed and t.active]
            else:
                tracks = [t.to_dict(now, max_extrap) for t in tracker.tracks.values()
                          if t.confirmed and t.active]
        elif max_extrap is None:
            tracks = [t.to_dict(now) for t in tracker.tracks.values()
                      if t.confirmed and (t.active or now - t.last_seen < 1.5)]
        else:
            tracks = [t.to_dict(now, max_extrap) for t in tracker.tracks.values()
                      if t.confirmed and (t.active or now - t.last_seen < 1.5)]
        # 雷达辅助发现：雷达有、摄像头还没检出（或大车远处漏检）的目标投影成候选框；
        # 雷达未启用/未标定时跳过整段（省掉每帧两次遍历全部轨迹与加锁）
        try:
            mgr = radar_mod.manager
            if mgr.snapshot_enabled():
                used_rids = {t.radar_id for t in tracker.tracks.values()
                             if t.active and getattr(t, "radar_id", None) is not None}
                cap = 0.35 if max_extrap is None else min(max_extrap, 0.65)
                tracks.extend(mgr.extra_snapshot(
                    now, used_rids, tracker.frame_size, max_extrap=cap))
        except Exception:
            log.debug("雷达候选目标生成失败", exc_info=True)
        tracks.sort(key=lambda t: (not t["active"], -t["last_seen"]))
        return tracks[:200]


def is_image_path(path: str) -> bool:
    return Path(path).suffix.lower() in IMAGE_EXT
