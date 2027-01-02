// pybind11 扩展：rk_fast_det（Rockchip NPU 零拷贝检测后端）
// 仅暴露初始化配置、推包/推帧、统一输出协议 get_latest_boxes() 与快照/统计；
// 不把 OpenCV / PIL / numpy 引入底层，每帧只回传几十字节坐标。
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_set>
#include <utility>
#include <vector>

#include "fastdet.h"
#include "plate_native.h"
#include "tracker_core_pybind.h"

namespace py = pybind11;

namespace {

// 检测框整理使用的类别表与临时结构（DetectorBackend 内联方法会用到，需前置声明）
struct FmtEntry {
    std::string cls;
    std::string label;
    bool keep = false;
    bool vehicle = false;
    double min_conf = -1.0;
    double max_aspect = 0.0;
};

struct FmtDet {
    std::string cls;
    std::string label;
    bool vehicle = false;
    double max_aspect = 0.0;
    double conf = 0.0;
    double x = 0.0, y = 0.0, w = 0.0, h = 0.0;
};

static std::string py_obj_str(PyObject* obj) {
    if (!obj || obj == Py_None) return std::string();
    if (PyUnicode_Check(obj)) {
        const char* s = PyUnicode_AsUTF8(obj);
        return s ? std::string(s) : std::string();
    }
    py::object o = py::reinterpret_borrow<py::object>(obj);
    return py::str(o).cast<std::string>();
}

// 与 Python round(x, N) 对齐（值域正常时 round(x*10^N)/10^N 与 CPython 一致）
static inline double py_round(double v, double scale) {
    return std::nearbyint(v * scale) / scale;
}

static inline double det_iou(const FmtDet& a, const FmtDet& b) {
    double ax1 = a.x, ay1 = a.y, ax2 = a.x + a.w, ay2 = a.y + a.h;
    double bx1 = b.x, by1 = b.y, bx2 = b.x + b.w, by2 = b.y + b.h;
    double x1 = ax1 > bx1 ? ax1 : bx1;
    double y1 = ay1 > by1 ? ay1 : by1;
    double x2 = ax2 < bx2 ? ax2 : bx2;
    double y2 = ay2 < by2 ? ay2 : by2;
    double iw = x2 - x1;
    double ih = y2 - y1;
    if (iw < 0.0) iw = 0.0;
    if (ih < 0.0) ih = 0.0;
    double inter = iw * ih;
    double union_ = a.w * a.h + b.w * b.h - inter;
    return union_ > 0.0 ? inter / union_ : 0.0;
}

static inline double det_containment(const FmtDet& a, const FmtDet& b) {
    double ax1 = a.x, ay1 = a.y, ax2 = a.x + a.w, ay2 = a.y + a.h;
    double bx1 = b.x, by1 = b.y, bx2 = b.x + b.w, by2 = b.y + b.h;
    double x1 = ax1 > bx1 ? ax1 : bx1;
    double y1 = ay1 > by1 ? ay1 : by1;
    double x2 = ax2 < bx2 ? ax2 : bx2;
    double y2 = ay2 < by2 ? ay2 : by2;
    double iw = x2 - x1;
    double ih = y2 - y1;
    if (iw < 0.0) iw = 0.0;
    if (ih < 0.0) ih = 0.0;
    double inter = iw * ih;
    double aa = a.w * a.h;
    double bb = b.w * b.h;
    double smaller = aa < bb ? aa : bb;
    return smaller > 0.0 ? inter / smaller : 0.0;
}

class DetectorBackend {
public:
    DetectorBackend(const std::string& model_path, int src_w, int src_h, float conf,
                    int crop_x, int crop_y, int crop_w, int crop_h,
                    int npu_cores, const std::string& profile, int codec) {
        FastDetCfg cfg{};
        cfg.model_path = model_path.c_str();
        cfg.src_w = src_w;
        cfg.src_h = src_h;
        cfg.conf = conf;
        cfg.crop_x = crop_x;
        cfg.crop_y = crop_y;
        cfg.crop_w = crop_w;
        cfg.crop_h = crop_h;
        cfg.npu_cores = npu_cores;
        cfg.profile = profile.c_str();
        cfg.codec = codec;
        char err[512] = {0};
        void* h = nullptr;
        {
            py::gil_scoped_release rel;
            h = fastdet_create(&cfg, err, (int)sizeof(err));
        }
        if (!h) {
            throw std::runtime_error(std::string("fastdet 初始化失败: ") + err);
        }
        handle_ = h;
        src_w_ = src_w;
        src_h_ = src_h;
        profile_ = profile;
    }

    ~DetectorBackend() { close(); }

    void close() {
        void* h = handle_;
        handle_ = nullptr;
        if (h) {
            py::gil_scoped_release rel;
            fastdet_destroy(h);
        }
    }

    int push_frame(py::bytes data, int64_t pts_ms, bool key) {
        if (!handle_) return -1;
        char* buf = nullptr;
        Py_ssize_t len = 0;
        if (PyBytes_AsStringAndSize(data.ptr(), &buf, &len) != 0 || len <= 0) return -1;
        int rc;
        {
            py::gil_scoped_release rel;
            rc = fastdet_feed(handle_, (const uint8_t*)buf, (int)len, pts_ms, key ? 1 : 0);
        }
        return rc;
    }

    py::object get_latest_boxes(int timeout_ms) {
        if (!handle_) return py::none();
        FastDetBox boxes[FASTDET_MAX_BOXES];
        int count = 0;
        int64_t pts = 0;
        int rc;
        {
            py::gil_scoped_release rel;
            rc = fastdet_wait(handle_, timeout_ms, boxes, FASTDET_MAX_BOXES, &count, &pts);
        }
        if (rc <= 0) return py::none();
        last_ready_ms_ = fastdet_last_ready_ms(handle_);
        int n = count < FASTDET_MAX_BOXES ? count : FASTDET_MAX_BOXES;
        py::list items;
        for (int i = 0; i < n; i++) {
            py::tuple b(6);
            b[0] = boxes[i].cls;
            b[1] = boxes[i].score;
            b[2] = boxes[i].x1;
            b[3] = boxes[i].y1;
            b[4] = boxes[i].x2;
            b[5] = boxes[i].y2;
            items.append(b);
        }
        py::tuple out(3);
        out[0] = pts;
        out[1] = items;
        out[2] = count;
        return out;
    }

    // 零拷贝结果视图：C++ 把检测框写进预分配的平铺浮点缓冲（64 框 × 8 字段），
    // Python 侧用 np.frombuffer 一次性映射，每帧只返回整数个数，不再逐框建 tuple。
    // 布局：[x1, y1, x2, y2, score, cls_id, 0, 0]
    int wait_flat(int timeout_ms) {
        last_count_ = -1;
        if (!handle_) return -1;
        FastDetBox boxes[FASTDET_MAX_BOXES];
        int count = 0;
        int64_t pts = 0;
        int rc;
        {
            py::gil_scoped_release rel;
            rc = fastdet_wait(handle_, timeout_ms, boxes, FASTDET_MAX_BOXES, &count, &pts);
        }
        if (rc <= 0) return -1;
        last_ready_ms_ = fastdet_last_ready_ms(handle_);
        int n = count < FASTDET_MAX_BOXES ? count : FASTDET_MAX_BOXES;
        for (int i = 0; i < n; i++) {
            float* p = flat_ + i * 8;
            p[0] = boxes[i].x1;
            p[1] = boxes[i].y1;
            p[2] = boxes[i].x2;
            p[3] = boxes[i].y2;
            p[4] = boxes[i].score;
            p[5] = (float)boxes[i].cls;
            p[6] = 0.0f;
            p[7] = 0.0f;
        }
        last_pts_ = pts;
        last_count_ = n;
        return n;
    }

    int64_t last_pts_ms() const { return last_pts_; }
    int last_count() const { return last_count_; }
    double last_ready_ms() const { return last_ready_ms_; }
    uintptr_t flat_ptr() const { return (uintptr_t)flat_; }

    // ---- 检测结果整理（替代 Python format_edge_preds 的逐框字典/去重/限高） ----
    // 配置类别相关表：names(类id->名)、cn_names、KEEP_CLASSES、MIN_CONF、
    // MAX_ASPECT、VEHICLE_CLASSES、MAX_H_FRAC、WEAK_LIMIT；只初始化一次。
    void configure_format(py::dict names, py::dict cn_names, py::object keep_classes,
                          py::dict min_conf, py::dict max_aspect,
                          py::object vehicle_classes, double max_h_frac, int weak_limit) {
        std::vector<std::pair<int, std::string>> props;
        int max_id = -1;
        for (auto item : names) {
            int cid = item.first.cast<int>();
            std::string nm = py_obj_str(item.second.ptr());
            props.emplace_back(cid, nm);
            if (cid > max_id) max_id = cid;
        }
        fmt_.assign((size_t)(max_id + 1), FmtEntry{});
        for (int i = 0; i <= max_id; i++) fmt_[(size_t)i].cls = std::to_string(i);
        auto in_set = [](py::object& s, const std::string& v) -> bool {
            if (!s || PySet_Check(s.ptr()) == 0) return false;
            PyObject* o = PyUnicode_FromStringAndSize(v.data(), (Py_ssize_t)v.size());
            if (!o) { PyErr_Clear(); return false; }
            int r = PySet_Contains(s.ptr(), o);
            Py_DECREF(o);
            if (r < 0) { PyErr_Clear(); return false; }
            return r == 1;
        };
        for (auto& kv : props) {
            int cid = kv.first;
            if (cid < 0 || cid > max_id) continue;
            FmtEntry& e = fmt_[(size_t)cid];
            e.cls = kv.second;
            e.keep = in_set(keep_classes, e.cls);
            e.vehicle = in_set(vehicle_classes, e.cls);
            PyObject* cn = PyDict_GetItemString(cn_names.ptr(), e.cls.c_str());
            e.label = cn ? py_obj_str(cn) : e.cls;
            PyObject* mc = PyDict_GetItemString(min_conf.ptr(), e.cls.c_str());
            if (mc) {
                e.min_conf = PyFloat_AsDouble(mc);
                if (e.min_conf == -1.0 && PyErr_Occurred()) PyErr_Clear();
            } else {
                e.min_conf = -1.0;
            }
            PyObject* ma = PyDict_GetItemString(max_aspect.ptr(), e.cls.c_str());
            if (ma) {
                e.max_aspect = PyFloat_AsDouble(ma);
                if (e.max_aspect == -1.0 && PyErr_Occurred()) PyErr_Clear();
            } else {
                e.max_aspect = 0.0;
            }
        }
        fmt_max_h_frac_ = max_h_frac;
        fmt_weak_limit_ = weak_limit;
        fmt_ready_ = true;
    }

    py::object format_flat(int w, int h, double conf) {
        if (!fmt_ready_) return py::none();
        int n = last_count_;
        if (n < 0) n = 0;
        if (n > FASTDET_MAX_BOXES) n = FASTDET_MAX_BOXES;
        std::vector<FmtDet> out;
        out.reserve((size_t)n);
        py::list weak_list;
        for (int i = 0; i < n; i++) {
            const float* p = flat_ + i * 8;
            double score = (double)p[4];
            int cid = (int)p[5];
            if (cid < 0 || (size_t)cid >= fmt_.size()) continue;
            const FmtEntry& e = fmt_[(size_t)cid];
            if (!e.keep) continue;
            double x1 = (double)p[0], y1 = (double)p[1];
            double x2 = (double)p[2], y2 = (double)p[3];
            double thr = e.min_conf >= 0.0 ? e.min_conf : conf;
            if (score < thr) {
                if (fmt_weak_limit_ > 0 && w > 0 && h > 0
                        && (int)weak_list.size() < fmt_weak_limit_) {
                    py::dict wd;
                    wd["cls"] = e.cls;
                    wd["conf"] = py_round(score, 1e4);
                    py::list bb(4);
                    bb[0] = py_round(x1 / (double)w, 1e5);
                    bb[1] = py_round(y1 / (double)h, 1e5);
                    bb[2] = py_round((x2 - x1) / (double)w, 1e5);
                    bb[3] = py_round((y2 - y1) / (double)h, 1e5);
                    wd["bbox"] = bb;
                    weak_list.append(wd);
                }
                continue;
            }
            FmtDet d;
            d.cls = e.cls;
            d.label = e.label;
            d.vehicle = e.vehicle;
            d.max_aspect = e.max_aspect;
            d.conf = py_round(score, 1e4);
            d.x = x1;
            d.y = y1;
            d.w = x2 - x1;
            d.h = y2 - y1;
            out.push_back(std::move(d));
        }
        // _dedupe：按 conf 降序稳定排序，保留置信度更高者
        std::stable_sort(out.begin(), out.end(),
                         [](const FmtDet& a, const FmtDet& b) { return a.conf > b.conf; });
        std::vector<FmtDet> kept;
        kept.reserve(out.size());
        for (auto& item : out) {
            bool dup = false;
            for (auto& other : kept) {
                bool same = item.cls == other.cls;
                bool both = item.vehicle && other.vehicle;
                if (!(same || both)) continue;
                double iou_thr = 0.55;
                double con_thr = 0.75;
                if (both) {
                    iou_thr = 0.30;
                    con_thr = 0.50;
                    double wr = std::min(item.w, other.w)
                                / std::max(std::max(item.w, other.w), 1.0);
                    double hr = std::min(item.h, other.h)
                                / std::max(std::max(item.h, other.h), 1.0);
                    if (wr >= 0.6 && hr >= 0.5) {
                        iou_thr = 0.20;
                        con_thr = 0.40;
                    }
                }
                if (det_iou(item, other) >= iou_thr
                        || det_containment(item, other) >= con_thr) {
                    dup = true;
                    break;
                }
            }
            if (!dup) kept.push_back(item);
        }
        py::list out_list;
        for (auto& d : kept) {
            double bx = d.x, by = d.y, bw = d.w, bh = d.h;
            if (d.max_aspect > 0.0 && w > 0 && h > 0 && bw > 0.0 && bh > 0.0) {
                double limit = std::min(d.max_aspect * bw, fmt_max_h_frac_ * (double)h);
                if (bh > limit) {
                    double bottom = by + bh;
                    by = bottom - limit;
                    bh = limit;
                }
            }
            py::dict dd;
            dd["cls"] = d.cls;
            dd["label"] = d.label;
            dd["conf"] = d.conf;
            py::list bb(4);
            bb[0] = bx;
            bb[1] = by;
            bb[2] = bw;
            bb[3] = bh;
            dd["bbox"] = bb;
            dd["source"] = "coco";
            out_list.append(dd);
        }
        return py::make_tuple(out_list, weak_list);
    }

    // 轻量统计：只回传逐帧采样/耗时需要的 11 个数，避免每帧组装 30+ 键 dict
    py::object sample_stats() {
        if (!handle_) return py::none();
        FastDetStats st;
        if (fastdet_stats(handle_, &st) != 0) return py::none();
        py::tuple t(11);
        t[0] = st.frames;
        t[1] = st.inferred;
        t[2] = st.dec_n;
        t[3] = st.rga_ms;
        t[4] = st.wait_free_ms;
        t[5] = st.setio_ms;
        t[6] = st.run_ms;
        t[7] = st.get_ms;
        t[8] = st.post_ms;
        t[9] = st.dec_ms;
        t[10] = st.run_ms + st.post_ms;
        return t;
    }

    py::dict stats() {
        py::dict d;
        if (!handle_) return d;
        FastDetStats st;
        fastdet_stats(handle_, &st);
        d["frames"] = st.frames;
        d["inferred"] = st.inferred;
        d["dropped"] = st.dropped;
        d["bad_frames"] = st.bad_frames;
        d["info_change"] = st.info_change;
        d["no_frame"] = st.no_frame;
        d["no_free"] = st.no_free;
        d["rga_fail"] = st.rga_fail;
        d["feed_err"] = st.feed_err;
        d["busy_banks"] = st.busy_banks;
        d["dec_ms"] = st.dec_ms;
        d["dec_n"] = (double)st.dec_n;
        d["rga_ms"] = st.rga_ms;
        d["run_ms"] = st.run_ms;
        d["get_ms"] = st.get_ms;
        d["post_ms"] = st.post_ms;
        d["setio_ms"] = st.setio_ms;
        d["wait_free_ms"] = st.wait_free_ms;
        d["last_count"] = st.last_count;
        d["in_w"] = st.in_w;
        d["in_h"] = st.in_h;
        d["out_type"] = st.out_type;
        d["out_c"] = st.out_c;
        d["out_n"] = st.out_n;
        d["state"] = st.state;
        d["npu_cores"] = st.npu_cores;
        d["src_w"] = src_w_;
        d["src_h"] = src_h_;
        d["profile"] = profile_;
        d["backend"] = "rockchip_npu";
        return d;
    }

    void request_snapshot() {
        if (handle_) fastdet_request_snapshot(handle_);
    }

    py::object get_snapshot() {
        if (!handle_) return py::none();
        int need = src_w_ * src_h_ * 3 / 2;
        std::vector<uint8_t> buf((size_t)need);
        int w = 0, h = 0;
        int64_t pts = 0;
        int rc;
        {
            py::gil_scoped_release rel;
            rc = fastdet_get_snapshot(handle_, buf.data(), need, &w, &h, &pts);
        }
        if (rc != 1) return py::none();
        py::bytes data((const char*)buf.data(), buf.size());
        py::tuple out(2);
        out[0] = data;
        out[1] = pts;
        return out;
    }

    py::object get_snapshot_near(int64_t want_pts_ms, int64_t max_dist_ms) {
        if (!handle_) return py::none();
        int need = src_w_ * src_h_ * 3 / 2;
        std::vector<uint8_t> buf((size_t)need);
        int w = 0, h = 0;
        int64_t pts = 0;
        int rc;
        {
            py::gil_scoped_release rel;
            rc = fastdet_get_snapshot_near(handle_, want_pts_ms, max_dist_ms,
                                           buf.data(), need, &w, &h, &pts);
        }
        if (rc != 1) return py::none();
        py::bytes data((const char*)buf.data(), buf.size());
        py::tuple out(2);
        out[0] = data;
        out[1] = pts;
        return out;
    }

    // 零拷贝抓帧：返回 (slot, fd, w, h, pts_ms)，fd 为 NV12 环形缓存槽位的 dma-buf，
    // 供 RGA 直接裁剪（不经 Python 整帧拷贝）；用完必须 release_snapshot_fd(slot)。
    py::object grab_snapshot_fd(int64_t want_pts_ms, int64_t max_dist_ms) {
        if (!handle_) return py::none();
        int fd = -1, w = 0, h = 0, slot = -1;
        int64_t pts = 0;
        int rc;
        {
            py::gil_scoped_release rel;
            rc = fastdet_grab_frame_fd(handle_, want_pts_ms, max_dist_ms,
                                       &fd, &w, &h, &pts, &slot);
        }
        if (rc != 1) return py::none();
        py::tuple out(5);
        out[0] = slot;
        out[1] = fd;
        out[2] = w;
        out[3] = h;
        out[4] = pts;
        return out;
    }

    bool retain_snapshot_fd(int slot) {
        if (!handle_) return false;
        int rc;
        {
            py::gil_scoped_release rel;
            rc = fastdet_retain_frame_fd(handle_, slot);
        }
        return rc == 1;
    }

    bool release_snapshot_fd(int slot) {
        if (!handle_) return false;
        int rc;
        {
            py::gil_scoped_release rel;
            rc = fastdet_release_frame_fd(handle_, slot);
        }
        return rc == 0;
    }

    const std::string& profile() const { return profile_; }
    void stop() {
        if (handle_) {
            py::gil_scoped_release rel;
            fastdet_destroy(handle_);
            handle_ = nullptr;
        }
    }

private:
    void* handle_ = nullptr;
    int src_w_ = 0;
    int src_h_ = 0;
    std::string profile_;
    // 预分配共享结果缓冲（2KB，64B 对齐）：Python 初始化时映射一次
    alignas(64) float flat_[FASTDET_MAX_BOXES * 8] = {};
    int64_t last_pts_ = 0;
    int last_count_ = -1;
    double last_ready_ms_ = 0.0;
    std::vector<FmtEntry> fmt_;
    double fmt_max_h_frac_ = 0.75;
    int fmt_weak_limit_ = 50;
    bool fmt_ready_ = false;
};

// ============================================================================
// 跟踪器热路径匹配工具（纯标量计算）
//
// 对应 app/tracker.py 的 _dup_pair/_dup_mask/_dup_matrix 与 _assign：
//   - 输入仍是 Python 侧现成的 det 字典列表 / occupied (cls, bbox) 元组列表 /
//     轨迹预测框与类别列表，不改变跟踪器状态和数据结构；
//   - 提取输入用一次 Python C API 遍历；计算量只有几十~几百微秒，直接持有 GIL
//     算完，避免高频 release/reacquire 在 Python 线程竞争时产生毫秒级等待；
//   - 公式、阈值、稳定排序与贪心顺序与 Python/numpy 实现逐项一致，异常时
//     Python 侧捕获并回退原实现。
// ============================================================================

struct MatchDet {
    std::string cls;
    double b[4] = {0.0, 0.0, 0.0, 0.0};
};

static std::string read_cls(PyObject* obj) {
    if (!obj || obj == Py_None) return std::string();
    if (PyUnicode_Check(obj)) {
        const char* s = PyUnicode_AsUTF8(obj);
        return s ? std::string(s) : std::string();
    }
    py::object o = py::reinterpret_borrow<py::object>(obj);
    return py::str(o).cast<std::string>();
}

static void read_bbox_obj(PyObject* obj, double out[4]) {
    if (!obj) throw std::runtime_error("missing bbox");
    PyObject* seq = PySequence_Fast(obj, "bbox must be a sequence");
    if (!seq) throw py::error_already_set();
    if (PySequence_Fast_GET_SIZE(seq) < 4) {
        Py_DECREF(seq);
        throw std::runtime_error("bbox length < 4");
    }
    for (int k = 0; k < 4; k++) {
        double v = PyFloat_AsDouble(PySequence_Fast_GET_ITEM(seq, k));
        if (v == -1.0 && PyErr_Occurred()) {
            Py_DECREF(seq);
            throw py::error_already_set();
        }
        out[k] = v;
    }
    Py_DECREF(seq);
}

static std::vector<MatchDet> read_dets(py::list dets) {
    Py_ssize_t n = PyList_GET_SIZE(dets.ptr());
    std::vector<MatchDet> out;
    out.reserve((size_t)n);
    for (Py_ssize_t i = 0; i < n; i++) {
        PyObject* d = PyList_GET_ITEM(dets.ptr(), i);
        if (!PyDict_Check(d)) throw std::runtime_error("det is not dict");
        MatchDet m;
        m.cls = read_cls(PyDict_GetItemString(d, "cls"));
        read_bbox_obj(PyDict_GetItemString(d, "bbox"), m.b);
        out.push_back(std::move(m));
    }
    return out;
}

static std::vector<MatchDet> read_occupied(py::list occupied) {
    Py_ssize_t n = PyList_GET_SIZE(occupied.ptr());
    std::vector<MatchDet> out;
    out.reserve((size_t)n);
    for (Py_ssize_t i = 0; i < n; i++) {
        PyObject* item = PyList_GET_ITEM(occupied.ptr(), i);
        PyObject* seq = PySequence_Fast(item, "occupied item must be a sequence");
        if (!seq) throw py::error_already_set();
        if (PySequence_Fast_GET_SIZE(seq) < 2) {
            Py_DECREF(seq);
            throw std::runtime_error("occupied item length < 2");
        }
        MatchDet m;
        m.cls = read_cls(PySequence_Fast_GET_ITEM(seq, 0));
        try {
            read_bbox_obj(PySequence_Fast_GET_ITEM(seq, 1), m.b);
        } catch (...) {
            Py_DECREF(seq);
            throw;
        }
        Py_DECREF(seq);
        out.push_back(std::move(m));
    }
    return out;
}

static std::vector<std::array<double, 4>> read_boxes(py::list boxes) {
    Py_ssize_t n = PyList_GET_SIZE(boxes.ptr());
    std::vector<std::array<double, 4>> out;
    out.reserve((size_t)n);
    for (Py_ssize_t i = 0; i < n; i++) {
        std::array<double, 4> a;
        read_bbox_obj(PyList_GET_ITEM(boxes.ptr(), i), a.data());
        out.push_back(a);
    }
    return out;
}

static std::vector<int64_t> read_ints(py::list lst) {
    Py_ssize_t n = PyList_GET_SIZE(lst.ptr());
    std::vector<int64_t> out;
    out.reserve((size_t)n);
    for (Py_ssize_t i = 0; i < n; i++) {
        long long v = PyLong_AsLongLong(PyList_GET_ITEM(lst.ptr(), i));
        if (v == -1 && PyErr_Occurred()) throw py::error_already_set();
        out.push_back((int64_t)v);
    }
    return out;
}

static std::vector<double> read_floats(py::list lst) {
    Py_ssize_t n = PyList_GET_SIZE(lst.ptr());
    std::vector<double> out;
    out.reserve((size_t)n);
    for (Py_ssize_t i = 0; i < n; i++) {
        double v = PyFloat_AsDouble(PyList_GET_ITEM(lst.ptr(), i));
        if (v == -1.0 && PyErr_Occurred()) throw py::error_already_set();
        out.push_back(v);
    }
    return out;
}

static std::vector<std::string> read_strs(py::list lst) {
    Py_ssize_t n = PyList_GET_SIZE(lst.ptr());
    std::vector<std::string> out;
    out.reserve((size_t)n);
    for (Py_ssize_t i = 0; i < n; i++) out.push_back(read_cls(PyList_GET_ITEM(lst.ptr(), i)));
    return out;
}

static inline bool dup_pair_fast(const std::string& dcls, const double* db,
                                 const std::string& ocls, const double* ob,
                                 const std::unordered_set<std::string>& veh) {
    bool d_veh = veh.find(dcls) != veh.end();
    bool o_veh = veh.find(ocls) != veh.end();
    bool both = d_veh && o_veh;
    if (!(dcls == ocls || both)) return false;
    double dx = db[0], dy = db[1], dw = db[2], dh = db[3];
    double bx = ob[0], by = ob[1], bw = ob[2], bh = ob[3];
    double iou_thr = 0.25;
    double con_thr = 0.45;
    double center_ratio = 0.45;
    double mw = dw > bw ? dw : bw;
    double mh = dh > bh ? dh : bh;
    if (both) {
        double wr_min = dw < bw ? dw : bw;
        double hr_min = dh < bh ? dh : bh;
        double wr = wr_min / (mw > 1.0 ? mw : 1.0);
        double hr = hr_min / (mh > 1.0 ? mh : 1.0);
        if (wr >= 0.6 && hr >= 0.5) {
            iou_thr = 0.20;
            con_thr = 0.40;
            center_ratio = 0.55;
        }
    }
    double dx2 = dx + dw, dy2 = dy + dh;
    double bx2 = bx + bw, by2 = by + bh;
    double iw = (dx2 < bx2 ? dx2 : bx2) - (dx > bx ? dx : bx);
    if (iw > 0.0) {
        double ih = (dy2 < by2 ? dy2 : by2) - (dy > by ? dy : by);
        if (ih > 0.0) {
            double inter = iw * ih;
            double ua = dw * dh + bw * bh - inter;
            if (ua > 0.0 && inter / ua >= iou_thr) return true;
            double da = dw * dh;
            double ba = bw * bh;
            double sm = da < ba ? da : ba;
            if (sm > 0.0 && inter / sm >= con_thr) return true;
        }
    }
    if (both) {
        double cx = (dx + dw * 0.5) - (bx + bw * 0.5);
        double cy = (dy + dh * 0.5) - (by + bh * 0.5);
        double mx = mw > mh ? mw : mh;
        double reach = center_ratio * mx;
        return cx * cx + cy * cy <= reach * reach;
    }
    return false;
}

static py::list tracker_dup_mask(py::list dets_obj, py::list occupied_obj,
                                 const std::unordered_set<std::string>& veh) {
    auto D = read_dets(dets_obj);
    auto O = read_occupied(occupied_obj);
    std::vector<uint8_t> mask(D.size(), 0);
    if (!D.empty() && !O.empty()) {
        // 计算量在几十微秒级，不释放 GIL：频繁 release/reacquire 时其他 Python
        // 线程可能正好持有 GIL，反而让检测线程在回拿 GIL 上等到毫秒级
        for (size_t i = 0; i < D.size(); i++) {
            for (size_t j = 0; j < O.size(); j++) {
                if (dup_pair_fast(D[i].cls, D[i].b, O[j].cls, O[j].b, veh)) {
                    mask[i] = 1;
                    break;
                }
            }
        }
    }
    py::list out((py::ssize_t)mask.size());
    for (size_t i = 0; i < mask.size(); i++) out[(py::ssize_t)i] = py::bool_(mask[i] != 0);
    return out;
}

static py::list tracker_dup_matrix(py::list dets_obj, py::list occupied_obj,
                                   const std::unordered_set<std::string>& veh) {
    auto D = read_dets(dets_obj);
    auto O = read_occupied(occupied_obj);
    std::vector<uint8_t> mat(D.size() * O.size(), 0);
    if (!D.empty() && !O.empty()) {
        size_t m = O.size();
        for (size_t i = 0; i < D.size(); i++) {
            for (size_t j = 0; j < m; j++) {
                if (dup_pair_fast(D[i].cls, D[i].b, O[j].cls, O[j].b, veh)) {
                    mat[i * m + j] = 1;
                }
            }
        }
    }
    size_t m = O.size();
    py::list rows((py::ssize_t)D.size());
    for (size_t i = 0; i < D.size(); i++) {
        py::list row((py::ssize_t)m);
        for (size_t j = 0; j < m; j++) row[(py::ssize_t)j] = py::bool_(mat[i * m + j] != 0);
        rows[(py::ssize_t)i] = row;
    }
    return rows;
}

using AssignResult = std::tuple<std::vector<std::pair<int64_t, int>>,
                                std::vector<int64_t>, std::vector<int>>;

// 新建轨迹阶段的剩余框筛选：先剔除 left_dup 标记的重复框，再依次与已接收框查重
// （规则同 _is_duplicate / dup_pair_fast），返回按原顺序保留的下标。
static std::vector<int> tracker_leftover_accept(py::list dets_obj, py::list left_dup_obj,
                                                const std::unordered_set<std::string>& veh) {
    auto D = read_dets(dets_obj);
    std::vector<int> accepted;
    accepted.reserve(D.size());
    Py_ssize_t m = PyList_GET_SIZE(left_dup_obj.ptr());
    for (size_t i = 0; i < D.size(); i++) {
        if ((Py_ssize_t)i < m) {
            int truth = PyObject_IsTrue(PyList_GET_ITEM(left_dup_obj.ptr(), (Py_ssize_t)i));
            if (truth < 0) throw py::error_already_set();
            if (truth) continue;
        }
        bool dup = false;
        for (int j : accepted) {
            if (dup_pair_fast(D[i].cls, D[i].b, D[(size_t)j].cls, D[(size_t)j].b, veh)) {
                dup = true;
                break;
            }
        }
        if (!dup) accepted.push_back((int)i);
    }
    return accepted;
}

static AssignResult tracker_assign(
        py::list tids_obj, py::list tcls_obj, py::list P_obj, py::list dts_obj,
        py::list dets_obj, double ts, double thr, bool by_distance, double max_gap,
        const std::unordered_set<std::string>& veh) {
    auto tids = read_ints(tids_obj);
    auto tcls = read_strs(tcls_obj);
    auto P = read_boxes(P_obj);
    auto dts = read_floats(dts_obj);
    auto dets = read_dets(dets_obj);
    size_t nt = tids.size();
    size_t nd = dets.size();
    if (tcls.size() != nt || P.size() != nt || dts.size() != nt) {
        throw std::runtime_error("tracker_assign track inputs size mismatch");
    }
    AssignResult res;
    auto& pairs = std::get<0>(res);
    auto& used_t = std::get<1>(res);
    auto& used_d = std::get<2>(res);
    if (nt == 0 || nd == 0) return res;

    struct Cand {
        double score;
        int64_t tid;
        int di;
    };
    std::vector<Cand> cands;
    cands.reserve(nt * nd);
    if (by_distance) {
        for (size_t ti = 0; ti < nt; ti++) {
            double px = P[ti][0], py = P[ti][1], pw = P[ti][2], ph = P[ti][3];
            double gap = ts - dts[ti];
            if (gap < 0.0) gap = 0.0;
            if (gap > max_gap) continue;
            double grow = 1.0 + (gap < 0.25 ? gap : 0.25) * 2.0;
            double pcx = px + pw * 0.5;
            double pcy = py + ph * 0.5;
            const std::string& tcls_i = tcls[ti];
            bool t_veh = veh.find(tcls_i) != veh.end();
            for (size_t di = 0; di < nd; di++) {
                const MatchDet& d = dets[di];
                bool d_veh = veh.find(d.cls) != veh.end();
                if (!(tcls_i == d.cls || (t_veh && d_veh))) continue;
                double dx = d.b[0], dy = d.b[1], dw = d.b[2], dh = d.b[3];
                double pw_max = pw > dw ? pw : dw;
                double ph_max = ph > dh ? ph : dh;
                double pw_min = pw < dw ? pw : dw;
                double ph_min = ph < dh ? ph : dh;
                if (pw_min / (pw_max > 1.0 ? pw_max : 1.0) < 0.5) continue;
                if (ph_min / (ph_max > 1.0 ? ph_max : 1.0) < 0.5) continue;
                double dcx = (dx + dw * 0.5) - pcx;
                double dcy = (dy + dh * 0.5) - pcy;
                double rx = pw_max * 0.45 * grow;
                double ry = ph_max * 0.45 * grow;
                if (dcx > rx || dcx < -rx || dcy > ry || dcy < -ry) continue;
                double nx = dcx / rx;
                double ny = dcy / ry;
                cands.push_back({nx * nx + ny * ny, tids[ti], (int)di});
            }
        }
    } else {
        // 与 tracker.py 保持一致：小矩阵分支只收有重叠的框；大矩阵 numpy 分支
        // 用 max(0) 算交集，thr<=0 时零重叠的同类框也会进候选（实际调用 thr 恒>0）
        bool allow_zero = (thr <= 0.0) && (nt * nd > 400);
        for (size_t ti = 0; ti < nt; ti++) {
            double px = P[ti][0], py = P[ti][1], pw = P[ti][2], ph = P[ti][3];
            double px2 = px + pw;
            double py2 = py + ph;
            double pa = pw * ph;
            const std::string& tcls_i = tcls[ti];
            bool t_veh = veh.find(tcls_i) != veh.end();
            for (size_t di = 0; di < nd; di++) {
                const MatchDet& d = dets[di];
                bool d_veh = veh.find(d.cls) != veh.end();
                if (!(tcls_i == d.cls || (t_veh && d_veh))) continue;
                double dx = d.b[0], dy = d.b[1], dw = d.b[2], dh = d.b[3];
                double dx2 = dx + dw;
                double dy2 = dy + dh;
                double iw = (px2 < dx2 ? px2 : dx2) - (px > dx ? px : dx);
                double ih = (py2 < dy2 ? py2 : dy2) - (py > dy ? py : dy);
                double inter = 0.0;
                if (iw > 0.0 && ih > 0.0) inter = iw * ih;
                else if (!allow_zero) continue;
                double union_ = pa + dw * dh - inter;
                double iou_v = union_ > 0.0 ? inter / union_ : 0.0;
                if (iou_v >= thr) cands.push_back({-iou_v, tids[ti], (int)di});
            }
        }
    }
    std::stable_sort(cands.begin(), cands.end(),
                     [](const Cand& a, const Cand& b) { return a.score < b.score; });
    std::unordered_set<int64_t> ut;
    std::unordered_set<int> ud;
    ut.reserve(nt * 2 + 1);
    ud.reserve(nd * 2 + 1);
    for (const Cand& c : cands) {
        if (ut.find(c.tid) != ut.end() || ud.find(c.di) != ud.end()) continue;
        ut.insert(c.tid);
        ud.insert(c.di);
        pairs.emplace_back(c.tid, c.di);
        used_t.push_back(c.tid);
        used_d.push_back(c.di);
    }
    return res;
}

}  // namespace

PYBIND11_MODULE(rk_fast_det, m) {
    m.doc() = "Rockchip NPU zero-copy detector backend (MPP + RGA + RKNN + C++ post)";
    py::class_<DetectorBackend>(m, "DetectorBackend")
        .def(py::init<const std::string&, int, int, float, int, int, int, int, int,
                      const std::string&, int>(),
             py::arg("model_path"), py::arg("src_w"), py::arg("src_h"), py::arg("conf"),
             py::arg("crop_x") = 0, py::arg("crop_y") = 0,
             py::arg("crop_w") = 0, py::arg("crop_h") = 0,
             py::arg("npu_cores") = 1,
             py::arg("profile") = "npu_single_balanced",
             py::arg("codec") = 0)
        .def("push_frame", &DetectorBackend::push_frame,
             py::arg("data"), py::arg("pts_ms"), py::arg("key") = false)
        .def("feed", &DetectorBackend::push_frame,
             py::arg("data"), py::arg("pts_ms"), py::arg("key") = false)
        .def("get_latest_boxes", &DetectorBackend::get_latest_boxes,
             py::arg("timeout_ms") = 0)
        .def("wait_flat", &DetectorBackend::wait_flat,
             py::arg("timeout_ms") = 0)
        .def_property_readonly("last_pts_ms", &DetectorBackend::last_pts_ms)
        .def_property_readonly("last_count", &DetectorBackend::last_count)
        .def_property_readonly("last_ready_ms", &DetectorBackend::last_ready_ms)
        .def_property_readonly("flat_ptr", &DetectorBackend::flat_ptr)
        .def("configure_format", &DetectorBackend::configure_format,
             py::arg("names"), py::arg("cn_names"), py::arg("keep_classes"),
             py::arg("min_conf"), py::arg("max_aspect"), py::arg("vehicle_classes"),
             py::arg("max_h_frac"), py::arg("weak_limit"))
        .def("format_flat", &DetectorBackend::format_flat,
             py::arg("w"), py::arg("h"), py::arg("conf"))
        .def("sample_stats", &DetectorBackend::sample_stats)
        .def("stats", &DetectorBackend::stats)
        .def("request_snapshot", &DetectorBackend::request_snapshot)
        .def("get_snapshot", &DetectorBackend::get_snapshot)
        .def("get_snapshot_near", &DetectorBackend::get_snapshot_near,
             py::arg("want_pts_ms"), py::arg("max_dist_ms") = 120)
        .def("grab_snapshot_fd", &DetectorBackend::grab_snapshot_fd,
             py::arg("want_pts_ms"), py::arg("max_dist_ms") = 120)
        .def("retain_snapshot_fd", &DetectorBackend::retain_snapshot_fd, py::arg("slot"))
        .def("release_snapshot_fd", &DetectorBackend::release_snapshot_fd, py::arg("slot"))
        .def("stop", &DetectorBackend::stop)
        .def("close", &DetectorBackend::close)
        .def_property_readonly("profile", &DetectorBackend::profile);
    m.def("tracker_assign", &tracker_assign,
          py::arg("tids"), py::arg("track_cls"), py::arg("pred_boxes"),
          py::arg("detect_ts"), py::arg("dets"), py::arg("ts"), py::arg("thr"),
          py::arg("by_distance") = false,
          py::arg("max_gap") = 0.25,
          py::arg("vehicle_classes"));
    m.def("tracker_dup_mask", &tracker_dup_mask,
          py::arg("dets"), py::arg("occupied"), py::arg("vehicle_classes"));
    m.def("tracker_dup_matrix", &tracker_dup_matrix,
          py::arg("dets"), py::arg("occupied"), py::arg("vehicle_classes"));
    m.def("tracker_leftover_accept", &tracker_leftover_accept,
          py::arg("dets"), py::arg("left_dup"), py::arg("vehicle_classes"));
    ftcore_py::bind_tracker_core(m);

    m.def("crop_nv12_fd_bgr", &plate_native::crop_nv12_fd_bgr,
          py::arg("fd"), py::arg("sw"), py::arg("sh"),
          py::arg("sx"), py::arg("sy"), py::arg("cw"), py::arg("ch"));

    py::class_<plate_native::PlateDetectorNative>(m, "PlateDetectorNative")
        .def(py::init<const std::string&, int>(), py::arg("model_path"), py::arg("core_mask") = 1)
        .def("detect_bgr", &plate_native::PlateDetectorNative::detect_bgr,
             py::arg("img"), py::arg("conf") = 0.18f)
        .def("load_nv12_source", &plate_native::PlateDetectorNative::load_nv12_source,
             py::arg("data"), py::arg("w"), py::arg("h"))
        .def("detect_nv12_rect", &plate_native::PlateDetectorNative::detect_nv12_rect,
             py::arg("sx"), py::arg("sy"), py::arg("scw"), py::arg("sch"),
             py::arg("conf") = 0.18f)
        .def("detect_nv12_fd", &plate_native::PlateDetectorNative::detect_nv12_fd,
             py::arg("fd"), py::arg("sw"), py::arg("sh"), py::arg("hs"), py::arg("vs"),
             py::arg("sx"), py::arg("sy"), py::arg("scw"), py::arg("sch"),
             py::arg("conf") = 0.18f)
        .def("release", &plate_native::PlateDetectorNative::release)
        .def("close", &plate_native::PlateDetectorNative::release)
        .def_property_readonly("path", &plate_native::PlateDetectorNative::path)
        .def_property_readonly("out_c", &plate_native::PlateDetectorNative::out_c)
        .def_property_readonly("out_n", &plate_native::PlateDetectorNative::out_n);
    py::class_<plate_native::PlateRecognizerNative>(m, "PlateRecognizerNative")
        .def(py::init<const std::string&, int, const std::vector<std::string>&>(),
             py::arg("model_path"), py::arg("core_mask") = 1, py::arg("chars"))
        .def("recognize_bgr", &plate_native::PlateRecognizerNative::recognize_bgr,
             py::arg("img"))
        .def("release", &plate_native::PlateRecognizerNative::release)
        .def("close", &plate_native::PlateRecognizerNative::release)
        .def_property_readonly("path", &plate_native::PlateRecognizerNative::path);
}
