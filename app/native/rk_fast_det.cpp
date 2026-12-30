// pybind11 扩展：rk_fast_det（Rockchip NPU 零拷贝检测后端）
// 仅暴露初始化配置、推包/推帧、统一输出协议 get_latest_boxes() 与快照/统计；
// 不把 OpenCV / PIL / numpy 引入底层，每帧只回传几十字节坐标。
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstring>
#include <string>
#include <vector>

#include "fastdet.h"

namespace py = pybind11;

namespace {

class DetectorBackend {
public:
    DetectorBackend(const std::string& model_path, int src_w, int src_h, float conf,
                    int crop_x, int crop_y, int crop_w, int crop_h,
                    int npu_cores, const std::string& profile) {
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
};

}  // namespace

PYBIND11_MODULE(rk_fast_det, m) {
    m.doc() = "Rockchip NPU zero-copy detector backend (MPP + RGA + RKNN + C++ post)";
    py::class_<DetectorBackend>(m, "DetectorBackend")
        .def(py::init<const std::string&, int, int, float, int, int, int, int, int,
                      const std::string&>(),
             py::arg("model_path"), py::arg("src_w"), py::arg("src_h"), py::arg("conf"),
             py::arg("crop_x") = 0, py::arg("crop_y") = 0,
             py::arg("crop_w") = 0, py::arg("crop_h") = 0,
             py::arg("npu_cores") = 1,
             py::arg("profile") = "npu_single_balanced")
        .def("push_frame", &DetectorBackend::push_frame,
             py::arg("data"), py::arg("pts_ms"), py::arg("key") = false)
        .def("feed", &DetectorBackend::push_frame,
             py::arg("data"), py::arg("pts_ms"), py::arg("key") = false)
        .def("get_latest_boxes", &DetectorBackend::get_latest_boxes,
             py::arg("timeout_ms") = 0)
        .def("stats", &DetectorBackend::stats)
        .def("request_snapshot", &DetectorBackend::request_snapshot)
        .def("get_snapshot", &DetectorBackend::get_snapshot)
        .def("get_snapshot_near", &DetectorBackend::get_snapshot_near,
             py::arg("want_pts_ms"), py::arg("max_dist_ms") = 120)
        .def("stop", &DetectorBackend::stop)
        .def("close", &DetectorBackend::close)
        .def_property_readonly("profile", &DetectorBackend::profile);
}
