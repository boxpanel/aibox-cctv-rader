// -*- coding: utf-8 -*-
// C++ Tracker Core 的 pybind11 绑定（rk_fast_det 扩展与本地 Golden Test 共用）。
#pragma once

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <string>
#include <vector>

#include "tracker_core.h"

namespace ftcore_py {

namespace py = pybind11;

inline std::string read_cls_obj(PyObject* obj) {
    if (!obj || obj == Py_None) return std::string();
    if (PyUnicode_Check(obj)) {
        const char* s = PyUnicode_AsUTF8(obj);
        return s ? std::string(s) : std::string();
    }
    py::object o = py::reinterpret_borrow<py::object>(obj);
    return py::str(o).cast<std::string>();
}

inline void read_bbox_obj(PyObject* obj, double out[4]) {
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

inline std::vector<ftcore::Det> read_dets(py::list dets) {
    Py_ssize_t n = PyList_GET_SIZE(dets.ptr());
    std::vector<ftcore::Det> out;
    out.reserve((size_t)n);
    for (Py_ssize_t i = 0; i < n; i++) {
        PyObject* d = PyList_GET_ITEM(dets.ptr(), i);
        if (!PyDict_Check(d)) throw std::runtime_error("det is not dict");
        ftcore::Det m;
        m.cls = read_cls_obj(PyDict_GetItemString(d, "cls"));
        read_bbox_obj(PyDict_GetItemString(d, "bbox"), m.b);
        PyObject* c = PyDict_GetItemString(d, "conf");
        if (c && c != Py_None) {
            double v = PyFloat_AsDouble(c);
            if (v == -1.0 && PyErr_Occurred()) throw py::error_already_set();
            m.conf = v;
        }
        PyObject* s = PyDict_GetItemString(d, "source");
        if (s && s != Py_None) m.source = read_cls_obj(s);
        out.push_back(std::move(m));
    }
    return out;
}

inline py::dict core_update(ftcore::TrackerCore& core, py::list dets_obj,
                            double now, double ts, double cam_x,
                            double cam_y, bool motion_on) {
    auto D = read_dets(dets_obj);
    auto res = core.update(D, now, ts, cam_x, cam_y, motion_on);
    py::dict out;
    py::list pairs;
    for (const auto& p : res.pairs) {
        pairs.append(py::make_tuple(p.first, p.second));
    }
    py::list created;
    for (const auto& p : res.created) {
        created.append(py::make_tuple(p.first, p.second));
    }
    py::list dedup;
    for (const auto& p : res.dedup) {
        dedup.append(py::make_tuple(p.first, p.second));
    }
    py::list removed;
    for (int64_t tid : res.removed) removed.append(py::int_(tid));
    py::list states;
    for (const auto& t : res.states) {
        states.append(py::make_tuple(
            t.id, t.bbox[0], t.bbox[1], t.bbox[2], t.bbox[3],
            t.vel[0], t.vel[1], t.active, t.confirmed, t.hits, t.frames,
            t.detect_ts, t.last_seen, t.first_seen, t.static_lock,
            t.px_scale, t.frame_dt, t.vel_ts, t.cls,
            t.kf_w.vel, t.kf_h.vel));
    }
    out["pairs"] = pairs;
    out["created"] = created;
    out["dedup"] = dedup;
    out["removed"] = removed;
    out["states"] = states;
    out["frame_dt"] = res.frame_dt;
    return out;
}

inline py::list core_predict(const ftcore::TrackerCore& core, int64_t tid,
                             double ts, double shx, double shy,
                             bool has_shift) {
    auto b = core.predict_bbox(tid, ts, shx, shy, has_shift);
    py::list out(4);
    for (int k = 0; k < 4; k++) out[(py::ssize_t)k] = py::float_(b[(size_t)k]);
    return out;
}

inline py::dict core_quality(const ftcore::TrackerCore& core) {
    auto q = core.quality_totals();
    py::dict out;
    out["lag_sum"] = q.lag_sum;
    out["lag_n"] = q.lag_n;
    out["jit_sum"] = q.jit_sum;
    out["jit_n"] = q.jit_n;
    out["hide_n"] = q.hide_n;
    out["new_n"] = q.new_n;
    out["veh_n"] = q.veh_n;
    return out;
}

inline void bind_tracker_core(py::module_& m) {
    py::class_<ftcore::TrackerCore>(m, "TrackerCore")
        .def(py::init<double, double, double, int, double, double, double,
                      double, double, bool>(),
             py::arg("iou_thr") = 0.3, py::arg("high_thr") = 0.45,
             py::arg("low_iou_thr") = 0.15, py::arg("confirm_hits") = 3,
             py::arg("frame_w") = 0.0, py::arg("frame_h") = 0.0,
             py::arg("max_lost") = 4.0, py::arg("q_pos") = 2500.0,
             py::arg("r_pos") = 25.0, py::arg("cmc_enabled") = true)
        .def("set_kf_params", &ftcore::TrackerCore::set_kf_params,
             py::arg("q_pos"), py::arg("r_pos"))
        .def("apply_kf_params", &ftcore::TrackerCore::apply_kf_params)
        .def("set_frame_size", &ftcore::TrackerCore::set_frame_size,
             py::arg("w"), py::arg("h"))
        .def("set_cls", &ftcore::TrackerCore::set_cls,
             py::arg("tid"), py::arg("cls"))
        .def("update", &core_update,
             py::arg("dets"), py::arg("now"), py::arg("ts"),
             py::arg("cam_x") = 0.0, py::arg("cam_y") = 0.0,
             py::arg("motion_on") = false)
        .def("predict_bbox", &core_predict,
             py::arg("tid"), py::arg("ts"), py::arg("shx") = 0.0,
             py::arg("shy") = 0.0, py::arg("has_shift") = false)
        .def("quality_totals", &core_quality)
        .def("has", &ftcore::TrackerCore::has)
        .def_property_readonly("frame_dt", &ftcore::TrackerCore::frame_dt)
        .def_property_readonly("track_count", &ftcore::TrackerCore::track_count);
}

}  // namespace ftcore_py
