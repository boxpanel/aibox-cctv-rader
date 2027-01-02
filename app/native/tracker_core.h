// -*- coding: utf-8 -*-
// 跟踪器核心的纯 C++ 实现（无 Python/OpenCV 依赖）。
//
// 与 app/tracker.py 的 Track / AxisKF / Tracker.update 保持逐帧数值等价：
//   - 逐轴常速度卡尔曼（中心/宽高）、尺寸中值滤波与限幅、静止滞回锁；
//   - ByteTrack 两段匹配（活跃→高分 IoU / 距离兜底；活跃→低分；失活找回；剩余框查重建轨）；
//   - 确认去重、失活/出画/回收、自动校准质量累计量；
//   - 类别多帧投票。
// Python 侧 Track 只保留车牌/OCR/雷达等附加字段，热路径数值与轨迹生命周期由本文件负责。
// 该头文件同时被 rk_fast_det.cpp（pybind 扩展）与离线 Golden Test harness 引用。
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <map>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace ftcore {

// ---- 与 app/tracker.py 一致的常量 ----
static constexpr double STALE_SEC = 12.0;
static constexpr double EXTRAP_MAX_SEC = 0.25;
static constexpr double BACK_EXTRAP_MAX_SEC = 0.30;
static constexpr double LOST_HIDE_SEC = 0.12;
static constexpr double LOST_HIDE_FRAMES = 3.0;
static constexpr double LOST_HIDE_SMALL_SEC = 0.16;
static constexpr double LOST_HIDE_SMALL_FRAMES = 4.0;
static constexpr double SPEED_MAX = 1800.0;
static constexpr double BY_DIST_MAX_GAP = 0.25;
static constexpr double LOST_DIST_MAX_GAP = 1.2;
static constexpr int LOST_MATCH_MAX = 40;
static constexpr double EXTRAP_CAP_SMALL_W = 90.0;
static constexpr double EXTRAP_CAP_SMALL_S = 0.15;
static constexpr double EXTRAP_CAP_MID_W = 160.0;
static constexpr double EXTRAP_CAP_MID_S = 0.15;
static constexpr double EXTRAP_CAP_LARGE_W = 260.0;
static constexpr double EXTRAP_CAP_LARGE_S = 0.30;
static constexpr double EXTRAP_EXIT_RATIO = 0.25;

static constexpr double KF_Q_POS_DEF = 2500.0;
static constexpr double KF_R_POS_DEF = 25.0;
static constexpr double KF_Q_SIZE = 600.0;
static constexpr double KF_R_SIZE = 15.0;
static constexpr double KF_VEL_INIT = 1500.0;
static constexpr double KF_SIZE_VEL_INIT = 500.0;
static constexpr double KF_MAX_DT = 0.20;
static constexpr double KF_GATE_RATIO = 0.5;
static constexpr double SIZE_EXTRAP_RATIO = 0.06;
static constexpr double STATIC_SPEED = 18.0;
static constexpr double STATIC_EXIT_SPEED = 36.0;
static constexpr double STATIC_POS_DEADBAND = 2.5;
static constexpr double STATIC_SIZE_DEADBAND = 4.0;
static constexpr double KF_Q_SIZE_STATIC = 60.0;
static constexpr double KF_R_SIZE_STATIC = 80.0;
static constexpr double SIZE_STEP_MAX_PX = 3.5;
static constexpr double SIZE_STEP_MAX_RATIO = 0.015;
static constexpr double SIZE_SHRINK_DAMP = 0.5;
static constexpr double INNOV_BOOST_PX = 10.0;
static constexpr double INNOV_Q_BOOST = 2.5;
static constexpr double CONFIRM_MIN_SPAN = 0.08;
static constexpr double CONFIRM_SIGN_MIN_SPAN = 0.22;
static constexpr double NONVEH_HIDE_SEC = 0.30;

static constexpr double FLOW_MIN_GAP = 0.03;
static constexpr double FLOW_MAX_GAP = 0.35;
static constexpr double FLOW_BLEND = 0.4;
static constexpr double FLOW_MAX_CORR_RATIO = 0.06;
static constexpr double FLOW_TRUST_RATIO = 0.25;
static constexpr double CMC_DEADBAND = 120.0;
static constexpr double CMC_GAIN = 0.5;
static constexpr double CMC_MAX_CORR_RATIO = 0.12;

static inline bool is_vehicle(const std::string& cls) {
    return cls == "car" || cls == "motorcycle" || cls == "bus"
        || cls == "truck" || cls == "bicycle";
}

static inline double clampd(double v, double lo, double hi) {
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

struct Det {
    std::string cls;
    double b[4] = {0.0, 0.0, 0.0, 0.0};
    double conf = 0.0;
    std::string source;
};

struct AxisKF {
    double pos = 0.0;
    double vel = 0.0;
    double p00 = 0.0;
    double p01 = 0.0;
    double p11 = 0.0;
    double q = 0.0;
    double r = 0.0;

    void init(double z, double qv, double rv, double vel_std) {
        pos = z;
        vel = 0.0;
        r = rv * rv;
        p00 = r;
        p01 = 0.0;
        p11 = vel_std * vel_std;
        q = qv;
    }

    void predict(double dt) {
        pos += vel * dt;
        double q2 = q * q;
        double np00 = p00 + dt * (2.0 * p01 + dt * p11) + q2 * dt * dt * dt * dt / 4.0;
        double np01 = p01 + dt * p11 + q2 * dt * dt * dt / 2.0;
        double np11 = p11 + q2 * dt * dt;
        p00 = np00;
        p01 = np01;
        p11 = np11;
    }

    void update(double z) {
        double s = p00 + r;
        double k0 = p00 / s;
        double k1 = p01 / s;
        double y = z - pos;
        pos += k0 * y;
        vel += k1 * y;
        double p01_old = p01;
        double p11_old = p11;
        p00 = (1.0 - k0) * p00;
        p01 = (1.0 - k0) * p01_old;
        p11 = p11_old - k1 * p01_old;
    }
};

struct CoreTrack {
    int64_t id = 0;
    std::string cls;
    double bbox[4] = {0.0, 0.0, 0.0, 0.0};
    double vel[2] = {0.0, 0.0};
    double vel_ts = 0.0;
    double first_seen = 0.0;
    double last_seen = 0.0;
    int hits = 1;
    int frames = 1;
    bool active = true;
    bool confirmed = false;
    bool static_lock = false;
    double detect_ts = 0.0;
    double first_detect_ts = 0.0;
    double px_scale = 1.0;
    double frame_dt = 1.0 / 30.0;
    double kf_t = 0.0;
    AxisKF kf_cx, kf_cy, kf_w, kf_h;
    std::vector<std::pair<double, double>> size_hist;
    bool innov_valid = false;
    double inn_ex = 0.0, inn_ey = 0.0, inn_vx = 0.0, inn_vy = 0.0;
    bool qprev_valid = false;
    double q_prev_cx = 0.0, q_prev_cy = 0.0, q_prev_vx = 0.0, q_prev_vy = 0.0;
    double q_prev_ts = 0.0;
    double cam_now[2] = {0.0, 0.0};
    double cam_at_det[2] = {0.0, 0.0};
    // 类别多帧投票（保持插入顺序，与 Python dict 行为一致）
    std::vector<std::pair<std::string, double>> cls_votes;

    void append_size(double w, double h) {
        size_hist.emplace_back(w, h);
        while (size_hist.size() > 3) size_hist.erase(size_hist.begin());
    }
};

struct UpdateResult {
    std::vector<std::pair<int64_t, int>> pairs;       // 已接受匹配 (tid, det_index)
    std::vector<std::pair<int64_t, int>> created;     // 新建轨迹 (tid, det_index)
    std::vector<std::pair<int64_t, int64_t>> dedup;   // (被丢弃 tid, 保留 tid)
    std::vector<int64_t> removed;                     // 回收的 tid
    std::vector<CoreTrack> states;                    // 剩余全部轨迹状态快照（按 id 升序）
    double frame_dt = 1.0 / 60.0;
};

struct QualityTotals {
    double lag_sum = 0.0;
    int64_t lag_n = 0;
    double jit_sum = 0.0;
    int64_t jit_n = 0;
    int64_t hide_n = 0;
    int64_t new_n = 0;
    int64_t veh_n = 0;
};

class TrackerCore {
public:
    TrackerCore(double iou_thr = 0.3, double high_thr = 0.45,
                double low_iou_thr = 0.15, int confirm_hits = 3,
                double frame_w = 0.0, double frame_h = 0.0,
                double max_lost = 4.0, double q_pos = KF_Q_POS_DEF,
                double r_pos = KF_R_POS_DEF, bool cmc_enabled = true)
        : iou_thr_(iou_thr), high_thr_(high_thr), low_iou_thr_(low_iou_thr),
          confirm_hits_(confirm_hits), frame_w_(frame_w), frame_h_(frame_h),
          max_lost_(max_lost), q_pos_(q_pos), r_pos_(r_pos),
          cmc_enabled_(cmc_enabled) {}

    void set_kf_params(double q_pos, double r_pos) {
        q_pos_ = std::max(100.0, q_pos);
        r_pos_ = std::max(1.0, r_pos);
    }

    void apply_kf_params() {
        double rpos = r_pos_ * r_pos_;
        for (auto& kv : tracks_) {
            CoreTrack& t = kv.second;
            t.kf_cx.q = q_pos_;
            t.kf_cy.q = q_pos_;
            t.kf_cx.r = rpos;
            t.kf_cy.r = rpos;
        }
    }

    void set_frame_size(double w, double h) {
        frame_w_ = w;
        frame_h_ = h;
    }

    void set_cls(int64_t tid, const std::string& cls) {
        auto it = tracks_.find(tid);
        if (it != tracks_.end()) it->second.cls = cls;
    }

    bool has(int64_t tid) const { return tracks_.find(tid) != tracks_.end(); }

    const CoreTrack* track(int64_t tid) const {
        auto it = tracks_.find(tid);
        return it == tracks_.end() ? nullptr : &it->second;
    }

    double px_scale() const {
        if (frame_w_ > 0.0) return frame_w_ / 1920.0;
        return 1.0;
    }

    std::array<double, 4> predict_bbox(int64_t tid, double ts, double shx,
                                       double shy, bool has_shift) const {
        auto it = tracks_.find(tid);
        if (it == tracks_.end()) return {0.0, 0.0, 0.0, 0.0};
        return predict_bbox_track(it->second, ts, shx, shy, has_shift);
    }

    QualityTotals quality_totals() const {
        QualityTotals q;
        q.lag_sum = q_lag_sum_;
        q.lag_n = q_lag_n_;
        q.jit_sum = q_jit_sum_;
        q.jit_n = q_jit_n_;
        q.hide_n = q_hide_n_;
        q.new_n = q_new_n_;
        q.veh_n = q_veh_n_;
        return q;
    }

    UpdateResult update(const std::vector<Det>& dets, double now, double ts,
                        double cam_x, double cam_y, bool motion_on) {
        (void)motion_on;
        UpdateResult res;
        if (last_ts_ > 0.0) {
            double fdt = ts - last_ts_;
            if (fdt > 0.0 && fdt < 0.5) frame_dt_ = frame_dt_ * 0.8 + fdt * 0.2;
        }
        last_ts_ = ts;
        for (auto& kv : tracks_) {
            kv.second.cam_now[0] = cam_x;
            kv.second.cam_now[1] = cam_y;
        }

        std::vector<int> high_idx, low_idx;
        high_idx.reserve(dets.size());
        low_idx.reserve(dets.size());
        for (int i = 0; i < (int)dets.size(); i++) {
            if (dets[(size_t)i].conf >= high_thr_) high_idx.push_back(i);
            else low_idx.push_back(i);
        }

        std::vector<int64_t> active_ids;
        for (const auto& kv : tracks_) {
            if (kv.second.active) active_ids.push_back(kv.first);
        }
        std::vector<std::pair<double, int64_t>> lost_pairs;
        for (const auto& kv : tracks_) {
            if (!kv.second.active && ts - kv.second.detect_ts <= 2.0) {
                lost_pairs.emplace_back(kv.second.detect_ts, kv.first);
            }
        }
        if ((int)lost_pairs.size() > LOST_MATCH_MAX) {
            std::stable_sort(lost_pairs.begin(), lost_pairs.end(),
                             [](const std::pair<double, int64_t>& a,
                                const std::pair<double, int64_t>& b) {
                                 if (a.first != b.first) return a.first > b.first;
                                 return a.second > b.second;
                             });
            lost_pairs.resize(LOST_MATCH_MAX);
        }
        std::vector<int64_t> lost_ids;
        lost_ids.reserve(lost_pairs.size());
        for (const auto& p : lost_pairs) lost_ids.push_back(p.second);

        std::vector<std::pair<int64_t, int>> det_pairs;
        std::unordered_set<int64_t> used_t;
        std::unordered_set<int> used_d;

        // 1) 活跃轨迹 + 高分检测：IoU
        assign(active_ids, high_idx, dets, ts, iou_thr_, false, BY_DIST_MAX_GAP,
               det_pairs, used_t, used_d);

        // 2) 活跃轨迹 + 剩余高分检测：中心距离兜底
        {
            std::vector<int64_t> rest_t;
            for (int64_t tid : active_ids) {
                if (!used_t.count(tid)) rest_t.push_back(tid);
            }
            std::vector<int> rest_d;
            for (int di : high_idx) {
                if (!used_d.count(di)) rest_d.push_back(di);
            }
            std::vector<std::pair<int64_t, int>> pairs2;
            std::unordered_set<int64_t> ut2;
            std::unordered_set<int> ud2;
            assign(rest_t, rest_d, dets, ts, 0.0, true, BY_DIST_MAX_GAP,
                   pairs2, ut2, ud2);
            for (const auto& pr : pairs2) det_pairs.push_back(pr);
            for (int64_t tid : ut2) used_t.insert(tid);
            for (int di : ud2) used_d.insert(di);
        }

        // 3) 剩余活跃轨迹 + 低分检测：放松 IoU
        {
            std::vector<int64_t> rest_t;
            for (int64_t tid : active_ids) {
                if (!used_t.count(tid)) rest_t.push_back(tid);
            }
            std::vector<std::pair<int64_t, int>> pairs3;
            std::unordered_set<int64_t> ut3;
            std::unordered_set<int> ud3;
            assign(rest_t, low_idx, dets, ts, low_iou_thr_, false, BY_DIST_MAX_GAP,
                   pairs3, ut3, ud3);
            for (const auto& pr : pairs3) det_pairs.push_back(pr);
            for (int64_t tid : ut3) used_t.insert(tid);
        }

        // 4) 失活轨迹 + 剩余高分检测：找回
        {
            std::vector<Det> occupied_dets;
            for (const auto& pr : det_pairs) occupied_dets.push_back(dets[(size_t)pr.second]);
            std::vector<int> rest_d;
            for (int di : high_idx) {
                if (!used_d.count(di)) rest_d.push_back(di);
            }
            if (!occupied_dets.empty() && !rest_d.empty()) {
                std::vector<int> filtered;
                filtered.reserve(rest_d.size());
                for (int di : rest_d) {
                    bool dup = false;
                    for (const Det& o : occupied_dets) {
                        if (dup_pair(dets[(size_t)di], o)) { dup = true; break; }
                    }
                    if (!dup) filtered.push_back(di);
                }
                rest_d.swap(filtered);
            }
            std::vector<int64_t> rest_t;
            for (int64_t tid : lost_ids) {
                if (!used_t.count(tid)) rest_t.push_back(tid);
            }
            if (!rest_t.empty() && !rest_d.empty()) {
                std::vector<std::pair<int64_t, int>> pairs4;
                std::unordered_set<int64_t> ut4;
                std::unordered_set<int> ud4;
                assign(rest_t, rest_d, dets, ts, iou_thr_, false, BY_DIST_MAX_GAP,
                       pairs4, ut4, ud4);
                for (const auto& pr : pairs4) det_pairs.push_back(pr);
                for (int64_t tid : ut4) used_t.insert(tid);
                std::vector<int64_t> rest_t2;
                for (int64_t tid : rest_t) {
                    if (!ut4.count(tid)) rest_t2.push_back(tid);
                }
                std::vector<int> rest_d2;
                for (int di : rest_d) {
                    if (!ud4.count(di)) rest_d2.push_back(di);
                }
                if (!rest_t2.empty() && !rest_d2.empty()) {
                    std::vector<std::pair<int64_t, int>> pairs4b;
                    std::unordered_set<int64_t> ut4b;
                    std::unordered_set<int> ud4b;
                    assign(rest_t2, rest_d2, dets, ts, 0.0, true, LOST_DIST_MAX_GAP,
                           pairs4b, ut4b, ud4b);
                    for (const auto& pr : pairs4b) det_pairs.push_back(pr);
                    for (int64_t tid : ut4b) used_t.insert(tid);
                }
            }
        }

        // 5) 未匹配高分检测：查重后新建轨迹
        std::unordered_set<int> matched_det;
        for (const auto& pr : det_pairs) matched_det.insert(pr.second);
        std::vector<Det> occupied;
        occupied.reserve(det_pairs.size());
        for (const auto& pr : det_pairs) occupied.push_back(dets[(size_t)pr.second]);
        std::vector<Det> active_boxes;
        for (const auto& kv : tracks_) {
            if (!kv.second.active) continue;
            Det d;
            d.cls = kv.second.cls;
            auto pb = predict_bbox_track(kv.second, ts, 0.0, 0.0, false);
            for (int k = 0; k < 4; k++) d.b[k] = pb[(size_t)k];
            active_boxes.push_back(d);
        }
        std::vector<int> leftovers;
        for (int i = 0; i < (int)dets.size(); i++) {
            if (matched_det.count(i)) continue;
            if (dets[(size_t)i].conf >= high_thr_) leftovers.push_back(i);
        }
        std::stable_sort(leftovers.begin(), leftovers.end(),
                         [&dets](int a, int b) {
                             return dets[(size_t)a].conf > dets[(size_t)b].conf;
                         });
        std::vector<Det> pool = occupied;
        pool.insert(pool.end(), active_boxes.begin(), active_boxes.end());
        std::vector<uint8_t> left_dup;
        if (!leftovers.empty() && !pool.empty()) {
            left_dup.assign(leftovers.size(), 0);
            for (size_t i = 0; i < leftovers.size(); i++) {
                const Det& d = dets[(size_t)leftovers[i]];
                for (const Det& o : pool) {
                    if (dup_pair(d, o)) { left_dup[i] = 1; break; }
                }
            }
        }
        std::vector<Det> accepted_boxes;
        for (size_t li = 0; li < leftovers.size(); li++) {
            int di = leftovers[li];
            if (!left_dup.empty() && left_dup[li]) continue;
            const Det& d = dets[(size_t)di];
            bool dup = false;
            for (const Det& ab : accepted_boxes) {
                if (dup_pair(d, ab)) { dup = true; break; }
            }
            if (dup) continue;
            accepted_boxes.push_back(d);
            CoreTrack t;
            init_track(t, next_id_, d, now, ts, cam_x, cam_y);
            tracks_[next_id_] = t;
            res.created.emplace_back(next_id_, di);
            next_id_++;
            occupied.push_back(d);
        }

        // 6) 已匹配轨迹更新检测（含门控/静止锁/类别投票/确认）
        std::vector<std::pair<int64_t, int>> accepted_pairs;
        for (const auto& pr : det_pairs) {
            int64_t tid = pr.first;
            int di = pr.second;
            auto it = tracks_.find(tid);
            if (it == tracks_.end()) continue;
            CoreTrack& t = it->second;
            const Det& d = dets[(size_t)di];
            t.frame_dt = frame_dt_;
            if (!update_det(t, d.b, ts)) continue;
            collect_quality(t, ts);
            if (is_vehicle(t.cls)) q_veh_n_++;
            t.cam_at_det[0] = cam_x;
            t.cam_at_det[1] = cam_y;
            accepted_pairs.emplace_back(tid, di);
            t.detect_ts = ts;
            apply_cls_vote(t, d);
            t.last_seen = now;
            t.hits += 1;
            t.frames += 1;
            t.active = true;
            double min_span = is_vehicle(t.cls) ? CONFIRM_MIN_SPAN : CONFIRM_SIGN_MIN_SPAN;
            bool was_confirmed = t.confirmed;
            if (t.hits >= confirm_hits_ && ts - t.first_detect_ts >= min_span) {
                t.confirmed = true;
                if (!was_confirmed && is_vehicle(t.cls)) q_new_n_++;
            }
        }
        det_pairs.swap(accepted_pairs);
        res.pairs = det_pairs;

        // 7) 已确认活动轨迹查重：较新的重复轨迹失活，保留更早的
        {
            std::vector<int64_t> confirmed_ids;
            for (const auto& kv : tracks_) {
                if (kv.second.confirmed && kv.second.active) confirmed_ids.push_back(kv.first);
            }
            if (confirmed_ids.size() > 1) {
                size_t n = confirmed_ids.size();
                std::vector<std::array<double, 4>> boxes(n);
                for (size_t i = 0; i < n; i++) {
                    const CoreTrack& t = tracks_.at(confirmed_ids[i]);
                    boxes[i] = predict_bbox_track(t, ts, 0.0, 0.0, false);
                }
                for (size_t i = 0; i < n; i++) {
                    const CoreTrack& ti = tracks_.at(confirmed_ids[i]);
                    Det di;
                    di.cls = ti.cls;
                    for (int k = 0; k < 4; k++) di.b[k] = boxes[i][(size_t)k];
                    for (size_t j = 0; j < i; j++) {
                        CoreTrack& tj = tracks_.at(confirmed_ids[j]);
                        if (!tj.active) continue;
                        Det dj;
                        dj.cls = tj.cls;
                        for (int k = 0; k < 4; k++) dj.b[k] = boxes[j][(size_t)k];
                        if (dup_pair(di, dj)) {
                            CoreTrack& drop = tracks_.at(confirmed_ids[i]);
                            drop.active = false;
                            res.dedup.emplace_back(confirmed_ids[i], confirmed_ids[j]);
                            break;
                        }
                    }
                }
            }
        }

        std::unordered_set<int64_t> matched_tids;
        for (const auto& pr : det_pairs) matched_tids.insert(pr.first);

        // 8) 未匹配轨迹失活判定
        for (auto& kv : tracks_) {
            CoreTrack& t = kv.second;
            if (matched_tids.count(kv.first)) continue;
            t.frames += 1;
            double hide_sec;
            if (is_vehicle(t.cls)) {
                hide_sec = std::max(LOST_HIDE_SEC, LOST_HIDE_FRAMES * frame_dt_);
                double w_norm = t.bbox[2] / std::max(t.px_scale, 1e-6);
                if (w_norm < 120.0) {
                    hide_sec = std::max(LOST_HIDE_SMALL_SEC, LOST_HIDE_SMALL_FRAMES * frame_dt_);
                }
            } else {
                hide_sec = NONVEH_HIDE_SEC;
            }
            if (ts - t.detect_ts > hide_sec || now - t.last_seen > max_lost_) {
                if (t.active && t.confirmed && is_vehicle(t.cls)) q_hide_n_++;
                t.active = false;
            }
        }

        // 9) 出画失活
        if (frame_w_ > 0.0 && frame_h_ > 0.0) {
            for (auto& kv : tracks_) {
                CoreTrack& t = kv.second;
                if (!t.active || matched_tids.count(kv.first)) continue;
                double bx = t.bbox[0], by = t.bbox[1], bw = t.bbox[2], bh = t.bbox[3];
                double cx = bx + bw * 0.5, cy = by + bh * 0.5;
                double vx = clampd(t.vel[0] * EXTRAP_MAX_SEC,
                                   -bw * EXTRAP_EXIT_RATIO, bw * EXTRAP_EXIT_RATIO);
                double vy = clampd(t.vel[1] * EXTRAP_MAX_SEC,
                                   -bh * EXTRAP_EXIT_RATIO, bh * EXTRAP_EXIT_RATIO);
                if (cx < 0.0 || cx > frame_w_ || cy < 0.0 || cy > frame_h_
                    || cx + vx < -bw * 0.25 || cx + vx > frame_w_ + bw * 0.25
                    || cy + vy < -bh * 0.25 || cy + vy > frame_h_ + bh * 0.25) {
                    t.active = false;
                }
            }
        }

        // 10) 回收超期失活轨迹
        for (auto it = tracks_.begin(); it != tracks_.end();) {
            const CoreTrack& t = it->second;
            if (!t.active && (ts - t.detect_ts > STALE_SEC || now - t.last_seen > STALE_SEC)) {
                res.removed.push_back(it->first);
                it = tracks_.erase(it);
            } else {
                ++it;
            }
        }

        res.frame_dt = frame_dt_;
        res.states.reserve(tracks_.size());
        for (const auto& kv : tracks_) res.states.push_back(kv.second);
        return res;
    }

    int64_t next_id() const { return next_id_; }
    size_t track_count() const { return tracks_.size(); }
    double frame_dt() const { return frame_dt_; }

private:
    struct AssignOut {
        std::vector<std::pair<int64_t, int>> pairs;
        std::unordered_set<int64_t> used_t;
        std::unordered_set<int> used_d;
    };

    void init_track(CoreTrack& t, int64_t id, const Det& d, double now, double ts,
                    double cam_x, double cam_y) {
        t.id = id;
        t.cls = d.cls;
        for (int k = 0; k < 4; k++) t.bbox[k] = d.b[k];
        t.vel[0] = 0.0;
        t.vel[1] = 0.0;
        t.first_seen = now;
        t.last_seen = now;
        t.hits = 1;
        t.frames = 1;
        t.active = true;
        t.confirmed = confirm_hits_ <= 1;
        double bw = std::max(d.b[2], 1.0);
        double bh = std::max(d.b[3], 1.0);
        double cx = d.b[0] + bw * 0.5;
        double cy = d.b[1] + bh * 0.5;
        t.kf_cx.init(cx, q_pos_, r_pos_, KF_VEL_INIT);
        t.kf_cy.init(cy, q_pos_, r_pos_, KF_VEL_INIT);
        t.kf_w.init(bw, KF_Q_SIZE, KF_R_SIZE, KF_SIZE_VEL_INIT);
        t.kf_h.init(bh, KF_Q_SIZE, KF_R_SIZE, KF_SIZE_VEL_INIT);
        t.kf_t = ts;
        t.detect_ts = ts;
        t.first_detect_ts = ts;
        t.vel_ts = ts;
        t.px_scale = px_scale();
        t.frame_dt = frame_dt_;
        t.innov_valid = false;
        t.qprev_valid = false;
        t.static_lock = false;
        t.size_hist.clear();
        t.cam_now[0] = cam_x;
        t.cam_now[1] = cam_y;
        t.cam_at_det[0] = cam_x;
        t.cam_at_det[1] = cam_y;
        t.cls_votes.clear();
        if (!d.cls.empty()) {
            double c = d.conf > 0.0 ? d.conf : 0.5;
            t.cls_votes.emplace_back(d.cls, std::max(0.5, c));
        }
    }

    std::array<double, 4> predict_bbox_track(const CoreTrack& t, double ts,
                                             double shx, double shy,
                                             bool has_shift) const {
        double dt = ts - t.kf_t;
        if (std::fabs(dt) <= 1e-6) {
            return {t.bbox[0], t.bbox[1], t.bbox[2], t.bbox[3]};
        }
        if (dt < 0.0) dt = std::max(dt, -BACK_EXTRAP_MAX_SEC);
        else dt = std::min(dt, 1.2);
        double w0 = t.kf_w.pos;
        double h0 = t.kf_h.pos;
        double cx0 = t.kf_cx.pos;
        double cy0 = t.kf_cy.pos;
        double vx = t.kf_cx.vel;
        double vy = t.kf_cy.vel;
        double gap = ts - t.detect_ts;
        if (has_shift && t.active && is_vehicle(t.cls)
            && gap >= FLOW_MIN_GAP && gap <= FLOW_MAX_GAP) {
            double kdx = vx * dt;
            double kdy = vy * dt;
            double corr_x = shx - kdx;
            double corr_y = shy - kdy;
            double trust = std::max(w0, h0) * FLOW_TRUST_RATIO;
            if (std::fabs(corr_x) <= trust && std::fabs(corr_y) <= trust) {
                double mx = std::max(w0, h0) * FLOW_MAX_CORR_RATIO;
                corr_x = clampd(corr_x, -mx, mx);
                corr_y = clampd(corr_y, -mx, mx);
                double cx = cx0 + kdx + FLOW_BLEND * corr_x;
                double cy = cy0 + kdy + FLOW_BLEND * corr_y;
                return {cx - w0 * 0.5, cy - h0 * 0.5, std::max(w0, 1.0), std::max(h0, 1.0)};
            }
        }
        double cx = cx0 + vx * dt;
        double cy = cy0 + vy * dt;
        if (cmc_enabled_ && dt > 0.0) {
            double dvx = t.cam_now[0] - t.cam_at_det[0];
            double dvy = t.cam_now[1] - t.cam_at_det[1];
            double band = CMC_DEADBAND * std::max(t.px_scale, 1.0);
            if (std::fabs(dvx) <= band) dvx = 0.0;
            else dvx -= std::copysign(band, dvx);
            if (std::fabs(dvy) <= band) dvy = 0.0;
            else dvy -= std::copysign(band, dvy);
            double mx = std::max(w0, h0) * CMC_MAX_CORR_RATIO;
            cx += clampd(CMC_GAIN * dvx * dt, -mx, mx);
            cy += clampd(CMC_GAIN * dvy * dt, -mx, mx);
        }
        double w = w0 + t.kf_w.vel * dt;
        double h = h0 + t.kf_h.vel * dt;
        w = clampd(w, w0 * (1.0 - SIZE_EXTRAP_RATIO), w0 * (1.0 + SIZE_EXTRAP_RATIO));
        h = clampd(h, h0 * (1.0 - SIZE_EXTRAP_RATIO), h0 * (1.0 + SIZE_EXTRAP_RATIO));
        return {cx - w * 0.5, cy - h * 0.5, std::max(w, 1.0), std::max(h, 1.0)};
    }

    static bool dup_pair(const Det& d, const Det& o) {
        bool d_veh = is_vehicle(d.cls);
        bool o_veh = is_vehicle(o.cls);
        bool both = d_veh && o_veh;
        if (!(d.cls == o.cls || both)) return false;
        double dx = d.b[0], dy = d.b[1], dw = d.b[2], dh = d.b[3];
        double bx = o.b[0], by = o.b[1], bw = o.b[2], bh = o.b[3];
        double iou_thr = 0.25, con_thr = 0.45, center_ratio = 0.45;
        double mw = dw > bw ? dw : bw;
        double mh = dh > bh ? dh : bh;
        if (both) {
            double wr = (dw < bw ? dw : bw) / (mw > 1.0 ? mw : 1.0);
            double hr = (dh < bh ? dh : bh) / (mh > 1.0 ? mh : 1.0);
            if (wr >= 0.6 && hr >= 0.5) {
                iou_thr = 0.20; con_thr = 0.40; center_ratio = 0.55;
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
                double sm = dw * dh < bw * bh ? dw * dh : bw * bh;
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

    void assign(const std::vector<int64_t>& tids, const std::vector<int>& didx,
                const std::vector<Det>& dets, double ts, double thr,
                bool by_distance, double max_gap,
                std::vector<std::pair<int64_t, int>>& pairs,
                std::unordered_set<int64_t>& used_t,
                std::unordered_set<int>& used_d) const {
        size_t nt = tids.size();
        size_t nd = didx.size();
        if (nt == 0 || nd == 0) return;
        std::vector<const CoreTrack*> tracks;
        std::vector<std::array<double, 4>> P;
        tracks.reserve(nt);
        P.reserve(nt);
        for (int64_t tid : tids) {
            auto it = tracks_.find(tid);
            if (it == tracks_.end()) {
                tracks.push_back(nullptr);
                P.push_back({0.0, 0.0, 0.0, 0.0});
            } else {
                tracks.push_back(&it->second);
                P.push_back(predict_bbox_track(it->second, ts, 0.0, 0.0, false));
            }
        }
        struct Cand {
            double score;
            int64_t tid;
            int det_idx;
        };
        std::vector<Cand> cands;
        cands.reserve(nt * nd);
        if (by_distance) {
            for (size_t ti = 0; ti < nt; ti++) {
                const CoreTrack* t = tracks[ti];
                if (!t) continue;
                double px = P[ti][0], py = P[ti][1], pw = P[ti][2], ph = P[ti][3];
                double gap = ts - t->detect_ts;
                if (gap < 0.0) gap = 0.0;
                if (gap > max_gap) continue;
                double grow = 1.0 + (gap < 0.25 ? gap : 0.25) * 2.0;
                double pcx = px + pw * 0.5;
                double pcy = py + ph * 0.5;
                const std::string& tcls = t->cls;
                bool t_veh = is_vehicle(tcls);
                for (size_t k = 0; k < nd; k++) {
                    const Det& d = dets[(size_t)didx[k]];
                    bool d_veh = is_vehicle(d.cls);
                    if (!(tcls == d.cls || (t_veh && d_veh))) continue;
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
                    cands.push_back({nx * nx + ny * ny, tids[ti], didx[k]});
                }
            }
        } else {
            bool allow_zero = (thr <= 0.0) && (nt * nd > 400);
            for (size_t ti = 0; ti < nt; ti++) {
                const CoreTrack* t = tracks[ti];
                if (!t) continue;
                double px = P[ti][0], py = P[ti][1], pw = P[ti][2], ph = P[ti][3];
                double px2 = px + pw, py2 = py + ph;
                double pa = pw * ph;
                const std::string& tcls = t->cls;
                bool t_veh = is_vehicle(tcls);
                for (size_t k = 0; k < nd; k++) {
                    const Det& d = dets[(size_t)didx[k]];
                    bool d_veh = is_vehicle(d.cls);
                    if (!(tcls == d.cls || (t_veh && d_veh))) continue;
                    double dx = d.b[0], dy = d.b[1], dw = d.b[2], dh = d.b[3];
                    double dx2 = dx + dw, dy2 = dy + dh;
                    double iw = (px2 < dx2 ? px2 : dx2) - (px > dx ? px : dx);
                    double ih = (py2 < dy2 ? py2 : dy2) - (py > dy ? py : dy);
                    double inter = 0.0;
                    if (iw > 0.0 && ih > 0.0) inter = iw * ih;
                    else if (!allow_zero) continue;
                    double union_ = pa + dw * dh - inter;
                    double iou_v = union_ > 0.0 ? inter / union_ : 0.0;
                    if (iou_v >= thr) cands.push_back({-iou_v, tids[ti], didx[k]});
                }
            }
        }
        std::stable_sort(cands.begin(), cands.end(),
                         [](const Cand& a, const Cand& b) { return a.score < b.score; });
        for (const Cand& c : cands) {
            if (used_t.count(c.tid) || used_d.count(c.det_idx)) continue;
            used_t.insert(c.tid);
            used_d.insert(c.det_idx);
            pairs.emplace_back(c.tid, c.det_idx);
        }
    }

    bool update_det(CoreTrack& t, const double* det_bbox, double ts) {
        double nw = std::max(det_bbox[2], 1.0);
        double nh = std::max(det_bbox[3], 1.0);
        double nx = det_bbox[0] + nw * 0.5;
        double ny = det_bbox[1] + nh * 0.5;
        t.innov_valid = false;
        double dt = ts - t.kf_t;
        if (dt > KF_MAX_DT) {
            t.size_hist.clear();
            t.append_size(nw, nh);
            t.kf_cx.init(nx, q_pos_, r_pos_, KF_VEL_INIT);
            t.kf_cy.init(ny, q_pos_, r_pos_, KF_VEL_INIT);
            t.kf_w.init(nw, KF_Q_SIZE, KF_R_SIZE, KF_SIZE_VEL_INIT);
            t.kf_h.init(nh, KF_Q_SIZE, KF_R_SIZE, KF_SIZE_VEL_INIT);
            t.kf_t = ts;
            t.static_lock = false;
        } else {
            if (dt > 0.0) {
                t.kf_cx.predict(dt);
                t.kf_cy.predict(dt);
                t.kf_w.predict(dt);
                t.kf_h.predict(dt);
                t.kf_t = ts;
            }
            t.append_size(nw, nh);
            if (t.size_hist.size() >= 2) {
                std::vector<double> ws, hs;
                ws.reserve(t.size_hist.size());
                hs.reserve(t.size_hist.size());
                for (const auto& p : t.size_hist) { ws.push_back(p.first); hs.push_back(p.second); }
                std::sort(ws.begin(), ws.end());
                std::sort(hs.begin(), hs.end());
                size_t sz = ws.size();
                nw = (sz % 2) ? ws[sz / 2] : 0.5 * (ws[sz / 2 - 1] + ws[sz / 2]);
                nh = (sz % 2) ? hs[sz / 2] : 0.5 * (hs[sz / 2 - 1] + hs[sz / 2]);
            }
            double ex = nx - t.kf_cx.pos;
            double ey = ny - t.kf_cy.pos;
            double reach = std::max(std::max(nw, nh),
                                    std::max(t.kf_w.pos, t.kf_h.pos)) * KF_GATE_RATIO;
            if (std::hypot(ex, ey) > reach) {
                t.bbox[0] = t.kf_cx.pos - t.kf_w.pos * 0.5;
                t.bbox[1] = t.kf_cy.pos - t.kf_h.pos * 0.5;
                t.bbox[2] = std::max(t.kf_w.pos, 1.0);
                t.bbox[3] = std::max(t.kf_h.pos, 1.0);
                t.vel[0] = t.kf_cx.vel;
                t.vel[1] = t.kf_cy.vel;
                return false;
            }
            double gap_obs = t.detect_ts > 0.0 ? ts - t.detect_ts : 0.0;
            if (t.frames >= 2 && gap_obs > std::max(0.06, 1.8 * t.frame_dt)
                && gap_obs <= KF_MAX_DT) {
                double ox = t.bbox[0], oy = t.bbox[1], ow = t.bbox[2], oh = t.bbox[3];
                double ocx = ox + ow * 0.5, ocy = oy + oh * 0.5;
                double lim = SPEED_MAX * std::max(t.px_scale, 1.0);
                double vx = clampd((nx - ocx) / gap_obs, -lim, lim);
                double vy = clampd((ny - ocy) / gap_obs, -lim, lim);
                double vw = clampd((nw - ow) / gap_obs, -lim, lim);
                double vh = clampd((nh - oh) / gap_obs, -lim, lim);
                t.kf_cx.init(nx, q_pos_, r_pos_, KF_VEL_INIT);
                t.kf_cy.init(ny, q_pos_, r_pos_, KF_VEL_INIT);
                t.kf_w.init(nw, KF_Q_SIZE, KF_R_SIZE, KF_SIZE_VEL_INIT);
                t.kf_h.init(nh, KF_Q_SIZE, KF_R_SIZE, KF_SIZE_VEL_INIT);
                t.kf_cx.vel = vx;
                t.kf_cy.vel = vy;
                t.kf_w.vel = vw;
                t.kf_h.vel = vh;
                t.kf_t = ts;
                t.static_lock = false;
                t.vel[0] = vx;
                t.vel[1] = vy;
                t.vel_ts = ts;
                t.bbox[0] = nx - nw * 0.5;
                t.bbox[1] = ny - nh * 0.5;
                t.bbox[2] = std::max(nw, 1.0);
                t.bbox[3] = std::max(nh, 1.0);
                return true;
            }
            double s = std::max(t.px_scale, 1.0);
            double speed = std::hypot(t.kf_cx.vel, t.kf_cy.vel) / s;
            if (t.static_lock) {
                if (speed > STATIC_EXIT_SPEED) t.static_lock = false;
            } else if (speed < STATIC_SPEED) {
                t.static_lock = true;
            }
            if (t.static_lock && std::max(std::fabs(ex), std::fabs(ey)) > STATIC_POS_DEADBAND * 2.0 * s) {
                t.static_lock = false;
            }
            if (t.static_lock) {
                if (std::fabs(nx - t.kf_cx.pos) < STATIC_POS_DEADBAND * s) nx = t.kf_cx.pos;
                if (std::fabs(ny - t.kf_cy.pos) < STATIC_POS_DEADBAND * s) ny = t.kf_cy.pos;
                if (std::fabs(nw - t.kf_w.pos) < STATIC_SIZE_DEADBAND * s) nw = t.kf_w.pos;
                if (std::fabs(nh - t.kf_h.pos) < STATIC_SIZE_DEADBAND * s) nh = t.kf_h.pos;
            }
            double qs = t.static_lock ? KF_Q_SIZE_STATIC : KF_Q_SIZE;
            double rs = t.static_lock ? KF_R_SIZE_STATIC : KF_R_SIZE;
            qs *= s;
            rs *= s;
            t.kf_w.q = qs; t.kf_h.q = qs;
            t.kf_w.r = rs * rs; t.kf_h.r = rs * rs;
            double boost = (!t.static_lock && std::hypot(ex, ey) > INNOV_BOOST_PX * s)
                               ? INNOV_Q_BOOST : 1.0;
            t.kf_cx.q = q_pos_ * boost;
            t.kf_cy.q = q_pos_ * boost;
            t.innov_valid = true;
            t.inn_ex = ex;
            t.inn_ey = ey;
            t.inn_vx = t.kf_cx.vel;
            t.inn_vy = t.kf_cy.vel;
            double prev_w = t.kf_w.pos, prev_h = t.kf_h.pos;
            t.kf_cx.update(nx);
            t.kf_cy.update(ny);
            t.kf_w.update(nw);
            t.kf_h.update(nh);
            if (!t.static_lock) {
                limit_size_step(t.kf_w, prev_w, s);
                limit_size_step(t.kf_h, prev_h, s);
            }
        }
        if (t.static_lock) {
            t.kf_cx.vel = 0.0;
            t.kf_cy.vel = 0.0;
            t.kf_w.vel = 0.0;
            t.kf_h.vel = 0.0;
        }
        double vlim = SPEED_MAX * std::max(t.px_scale, 1.0);
        t.vel[0] = clampd(t.kf_cx.vel, -vlim, vlim);
        t.vel[1] = clampd(t.kf_cy.vel, -vlim, vlim);
        t.vel_ts = ts;
        double w = std::max(t.kf_w.pos, 1.0);
        double h = std::max(t.kf_h.pos, 1.0);
        t.bbox[0] = t.kf_cx.pos - w * 0.5;
        t.bbox[1] = t.kf_cy.pos - h * 0.5;
        t.bbox[2] = w;
        t.bbox[3] = h;
        return true;
    }

    static void limit_size_step(AxisKF& kf, double base, double scale) {
        double dw = kf.pos - base;
        if (dw == 0.0) return;
        double lim = std::max(SIZE_STEP_MAX_PX * scale,
                              SIZE_STEP_MAX_RATIO * std::max(std::fabs(base), 1.0));
        if (std::fabs(dw) > lim) dw = std::copysign(lim, dw);
        if (dw < 0.0) dw *= SIZE_SHRINK_DAMP;
        kf.pos = base + dw;
    }

    void collect_quality(CoreTrack& t, double ts) {
        double sc = std::max(t.px_scale, 1e-6);
        if (t.innov_valid) {
            double ex = t.inn_ex, ey = t.inn_ey, vx = t.inn_vx, vy = t.inn_vy;
            double sp = std::hypot(vx, vy);
            if (sp >= 60.0 * sc) {
                double lag_ms = (ex * vx + ey * vy) / std::max(sp * sp, 1e-6) * 1000.0;
                if (lag_ms >= -200.0 && lag_ms <= 200.0) {
                    q_lag_sum_ += lag_ms;
                    q_lag_n_++;
                }
            }
        }
        double bx = t.bbox[0], by = t.bbox[1], bw = t.bbox[2], bh = t.bbox[3];
        double cx = bx + bw * 0.5, cy = by + bh * 0.5;
        if (t.qprev_valid) {
            double dt = ts - t.q_prev_ts;
            if (dt > 0.0 && dt <= 0.12) {
                double px = t.q_prev_cx + t.q_prev_vx * dt;
                double py = t.q_prev_cy + t.q_prev_vy * dt;
                double resid = std::hypot(cx - px, cy - py) / sc;
                if (resid <= 80.0) {
                    q_jit_sum_ += resid;
                    q_jit_n_++;
                }
            }
        }
        t.qprev_valid = true;
        t.q_prev_cx = cx;
        t.q_prev_cy = cy;
        t.q_prev_vx = t.vel[0];
        t.q_prev_vy = t.vel[1];
        t.q_prev_ts = ts;
    }

    static void apply_cls_vote(CoreTrack& t, const Det& d) {
        if (d.cls.empty()) return;
        if (d.source == "coco" && is_vehicle(d.cls) && is_vehicle(t.cls)) {
            if (t.frames > 1) {
                std::vector<std::pair<std::string, double>> keep;
                keep.reserve(t.cls_votes.size() + 1);
                for (auto& kv : t.cls_votes) {
                    double v = kv.second * 0.9;
                    if (v >= 0.05) keep.emplace_back(kv.first, v);
                }
                t.cls_votes.swap(keep);
                bool found = false;
                for (auto& kv : t.cls_votes) {
                    if (kv.first == d.cls) { kv.second += 1.0; found = true; break; }
                }
                if (!found) t.cls_votes.emplace_back(d.cls, 1.0);
                if (!t.cls_votes.empty()) {
                    const std::pair<std::string, double>* best = &t.cls_votes[0];
                    for (const auto& kv : t.cls_votes) {
                        if (kv.second > best->second) best = &kv;
                    }
                    if (best->first != t.cls) t.cls = best->first;
                }
            }
        } else {
            t.cls = d.cls;
        }
    }

    double iou_thr_ = 0.3;
    double high_thr_ = 0.45;
    double low_iou_thr_ = 0.15;
    int confirm_hits_ = 3;
    double frame_w_ = 0.0;
    double frame_h_ = 0.0;
    double max_lost_ = 4.0;
    double q_pos_ = KF_Q_POS_DEF;
    double r_pos_ = KF_R_POS_DEF;
    bool cmc_enabled_ = true;
    std::map<int64_t, CoreTrack> tracks_;
    int64_t next_id_ = 1;
    double frame_dt_ = 1.0 / 60.0;
    double last_ts_ = 0.0;
    double q_lag_sum_ = 0.0;
    int64_t q_lag_n_ = 0;
    double q_jit_sum_ = 0.0;
    int64_t q_jit_n_ = 0;
    int64_t q_hide_n_ = 0;
    int64_t q_new_n_ = 0;
    int64_t q_veh_n_ = 0;
};

}  // namespace ftcore
