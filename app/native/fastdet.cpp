// 原生零拷贝检测管线（RK3568/RK3588）：
//   MPP 硬解（dma-buf fd）→ RGA 硬件缩放/裁剪，直接写入 rknn_create_mem 物理内存
//   → rknn_run（双缓冲 Ping-Pong 异步）→ C++ 后处理（阈值过滤 + 反量化 + NMS）
//
// 设计要点：
// 1. 全链路 DMA-BUF：MPP 帧用 mpp_buffer_get_fd 取 fd，RGA 用 wrapbuffer_fd_t 直接读写
//    dma-buf，rknn 输入用 rknn_create_mem 分配并用 rknn_set_io_mem 绑定，全程无 CPU 拷贝；
// 2. 双缓冲异步：生产者线程（MPP decode_get_frame + RGA）与消费者线程（RKNN + 后处理）
//    通过 state[2] + 条件变量解耦，NPU 永远只等数据就绪，不等解码/缩放；
// 3. C++ 后处理：先按类别通道扫描阈值（fp16 位比较 / int8 整数比较）过滤掉绝大部分锚点，
//    只对命中的极少数框做反量化、坐标映射与类内 NMS，避开 numpy/Python 开销。
#include "fastdet.h"
#include "detector_backend.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <unistd.h>

#include "rknn_api.h"
#include "im2d.h"
extern "C" {
#include "rk_mpi.h"
#include "mpp_frame.h"
#include "mpp_buffer.h"
#include "mpp_packet.h"
#include "rk_vdec_cfg.h"
}

namespace {

double now_ms() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

// big.LITTLE 大核集合（按 cpu_capacity 识别）；同构平台或读取失败返回空
const std::vector<int>& big_cpu_ids() {
    static const std::vector<int> ids = []() {
        std::vector<std::pair<int, int>> caps;
        for (int i = 0; i < 64; i++) {
            char path[128];
            snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/cpu_capacity", i);
            FILE* f = fopen(path, "r");
            if (!f) continue;
            int v = 0;
            if (fscanf(f, "%d", &v) == 1 && v > 0) caps.emplace_back(i, v);
            fclose(f);
        }
        std::vector<int> out;
        if (caps.size() < 2) return out;
        int mx = 0;
        for (auto& p : caps) mx = std::max(mx, p.second);
        for (auto& p : caps)
            if (p.second * 5 >= mx * 4) out.push_back(p.first);
        if (out.empty() || out.size() >= caps.size()) out.clear();
        return out;
    }();
    return ids;
}

// 把当前线程绑到大核，减少解码/RGA/推理线程被调度到小核造成的延迟抖动
void pin_current_to_big() {
    const auto& ids = big_cpu_ids();
    if (ids.empty()) return;
    cpu_set_t set;
    CPU_ZERO(&set);
    for (int c : ids) {
        if (c >= 0 && c < CPU_SETSIZE) CPU_SET(c, &set);
    }
    pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
}

// ---------------- fp16 位操作 ----------------
inline float h2f(uint16_t h) {
    uint32_t sign = (h >> 15) & 1u, exp = (h >> 10) & 0x1fu, mant = h & 0x3ffu;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) {
            f = sign << 31;
        } else {
            float v = mant / 1024.0f;
            int e = 127 - 15 + 1;
            while (v < 1.0f) { v *= 2.0f; e--; }
            f = (sign << 31) | ((uint32_t)e << 23) | (uint32_t)((v - 1.0f) * 8388608.0f);
        }
    } else if (exp == 31) {
        f = (sign << 31) | 0x7f800000u | (mant << 13);
    } else {
        f = (sign << 31) | ((exp + 112u) << 23) | (mant << 13);
    }
    float out;
    memcpy(&out, &f, 4);
    return out;
}

// 正数 fp16 的位模式随数值单调递增，阈值直接做成位模式做整数比较
inline uint16_t f2h(float x) {
    if (x <= 0) return 0;
    uint32_t f;
    memcpy(&f, &x, 4);
    int32_t exp = (int32_t)((f >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = (f >> 13) & 0x3ffu;
    if (exp <= 0) return 0;
    if (exp >= 31) return 0x7c00;
    return (uint16_t)(((uint32_t)exp << 10) | mant);
}

struct Det {
    int cls;
    float score;
    float x1, y1, x2, y2;
};

inline float iou_xyxy(const Det& a, const Det& b) {
    float ix1 = std::max(a.x1, b.x1), iy1 = std::max(a.y1, b.y1);
    float ix2 = std::min(a.x2, b.x2), iy2 = std::min(a.y2, b.y2);
    float iw = std::max(0.0f, ix2 - ix1), ih = std::max(0.0f, iy2 - iy1);
    float inter = iw * ih;
    float ua = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter;
    return ua > 0 ? inter / ua : 0.0f;
}

// ---------------- head6 输出视图 ----------------
// 剥离 Detect Head 尾部解码后的 6 输出模型：3 个尺度各一组 box/cls 原始卷积
// （[1,4,H,W] / [1,K,H,W] 的 INT8 量化输出）。零拷贝绑定得到的原生输出是
// NC1HWC2 布局（dims=[1,C1,Hn,Wn,C0]，C0=16，通道向上取整；P5 的空间维被
// 合并成 1×512），解码时按 c1/c0 + 行主序扁平索引读取，与模型逻辑输出逐一
// 对应（已与 RKNNLite 输出逐点校验一致）。
struct Head6View {
    const void* buf = nullptr;
    int type = 2;  // RKNN_TENSOR_*：0=FP32 1=FP16 2=INT8 3=UINT8
    int C = 0, H = 0, W = 0;          // 逻辑形状
    int C1 = 0, Hn = 0, Wn = 0, C0 = 16;  // 原生 NC1HWC2
    bool native = true;
    float scale = 1.0f;
    int zp = 0;

    inline size_t off(int c, int y, int x) const {
        if (native) {
            int c1 = c / C0, c0 = c % C0;
            size_t k = (size_t)y * W + x;
            return ((size_t)c1 * (size_t)Hn * (size_t)Wn + k) * (size_t)C0 + (size_t)c0;
        }
        return ((size_t)c * H + y) * W + x;
    }
    inline int8_t raw_i8(int c, int y, int x) const {
        return ((const int8_t*)buf)[off(c, y, x)];
    }
    inline float at(int c, int y, int x) const {
        size_t o = off(c, y, x);
        if (type == 0) return ((const float*)buf)[o];
        if (type == 1) return h2f(((const uint16_t*)buf)[o]);
        if (type == 2) return ((int)((const int8_t*)buf)[o] - zp) * scale;
        return ((int)((const uint8_t*)buf)[o] - zp) * scale;
    }
};

// ---------------- 后处理 ----------------
struct PostCtx {
    // COCO 交通相关类别：person bicycle car motorcycle bus truck traffic light stop sign
    static constexpr int KEEP_CLS[8] = {0, 1, 2, 3, 5, 7, 9, 11};

    // head6 模式（6 输出，CPU 端解码）与旧单输出模式（模型自带尾部解码）二选一
    bool head6 = false;
    Head6View hv[6];
    int model_in_w = 0, model_in_h = 0;

    int C = 84, N = 0;
    bool anchor_major = false;
    int out_type = 1;  // 0=FP32 1=FP16 2=INT8
    float scale = 1.0f;
    int zp = 0;
    float scan_conf = 0.2f;
    float thr_f = 0.2f;
    uint16_t thr_h = 0;
    int thr_q = 0;

    // 模型输入坐标 → 源帧坐标：src = (model - pad) / ratio + crop_origin
    float ratio = 1.0f, pad_l = 0.0f, pad_t = 0.0f;
    float crop_x = 0.0f, crop_y = 0.0f;

    std::vector<int> keep;  // 实际可用的类别 id（< C-4）

    struct Cand { uint16_t slot; int idx; float score; };
    std::vector<Cand> cands;
    std::vector<Det> dets;

    void init(int c, int n, bool am, int type, float qscale, int qzp,
              float conf, float r, float pl, float pt, float cx, float cy) {
        C = c; N = n; anchor_major = am; out_type = type;
        scale = qscale; zp = qzp;
        scan_conf = std::max(0.05f, conf * 0.5f);
        ratio = r; pad_l = pl; pad_t = pt; crop_x = cx; crop_y = cy;
        thr_f = scan_conf;
        thr_h = f2h(scan_conf);
        if (out_type == 2 && scale > 0) {
            int q = (int)std::ceil((double)zp + (double)scan_conf / (double)scale);
            thr_q = std::max(-128, std::min(127, q));
        } else {
            thr_q = 127;
        }
        keep.clear();
        for (int k = 0; k < 8; k++) {
            if (4 + KEEP_CLS[k] < C) keep.push_back(KEEP_CLS[k]);
        }
        cands.clear();
        dets.clear();
        cands.reserve(256);
        dets.reserve(64);
    }

    inline bool pass_fp16(uint16_t v) const { return v >= thr_h; }
    inline float deq_fp16(uint16_t v) const { return h2f(v); }

    inline bool pass_fp32(float v) const { return v >= thr_f; }
    inline float deq_fp32(float v) const { return v; }

    inline bool pass_int8(int8_t v) const { return (int)v >= thr_q; }
    inline float deq_int8(int8_t v) const { return ((int)v - zp) * scale; }

    template <typename T, bool AM>
    int run_typed(const T* raw) {
        cands.clear();
        auto at = [&](int c, int i) -> T {
            return AM ? raw[(size_t)i * C + c] : raw[(size_t)c * N + i];
        };
        auto pass = [&](T v) -> bool {
            if (out_type == 1) return pass_fp16((uint16_t)v);
            if (out_type == 2) return pass_int8((int8_t)v);
            return pass_fp32((float)v);
        };
        auto deq = [&](T v) -> float {
            if (out_type == 1) return deq_fp16((uint16_t)v);
            if (out_type == 2) return deq_int8((int8_t)v);
            return deq_fp32((float)v);
        };
        // 1) 阈值粗筛：只扫保留的类别通道；位比较/整数比较过滤掉 >99% 背景锚点
        for (size_t k = 0; k < keep.size(); k++) {
            int c = 4 + keep[k];
            for (int i = 0; i < N; i++) {
                T v = at(c, i);
                if (pass(v)) cands.push_back({(uint16_t)k, i, deq(v)});
            }
        }
        if (cands.empty()) { dets.clear(); return 0; }
        // 2) 仅对命中锚点做反量化（取 bbox 4 通道）并映射回源帧坐标
        dets.clear();
        for (const auto& cand : cands) {
            float cx = deq(at(0, cand.idx));
            float cy = deq(at(1, cand.idx));
            float bw = deq(at(2, cand.idx));
            float bh = deq(at(3, cand.idx));
            if (!(bw > 0.0f) || !(bh > 0.0f)) continue;
            float x1 = (cx - bw * 0.5f - pad_l) / ratio + crop_x;
            float y1 = (cy - bh * 0.5f - pad_t) / ratio + crop_y;
            float x2 = (cx + bw * 0.5f - pad_l) / ratio + crop_x;
            float y2 = (cy + bh * 0.5f - pad_t) / ratio + crop_y;
            dets.push_back({keep[cand.slot], cand.score, x1, y1, x2, y2});
        }
        finish_nms();
        return (int)dets.size();
    }

    // 3) 类内 NMS（0.7），与 Python decode_detect 一致
    void finish_nms() {
        if (dets.size() <= 1) return;
        std::sort(dets.begin(), dets.end(),
                  [](const Det& a, const Det& b) { return a.score > b.score; });
        std::vector<uint8_t> dead(dets.size(), 0);
        for (size_t i = 0; i < dets.size(); i++) {
            if (dead[i]) continue;
            for (size_t j = i + 1; j < dets.size(); j++) {
                if (dead[j] || dets[j].cls != dets[i].cls) continue;
                if (iou_xyxy(dets[i], dets[j]) > 0.7f) dead[j] = 1;
            }
        }
        size_t wr = 0;
        for (size_t i = 0; i < dets.size(); i++) {
            if (!dead[i]) dets[wr++] = dets[i];
        }
        dets.resize(wr);
    }

    void init_head6(const Head6View* views, int in_w, int in_h,
                    float conf, float r, float pl, float pt, float cx, float cy) {
        head6 = true;
        for (int i = 0; i < 6; i++) hv[i] = views[i];
        model_in_w = in_w;
        model_in_h = in_h;
        scan_conf = std::max(0.05f, conf * 0.5f);
        ratio = r; pad_l = pl; pad_t = pt; crop_x = cx; crop_y = cy;
        cands.clear();
        dets.clear();
        dets.reserve(64);
    }

    // head6 解码：先按 cls 原始 logits 做整数（INT8 位比较）粗筛，仅对命中锚点
    // 反量化 box 的 ltrb 并还原 grid 中心/宽高（box 通道 = 到网格中心的左/上/右/下
    // 距离，单位=特征图格子数，乘 stride 后在输入像素空间），再映射回源帧坐标。
    int run_head6() {
        dets.clear();
        if (!head6 || model_in_w <= 0 || model_in_h <= 0 || ratio <= 0.0f) return 0;
        const float sconf = std::min(0.999f, std::max(1e-4f, scan_conf));
        const float logit_thr = std::log(sconf / (1.0f - sconf));
        struct Cand { int s, y, x, cls; float score; };
        std::vector<Cand> cs;
        cs.reserve(256);
        for (int s = 0; s < 3 && cs.size() < 512; s++) {
            const Head6View& bv = hv[s];
            const Head6View& cv = hv[s + 3];
            if (!bv.buf || !cv.buf || bv.C < 4 || cv.C < 5) continue;
            const int H = cv.H, W = cv.W;
            if (H <= 0 || W <= 0 || bv.H != H || bv.W != W) continue;
            int kc[8], nk = 0;
            for (int k = 0; k < 8; k++) {
                if (KEEP_CLS[k] < cv.C) kc[nk++] = KEEP_CLS[k];
            }
            if (nk == 0) continue;
            const bool i8 = (cv.type == 2 && cv.scale > 0.0f);
            int q_thr = 0;
            if (i8) {
                double q = (double)cv.zp + (double)logit_thr / (double)cv.scale;
                double fl = std::floor(q);
                q_thr = fl <= -128.0 ? -128 : (fl >= 127.0 ? 127 : (int)fl);
            }
            for (int y = 0; y < H && cs.size() < 512; y++) {
                for (int x = 0; x < W; x++) {
                    int best_c = -1;
                    float best_logit = -1e30f;
                    if (i8) {
                        int best_q = -1000000;
                        for (int k = 0; k < nk; k++) {
                            int q = (int)cv.raw_i8(kc[k], y, x);
                            if (q > best_q) { best_q = q; best_c = kc[k]; }
                        }
                        if (best_q <= q_thr) continue;
                        best_logit = ((float)best_q - (float)cv.zp) * cv.scale;
                    } else {
                        for (int k = 0; k < nk; k++) {
                            float v = cv.at(kc[k], y, x);
                            if (v > best_logit) { best_logit = v; best_c = kc[k]; }
                        }
                        if (!(best_logit > logit_thr)) continue;
                    }
                    if (best_c < 0) continue;
                    float score = 1.0f / (1.0f + std::exp(-best_logit));
                    cs.push_back({s, y, x, best_c, score});
                    if (cs.size() >= 512) break;
                }
            }
        }
        if (cs.empty()) return 0;
        for (const auto& c : cs) {
            const Head6View& bv = hv[c.s];
            const float sx = (float)model_in_w / (float)bv.W;
            const float sy = (float)model_in_h / (float)bv.H;
            float l = bv.at(0, c.y, c.x), t = bv.at(1, c.y, c.x);
            float r = bv.at(2, c.y, c.x), b = bv.at(3, c.y, c.x);
            if (!std::isfinite(l) || !std::isfinite(t) || !std::isfinite(r) || !std::isfinite(b)) continue;
            float cx = ((float)c.x + 0.5f + (r - l) * 0.5f) * sx;
            float cy = ((float)c.y + 0.5f + (b - t) * 0.5f) * sy;
            float bw = (l + r) * sx;
            float bh = (t + b) * sy;
            if (!(bw > 0.0f) || !(bh > 0.0f) || !std::isfinite(cx) || !std::isfinite(cy)) continue;
            float x1 = (cx - bw * 0.5f - pad_l) / ratio + crop_x;
            float y1 = (cy - bh * 0.5f - pad_t) / ratio + crop_y;
            float x2 = (cx + bw * 0.5f - pad_l) / ratio + crop_x;
            float y2 = (cy + bh * 0.5f - pad_t) / ratio + crop_y;
            dets.push_back({c.cls, c.score, x1, y1, x2, y2});
        }
        finish_nms();
        return (int)dets.size();
    }

    int run(const void* buf) {
        if (!buf || N <= 0 || C <= 4) { dets.clear(); return 0; }
        if (out_type == 1) {
            const uint16_t* p = (const uint16_t*)buf;
            return anchor_major ? run_typed<uint16_t, true>(p)
                                : run_typed<uint16_t, false>(p);
        }
        if (out_type == 2) {
            const int8_t* p = (const int8_t*)buf;
            return anchor_major ? run_typed<int8_t, true>(p)
                                : run_typed<int8_t, false>(p);
        }
        const float* p = (const float*)buf;
        return anchor_major ? run_typed<float, true>(p)
                            : run_typed<float, false>(p);
    }
};

constexpr int PostCtx::KEEP_CLS[8];

// RKNN 2.3 runtime 在输出尺寸非 16 对齐（如 160 输入 [84,525]）时会每帧往 stdout
// 打一条 "size = ... but expect size = ..." 告警，不影响数据正确性但会刷爆日志。
// 该调用只耗时 ~0.2ms，期间把 stdout 临时指向 /dev/null 吞掉告警（应用日志走 stderr）。
std::mutex g_quiet_mu;
int g_devnull_fd = -1;

int rknn_outputs_get_quiet(rknn_context ctx, rknn_output* outs) {
    std::lock_guard<std::mutex> lk(g_quiet_mu);
    if (g_devnull_fd < 0) g_devnull_fd = open("/dev/null", O_WRONLY | O_CLOEXEC);
    int saved = dup(STDOUT_FILENO);
    if (saved >= 0 && g_devnull_fd >= 0) {
        fflush(stdout);
        dup2(g_devnull_fd, STDOUT_FILENO);
    }
    int ret = rknn_outputs_get(ctx, 1, outs, nullptr);
    if (saved >= 0) {
        fflush(stdout);
        dup2(saved, STDOUT_FILENO);
        close(saved);
    }
    return ret;
}

// ---------------- RGA ----------------
bool rga_fill_bg(int dst_fd, int W, int H, int color) {
    rga_buffer_t dst = wrapbuffer_fd_t(dst_fd, W, H, W, H, RK_FORMAT_RGB_888);
    im_rect rect{0, 0, W, H};
    IM_STATUS st = imfill_t(dst, rect, color, 1);
    return st == IM_STATUS_SUCCESS;
}

bool rga_blit_rect(int src_fd, int sw, int sh, int hs, int vs,
                   int sx, int sy, int srect_w, int srect_h,
                   int dst_fd, int W, int H,
                   int dx, int dy, int dw, int dh) {
    rga_buffer_t src = wrapbuffer_fd_t(src_fd, sw, sh, hs, vs, RK_FORMAT_YCbCr_420_SP);
    rga_buffer_t dst = wrapbuffer_fd_t(dst_fd, W, H, W, H, RK_FORMAT_RGB_888);
    rga_buffer_t pat;
    memset(&pat, 0, sizeof(pat));
    im_rect srect{sx, sy, srect_w, srect_h};
    im_rect drect{dx, dy, dw, dh};
    im_rect prect{0, 0, 0, 0};
    IM_STATUS st = improcess(src, dst, pat, srect, drect, prect, 0);
    return st == IM_STATUS_SUCCESS;
}

bool rga_copy_nv12(int src_fd, int sw, int sh, int hs, int vs,
                   int dst_fd, int dw, int dh) {
    rga_buffer_t src = wrapbuffer_fd_t(src_fd, sw, sh, hs, vs, RK_FORMAT_YCbCr_420_SP);
    rga_buffer_t dst = wrapbuffer_fd_t(dst_fd, dw, dh, dw, dh, RK_FORMAT_YCbCr_420_SP);
    rga_buffer_t pat;
    memset(&pat, 0, sizeof(pat));
    im_rect srect{0, 0, sw, sh};
    im_rect drect{0, 0, dw, dh};
    im_rect prect{0, 0, 0, 0};
    return improcess(src, dst, pat, srect, drect, prect, 0) == IM_STATUS_SUCCESS;
}

// ---------------- MPP 直播解码（包由 Python 侧送入） ----------------
class MppLive {
public:
    MppCtx ctx = nullptr;
    MppApi* mpi = nullptr;
    std::mutex feed_mu;
    std::atomic<int64_t> last_pts{0};
    std::atomic<uint64_t> feed_errors{0};

    bool init(std::string& err, int codec = 0) {
        if (mpp_create(&ctx, &mpi) != MPP_OK) { err = "mpp_create 失败"; return false; }
        MppCodingType coding = MPP_VIDEO_CodingAVC;
        if (codec == 2) coding = MPP_VIDEO_CodingVP9;
        else if (codec == 1) coding = MPP_VIDEO_CodingHEVC;
        if (mpp_init(ctx, MPP_CTX_DEC, coding) != MPP_OK) {
            err = "mpp_init 失败"; return false;
        }
        MppDecCfg cfg = nullptr;
        if (mpp_dec_cfg_init(&cfg) == MPP_OK) {
            mpp_dec_cfg_set_u32(cfg, "base:split_parse", 1);
            mpi->control(ctx, MPP_DEC_SET_CFG, cfg);
            mpp_dec_cfg_deinit(cfg);
        }
        // 低延迟：解码结果不额外排队，关键帧立即输出（带 B 帧的流仍必须等参考帧重排，
        // 但可去掉 MPP 内部非必要的缓冲层，缩短「送检→解码出帧」环节）
        mpi->control(ctx, MPP_DEC_SET_IMMEDIATE_OUT, nullptr);
        mpi->control(ctx, MPP_DEC_SET_ENABLE_FAST_PLAY, nullptr);
        return true;
    }

    int feed(const uint8_t* data, int len, int64_t pts_ms) {
        if (!mpi || !ctx) return -1;
        std::lock_guard<std::mutex> lk(feed_mu);
        last_pts.store(pts_ms);
        // MPP 输入队列满时必须等解码器消费，不能丢包：丢一个 H.264 包会破坏参考帧链，
        // 解码器随后连续输出 errinfo/discard 帧直到下一个关键帧（实测检测会断档 3~8 秒，
        // 画面上的框停在旧位置/乱飞）。调用方是独立解码线程，阻塞等待由码流节流吸收。
        for (int t = 0; t < 2000; t++) {
            MppPacket pkt = nullptr;
            mpp_packet_init(&pkt, (void*)data, (size_t)len);
            mpp_packet_set_pts(pkt, (RK_S64)pts_ms);
            MPP_RET r = mpi->decode_put_packet(ctx, pkt);
            mpp_packet_deinit(&pkt);
            if (r == MPP_OK) return 0;
            usleep(1000);
        }
        feed_errors.fetch_add(1);
        return -1;
    }

    void destroy() {
        if (ctx) {
            mpp_destroy(ctx);
            ctx = nullptr;
            mpi = nullptr;
        }
    }
};

#if 0  // 旧单核实现（保留作对照，实际使用下方多核 RockchipNpuBackend）
// ---------------- 引擎 ----------------
struct Engine {
    FastDetCfg cfg{};
    std::string model_path;

    rknn_context rk_ctx = 0;
    rknn_tensor_attr in_attr{}, out_attr{}, in_attr_io{};
    rknn_tensor_mem* in_mem[2] = {nullptr, nullptr};
    // 按需帧快照（NV12）：OCR / 远景 ROI 取原图用
    rknn_tensor_mem* snap_mem = nullptr;
    std::atomic<bool> snap_req{false};
    std::mutex snap_mu;
    bool snap_ready = false;
    int64_t snap_pts = 0;
    std::vector<uint8_t> model_buf;

    int inW = 0, inH = 0, outC = 0, outN = 0;
    // RGA 几何：源帧裁剪矩形 + 目标 letterbox 矩形
    int rga_sx = 0, rga_sy = 0, rga_sw = 0, rga_sh = 0;
    int rga_dx = 0, rga_dy = 0, rga_dw = 0, rga_dh = 0;

    PostCtx post;
    MppLive mpp;

    // Ping-Pong 双缓冲：state 0=空闲 1=就绪 2=生产中/推理中
    std::mutex mu;
    std::condition_variable cv;
    int state[2] = {0, 0};
    int64_t bank_pts[2] = {0, 0};
    bool stop = false;
    std::thread prod_th, cons_th;

    // 结果队列（供 Python 轮询）
    struct Result {
        int64_t pts;
        int count;
        double ready_ms = 0.0;
        FastDetBox boxes[FASTDET_MAX_BOXES];
    };
    std::mutex rmu;
    std::condition_variable rcv;
    std::deque<Result> results;
    std::atomic<uint64_t> dropped{0};

    // 统计
    std::mutex smu;
    uint64_t st_frames = 0, st_inferred = 0;
    double t_rga = 0, t_run = 0, t_get = 0, t_post = 0, t_setio = 0, t_waitfree = 0;
    int last_count = 0;

    bool init(const FastDetCfg& c, std::string& err) {
        cfg = c;
        model_path = c.model_path ? c.model_path : "";
        if (model_path.empty() || cfg.src_w <= 0 || cfg.src_h <= 0) {
            err = "fastdet 配置无效（model/src_w/src_h）";
            return false;
        }
        // 1) 读模型
        FILE* f = fopen(model_path.c_str(), "rb");
        if (!f) { err = "打开模型失败: " + model_path; return false; }
        fseek(f, 0, SEEK_END);
        long sz = ftell(f);
        fseek(f, 0, SEEK_SET);
        if (sz <= 0) { fclose(f); err = "模型文件为空"; return false; }
        model_buf.resize((size_t)sz);
        size_t rd = fread(model_buf.data(), 1, (size_t)sz, f);
        fclose(f);
        if (rd != (size_t)sz) { err = "读取模型失败"; return false; }
        // 2) 初始化 RKNN
        int ret = rknn_init(&rk_ctx, model_buf.data(), (uint32_t)sz, 0, nullptr);
        if (ret != 0) { err = "rknn_init 失败(" + std::to_string(ret) + ")"; return false; }
        rknn_input_output_num io{};
        if (rknn_query(rk_ctx, RKNN_QUERY_IN_OUT_NUM, &io, sizeof(io)) != 0 || io.n_input < 1 ||
            io.n_output < 1) {
            err = "rknn 查询输入输出数失败"; return false;
        }
        in_attr.index = 0;
        out_attr.index = 0;
        if (rknn_query(rk_ctx, RKNN_QUERY_INPUT_ATTR, &in_attr, sizeof(in_attr)) != 0 ||
            rknn_query(rk_ctx, RKNN_QUERY_OUTPUT_ATTR, &out_attr, sizeof(out_attr)) != 0) {
            err = "rknn 查询张量属性失败"; return false;
        }
        if (in_attr.n_dims < 4) { err = "模型输入不是 NHWC 4 维"; return false; }
        inH = (int)in_attr.dims[1];
        inW = (int)in_attr.dims[2];
        if (inH <= 0 || inW <= 0) { err = "模型输入尺寸无效"; return false; }

        // 输出布局：[1, C, N] 通道优先 或 [1, N, C]（按大小判断，YOLO 头 C=4+K << N）
        int d1 = out_attr.n_dims >= 3 ? (int)out_attr.dims[1] : 0;
        int d2 = out_attr.n_dims >= 3 ? (int)out_attr.dims[2] : 0;
        bool anchor_major = false;
        if (d1 > 0 && d2 > 0) {
            if (d1 <= d2) { outC = d1; outN = d2; anchor_major = false; }
            else { outC = d2; outN = d1; anchor_major = true; }
        } else {
            err = "模型输出维度异常"; return false;
        }
        int out_type = (int)out_attr.type;
        if (out_type != RKNN_TENSOR_FLOAT32 && out_type != RKNN_TENSOR_FLOAT16 &&
            out_type != RKNN_TENSOR_INT8) {
            err = "不支持的模型输出类型: " + std::to_string(out_type);
            return false;
        }

        // 3) 几何：整帧 letterbox 或 1:1 局部裁剪（裁剪仍需按模型输入比例缩放）
        int sx = 0, sy = 0, sw = cfg.src_w, sh = cfg.src_h;
        if (cfg.crop_w > 0 && cfg.crop_h > 0) {
            sx = std::max(0, cfg.crop_x);
            sy = std::max(0, cfg.crop_y);
            sw = std::min(cfg.crop_w, cfg.src_w - sx);
            sh = std::min(cfg.crop_h, cfg.src_h - sy);
            if (sw <= 0 || sh <= 0) { err = "裁剪矩形超出源帧范围"; return false; }
        }
        float r = std::min((float)inW / (float)sw, (float)inH / (float)sh);
        int nw = (int)lroundf((float)sw * r);
        int nh = (int)lroundf((float)sh * r);
        float dw = (inW - nw) / 2.0f, dh = (inH - nh) / 2.0f;
        int left = (int)lroundf(dw - 0.1f), top = (int)lroundf(dh - 0.1f);
        rga_sx = sx; rga_sy = sy; rga_sw = sw; rga_sh = sh;
        rga_dx = left; rga_dy = top; rga_dw = nw; rga_dh = nh;
        post.init(outC, outN, anchor_major, out_type, out_attr.scale, out_attr.zp,
                  cfg.conf, r, (float)left, (float)top, (float)sx, (float)sy);

        // 4) RKNN 输入内存（dma-buf）：两块 Bank 用于双缓冲
        in_attr_io = in_attr;
        in_attr_io.type = RKNN_TENSOR_UINT8;
        in_attr_io.fmt = RKNN_TENSOR_NHWC;
        in_attr_io.pass_through = 0;
        in_attr_io.size = (uint32_t)(inH * inW * 3);
        in_attr_io.w_stride = 0;
        in_attr_io.h_stride = 0;
        in_attr_io.size_with_stride = in_attr_io.size;
        for (int i = 0; i < 2; i++) {
            in_mem[i] = rknn_create_mem(rk_ctx, in_attr.size);
            if (in_mem[i] == nullptr) { err = "rknn_create_mem 失败"; return false; }
            // 先把整块输入填成 letterbox 灰（114），后续每帧只写有效内容区
            if (!rga_fill_bg(in_mem[i]->fd, inW, inH, 0x727272)) {
                err = "RGA 填充背景失败"; return false;
            }
        }

        // 4.5) 帧快照内存（NV12）：仅 OCR / 远景 ROI 需要时才拷一份
        snap_mem = rknn_create_mem(rk_ctx, (uint32_t)(cfg.src_w * cfg.src_h * 3 / 2));
        if (snap_mem == nullptr) { err = "rknn_create_mem(快照) 失败"; return false; }
        snap_req.store(false);
        snap_ready = false;

        // 5) MPP 解码器
        if (!mpp.init(err)) return false;

        // 6) 启动生产/消费线程
        stop = false;
        prod_th = std::thread(&Engine::producer_loop, this);
        cons_th = std::thread(&Engine::consumer_loop, this);
        return true;
    }

    int run_bank(int bank, int64_t pts) {
        double t0 = now_ms();
        int ret = rknn_set_io_mem(rk_ctx, in_mem[bank], &in_attr_io);
        double t1 = now_ms();
        if (ret != 0) return -1;
        ret = rknn_run(rk_ctx, nullptr);
        double t2 = now_ms();
        rknn_output outs[1];
        memset(outs, 0, sizeof(outs));
        outs[0].index = 0;
        outs[0].want_float = 0;  // 原生输出（fp16），避免 fp16→fp32 转换的 3~6ms 开销
        ret = rknn_outputs_get_quiet(rk_ctx, outs);
        double t3 = now_ms();
        int nd = 0;
        if (ret == 0 && outs[0].buf) {
            nd = post.run(outs[0].buf);
            // 写入结果队列
            Result res;
            res.pts = pts;
            res.count = std::min<int>((int)post.dets.size(), FASTDET_MAX_BOXES);
            for (int i = 0; i < res.count; i++) {
                const Det& d = post.dets[i];
                res.boxes[i].cls = d.cls;
                res.boxes[i].score = d.score;
                res.boxes[i].x1 = d.x1;
                res.boxes[i].y1 = d.y1;
                res.boxes[i].x2 = d.x2;
                res.boxes[i].y2 = d.y2;
            }
            {
                std::lock_guard<std::mutex> lk(rmu);
                if (results.size() >= 8) {
                    results.pop_front();
                    dropped.fetch_add(1);
                }
                results.push_back(res);
            }
            rcv.notify_one();
        }
        double t4 = now_ms();
        rknn_outputs_release(rk_ctx, 1, outs);
        {
            std::lock_guard<std::mutex> lk(smu);
            st_inferred++;
            t_setio += t1 - t0;
            t_run += t2 - t1;
            t_get += t3 - t2;
            t_post += t4 - t3;
            last_count = nd;
        }
        return nd;
    }

    void producer_loop() {
        pin_current_to_big();
        while (true) {
            {
                std::lock_guard<std::mutex> lk(mu);
                if (stop) break;
            }
            MppFrame frame = nullptr;
            MPP_RET ret = mpp.mpi ? mpp.mpi->decode_get_frame(mpp.ctx, &frame) : MPP_NOK;
            if (ret != MPP_OK || frame == nullptr) {
                usleep(300);
                continue;
            }
            if (mpp_frame_get_info_change(frame)) {
                mpp.mpi->control(mpp.ctx, MPP_DEC_SET_INFO_CHANGE_READY, nullptr);
                mpp_frame_deinit(&frame);
                continue;
            }
            if (mpp_frame_get_errinfo(frame) || mpp_frame_get_discard(frame)) {
                mpp_frame_deinit(&frame);
                continue;
            }
            int fw = (int)mpp_frame_get_width(frame);
            int fh = (int)mpp_frame_get_height(frame);
            int hs = (int)mpp_frame_get_hor_stride(frame);
            int vs = (int)mpp_frame_get_ver_stride(frame);
            int64_t pts = (int64_t)mpp_frame_get_pts(frame);
            if (pts <= 0) pts = mpp.last_pts.load();
            MppBuffer mb = mpp_frame_get_buffer(frame);
            int fd = mb ? mpp_buffer_get_fd(mb) : -1;
            if (fd < 0 || fw <= 0 || fh <= 0) {
                mpp_frame_deinit(&frame);
                continue;
            }
            // 等一块空闲 Bank
            double w0 = now_ms();
            int bank = -1;
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait_for(lk, std::chrono::milliseconds(50),
                            [&]() { return stop || state[0] == 0 || state[1] == 0; });
                if (stop) { mpp_frame_deinit(&frame); break; }
                if (state[0] == 0) bank = 0;
                else if (state[1] == 0) bank = 1;
            }
            if (bank < 0) {
                // 两块都在推理：丢弃这一帧（检测取最新，不阻塞解码线程太久）
                mpp_frame_deinit(&frame);
                continue;
            }
            double r0 = now_ms();
            {
                std::lock_guard<std::mutex> lk(mu);
                state[bank] = 2;
            }
            double t_rga0 = now_ms();
            bool ok = rga_blit_rect(fd, fw, fh, hs, vs,
                                    rga_sx, rga_sy, rga_sw, rga_sh,
                                    in_mem[bank]->fd, inW, inH,
                                    rga_dx, rga_dy, rga_dw, rga_dh);
            double t_rga1 = now_ms();
            // Python 侧点名要一帧原图（OCR/远景 ROI）时，顺带 RGA 拷一份 NV12
            if (ok && snap_req.exchange(false)) {
                std::lock_guard<std::mutex> lk(snap_mu);
                if (rga_copy_nv12(fd, fw, fh, hs, vs, snap_mem->fd, cfg.src_w, cfg.src_h)) {
                    snap_pts = pts;
                    snap_ready = true;
                }
            }
            mpp_frame_deinit(&frame);
            {
                std::lock_guard<std::mutex> lk(smu);
                st_frames++;
                t_rga += t_rga1 - t_rga0;
                t_waitfree += r0 - w0;
            }
            {
                std::lock_guard<std::mutex> lk(mu);
                if (!ok) {
                    state[bank] = 0;
                } else {
                    bank_pts[bank] = pts;
                    state[bank] = 1;
                }
            }
            cv.notify_all();
        }
    }

    void consumer_loop() {
        while (true) {
            int bank = -1;
            int64_t pts = 0;
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait_for(lk, std::chrono::milliseconds(50), [&]() {
                    return stop || state[0] == 1 || state[1] == 1;
                });
                if (stop && state[0] != 1 && state[1] != 1) break;
                if (state[0] == 1) bank = 0;
                else if (state[1] == 1) bank = 1;
                if (bank >= 0) {
                    state[bank] = 2;
                    pts = bank_pts[bank];
                }
            }
            if (bank < 0) continue;
            run_bank(bank, pts);
            {
                std::lock_guard<std::mutex> lk(mu);
                state[bank] = 0;
            }
            cv.notify_all();
        }
    }

    void destroy() {
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
        }
        cv.notify_all();
        rcv.notify_all();
        if (prod_th.joinable()) prod_th.join();
        if (cons_th.joinable()) cons_th.join();
        mpp.destroy();
        if (snap_mem) {
            rknn_destroy_mem(rk_ctx, snap_mem);
            snap_mem = nullptr;
        }
        for (int i = 0; i < 2; i++) {
            if (in_mem[i]) {
                rknn_destroy_mem(rk_ctx, in_mem[i]);
                in_mem[i] = nullptr;
            }
        }
        if (rk_ctx) {
            rknn_destroy(rk_ctx);
            rk_ctx = 0;
        }
    }
};
#endif  // 旧单核实现

// ---------------- 多核零拷贝引擎（IDetectorBackend 实现） ----------------
struct CoreCtx {
    rknn_context ctx = 0;
    rknn_tensor_mem* in_mem[2] = {nullptr, nullptr};
    std::vector<rknn_tensor_mem*> out_mems;  // 零拷贝输出内存：旧模型 1 块，head6 6 块
    int state[2] = {0, 0};  // 0 空闲 1 就绪 2 生产中/推理中
    int64_t bank_pts[2] = {0, 0};
    PostCtx post;
    std::thread th;
};

class RockchipNpuBackend : public IDetectorBackend {
public:
    FastDetCfg cfg{};
    std::string model_path;
    std::string profile_name;

    rknn_tensor_attr in_attr{}, out_attr{}, in_attr_io{}, out_attr_io{};
    bool model_head6 = false;       // 6 输出 head6 模型（CPU 解码）还是旧单输出模型
    Head6View head6_tpl[6];         // head6 各输出属性模板（buf 每帧按 core 填）
    rknn_tensor_attr head6_io[6];   // head6 原生输出 attrs（按 slot 索引）
    std::vector<std::unique_ptr<CoreCtx>> cores;
    int ncores = 1;
    int next_core = 0;

    // 按需帧快照（NV12）：OCR / 远景 ROI 取原图用
    rknn_tensor_mem* snap_mem = nullptr;
    std::atomic<bool> snap_req{false};
    std::mutex snap_mu;
    bool snap_ready = false;
    int64_t snap_pts = 0;
    std::vector<uint8_t> model_buf;

    // 解码帧内存环形缓存（NV12，约 128MB 预算）：每帧 RGA 顺带拷一份，OCR 按检测帧
    // 时间戳取最接近的一帧裁图（不再只能等未来帧+按速度外推），运动估计取最新帧也
    // 不用等按需快照。板端内存充足，用内存换掉等待与位置外推误差。
    std::vector<rknn_tensor_mem*> ring_mem;
    std::vector<int64_t> ring_pts;
    // 槽位引用状态：0=空闲可写可读；>0=被 OCR 侧零拷贝抓帧持有；-1=写线程正在覆盖
    std::vector<int> ring_ref;
    int ring_slots = 0;
    uint64_t ring_seq = 0;
    // 解码线程与 RGA 线程解耦：producer 只负责 MPP decode_get_frame + 选空闲 bank，
    // RGA 缩放/快照/环形缓存拷贝在独立线程完成，两帧之间可并行（更快把 bank 就绪）。
    struct RgaJob {
        MppFrame frame = nullptr;
        int fd = -1;
        int fw = 0, fh = 0, hs = 0, vs = 0;
        int64_t pts = 0;
        int ci = 0, bank = 0;
    };
    std::thread rga_th;
    std::mutex rq_mu;
    std::condition_variable rq_cv;
    std::deque<RgaJob> rq;
    int ring_head = 0;
    std::mutex ring_mu;

    int inW = 0, inH = 0, outC = 0, outN = 0;
    int codec = 0;  // 0=H.264 1=HEVC 2=VP9
    int rga_sx = 0, rga_sy = 0, rga_sw = 0, rga_sh = 0;
    int rga_dx = 0, rga_dy = 0, rga_dw = 0, rga_dh = 0;

    MppLive mpp;

    std::mutex mu;
    std::condition_variable cv;
    std::atomic<bool> stopping{false};
    std::thread prod_th;

    struct Result {
        int64_t pts;
        int count;
        double ready_ms = 0.0;
        FastDetBox boxes[FASTDET_MAX_BOXES];
    };
    std::mutex rmu;
    std::condition_variable rcv;
    std::deque<Result> results;
    std::atomic<uint64_t> dropped{0};
    std::atomic<double> last_out_ready_ms{0.0};

    mutable std::mutex smu;
    uint64_t st_frames = 0, st_inferred = 0;
    double t_rga = 0, t_run = 0, t_get = 0, t_post = 0, t_setio = 0, t_waitfree = 0;
    int last_count = 0;
    // 送包→解码出帧耗时统计：记录最近 256 个送入包的 pts 与时刻，解码拿到同 pts 帧时配对
    struct FeedMark { int64_t pts = 0; double t = 0.0; };
    FeedMark feed_log[256];
    int feed_pos = 0;
    std::mutex feed_mu;
    double t_dec = 0.0;
    uint64_t n_dec = 0;
    // 诊断计数：定位检测断档发生在哪一环（解码丢弃 / 无帧 / 等不到空 bank / RGA 失败）
    std::atomic<uint64_t> a_bad{0};
    std::atomic<uint64_t> a_info{0};
    std::atomic<uint64_t> a_noframe{0};
    std::atomic<uint64_t> a_nofree{0};
    std::atomic<uint64_t> a_rgafail{0};

    const char* name() const override { return "rockchip_npu"; }
    const char* profile() const override { return profile_name.c_str(); }

    bool init(const FastDetCfg& c, std::string& err) {
        cfg = c;
        model_path = c.model_path ? c.model_path : "";
        profile_name = c.profile ? c.profile : "";
        if (model_path.empty() || cfg.src_w <= 0 || cfg.src_h <= 0) {
            err = "fastdet 配置无效（model/src_w/src_h）";
            return false;
        }
        ncores = cfg.npu_cores > 0 ? cfg.npu_cores : 1;
        ncores = std::max(1, std::min(3, ncores));
        codec = cfg.codec;
        // 1) 读模型
        FILE* f = fopen(model_path.c_str(), "rb");
        if (!f) { err = "打开模型失败: " + model_path; return false; }
        fseek(f, 0, SEEK_END);
        long sz = ftell(f);
        fseek(f, 0, SEEK_SET);
        if (sz <= 0) { fclose(f); err = "模型文件为空"; return false; }
        model_buf.resize((size_t)sz);
        size_t rd = fread(model_buf.data(), 1, (size_t)sz, f);
        fclose(f);
        if (rd != (size_t)sz) { err = "读取模型失败"; return false; }

        bool first = true;
        bool anchor_major = false;
        int out_type = 0;
        float out_scale = 0.0f;
        int out_zp = 0;
        float ratio = 1.0f, pad_l = 0.0f, pad_t = 0.0f, crop_x = 0.0f, crop_y = 0.0f;

        for (int ci = 0; ci < ncores; ci++) {
            auto cp = std::make_unique<CoreCtx>();
            CoreCtx* ptr = cp.get();
            int ret = 0;
            if (ci == 0) {
                ret = rknn_init(&ptr->ctx, model_buf.data(), (uint32_t)sz, 0, nullptr);
                if (ret != 0) {
                    err = "rknn_init 失败(" + std::to_string(ret) + ")";
                    return false;
                }
            } else {
                // 共享第一份上下文的只读权重内存（rknn_dup_context），只独立分配输入/输出
                // 激活内存：省一半权重内存，也减少双核同时从 LPDDR 读权重的带宽争用
                ret = rknn_dup_context(&cores[0]->ctx, &ptr->ctx);
                if (ret != 0) {
                    err = "rknn_dup_context 失败(" + std::to_string(ret) + ")";
                    return false;
                }
            }
            if (ncores > 1) {
                // 每个 context 绑定一个 NPU 核（RK3576 双核 / RK3588 三核）
                rknn_set_core_mask(ptr->ctx, (rknn_core_mask)(1u << ci));
            }
            if (first) {
                rknn_input_output_num io{};
                if (rknn_query(ptr->ctx, RKNN_QUERY_IN_OUT_NUM, &io, sizeof(io)) != 0 ||
                    io.n_input < 1 || io.n_output < 1) {
                    err = "rknn 查询输入输出数失败";
                    return false;
                }
                in_attr.index = 0;
                out_attr.index = 0;
                if (rknn_query(ptr->ctx, RKNN_QUERY_INPUT_ATTR, &in_attr, sizeof(in_attr)) != 0) {
                    err = "rknn 查询输入张量属性失败";
                    return false;
                }
                if (in_attr.n_dims < 4) { err = "模型输入不是 NHWC 4 维"; return false; }
                inH = (int)in_attr.dims[1];
                inW = (int)in_attr.dims[2];
                if (inH <= 0 || inW <= 0) { err = "模型输入尺寸无效"; return false; }
                model_head6 = ((int)io.n_output == 6);
                if (model_head6) {
                    // head6：3 尺度各一组 box/cls 原始卷积（6 输出），尾部解码在 CPU 端做
                    static const char* kNames[6] = {"box_p3", "box_p4", "box_p5",
                                                    "cls_p3", "cls_p4", "cls_p5"};
                    bool got[6] = {false, false, false, false, false, false};
                    for (unsigned oi = 0; oi < io.n_output; oi++) {
                        rknn_tensor_attr oa{}; oa.index = oi;
                        if (rknn_query(ptr->ctx, RKNN_QUERY_OUTPUT_ATTR, &oa, sizeof(oa)) != 0) {
                            err = "rknn 查询输出张量属性失败(" + std::to_string(oi) + ")";
                            return false;
                        }
                        int slot = -1;
                        for (int k = 0; k < 6; k++) {
                            if (strncmp(oa.name, kNames[k], strlen(kNames[k])) == 0) { slot = k; break; }
                        }
                        if (slot < 0) {
                            err = std::string("head6 输出名无法识别: ") + oa.name;
                            return false;
                        }
                        if (oa.n_dims < 4) {
                            err = std::string("head6 输出维度异常: ") + oa.name;
                            return false;
                        }
                        rknn_tensor_attr na{}; na.index = oi;
                        if (rknn_query(ptr->ctx, RKNN_QUERY_NATIVE_OUTPUT_ATTR, &na, sizeof(na)) != 0) {
                            err = "rknn 查询原生输出属性失败";
                            return false;
                        }
                        if (na.size_with_stride == 0) na.size_with_stride = na.size;
                        if ((int)na.type != (int)oa.type) {
                            err = "原生输出类型(" + std::to_string((int)na.type) +
                                  ")与模型输出类型(" + std::to_string((int)oa.type) + ")不一致";
                            return false;
                        }
                        if (na.n_dims != 5 || na.dims[4] <= 0 || na.dims[4] > 64) {
                            err = std::string("head6 原生输出不是 NC1HWC2: ") + oa.name;
                            return false;
                        }
                        if (oa.type != RKNN_TENSOR_INT8 && oa.type != RKNN_TENSOR_FLOAT16 &&
                            oa.type != RKNN_TENSOR_FLOAT32) {
                            err = "不支持的 head6 输出类型: " + std::to_string((int)oa.type);
                            return false;
                        }
                        Head6View& v = head6_tpl[slot];
                        v.buf = nullptr;
                        v.type = (int)oa.type; v.scale = oa.scale; v.zp = oa.zp;
                        v.C = (int)oa.dims[1]; v.H = (int)oa.dims[2]; v.W = (int)oa.dims[3];
                        v.native = true;
                        v.C1 = (int)na.dims[1]; v.Hn = (int)na.dims[2];
                        v.Wn = (int)na.dims[3]; v.C0 = (int)na.dims[4];
                        head6_io[slot] = na;
                        got[slot] = true;
                        fprintf(stderr,
                                "[fastdet] head6 out[%u] %s: type=%d C=%d H=%d W=%d "
                                "native[C1=%d Hn=%d Wn=%d C0=%d] stride=%u scale=%.6f zp=%d\n",
                                oi, oa.name, (int)oa.type, v.C, v.H, v.W, v.C1, v.Hn, v.Wn, v.C0,
                                na.size_with_stride, oa.scale, oa.zp);
                    }
                    for (int k = 0; k < 6; k++) {
                        if (!got[k]) {
                            err = std::string("head6 缺少输出: ") + kNames[k];
                            return false;
                        }
                    }
                    out_type = (int)head6_tpl[0].type;
                    outC = 4 + head6_tpl[3].C;
                    outN = 0;
                } else {
                    if (rknn_query(ptr->ctx, RKNN_QUERY_OUTPUT_ATTR, &out_attr, sizeof(out_attr)) != 0) {
                        err = "rknn 查询张量属性失败";
                        return false;
                    }
                    int d1 = out_attr.n_dims >= 3 ? (int)out_attr.dims[1] : 0;
                    int d2 = out_attr.n_dims >= 3 ? (int)out_attr.dims[2] : 0;
                    if (d1 <= 0 || d2 <= 0) { err = "模型输出维度异常"; return false; }
                    if (d1 <= d2) { outC = d1; outN = d2; anchor_major = false; }
                    else { outC = d2; outN = d1; anchor_major = true; }
                    out_type = (int)out_attr.type;
                    if (out_type != RKNN_TENSOR_FLOAT32 && out_type != RKNN_TENSOR_FLOAT16 &&
                        out_type != RKNN_TENSOR_INT8) {
                        err = "不支持的模型输出类型: " + std::to_string(out_type);
                        return false;
                    }
                    out_scale = out_attr.scale;
                    out_zp = out_attr.zp;
                    // 输出零拷贝：查询原生输出张量属性（与 native input 对应），直接绑定
                    // rknn_create_mem 分配的 dma-buf，省掉 rknn_outputs_get 的每帧拷贝 (~1.2ms)
                    out_attr_io.index = 0;
                    if (rknn_query(ptr->ctx, RKNN_QUERY_NATIVE_OUTPUT_ATTR, &out_attr_io,
                                   sizeof(out_attr_io)) != 0) {
                        err = "rknn 查询原生输出属性失败";
                        return false;
                    }
                    if (out_attr_io.size_with_stride == 0)
                        out_attr_io.size_with_stride = out_attr_io.size;
                    if ((int)out_attr_io.type != out_type) {
                        err = "原生输出类型(" + std::to_string((int)out_attr_io.type) +
                              ")与模型输出类型(" + std::to_string(out_type) + ")不一致";
                        return false;
                    }
                    fprintf(stderr,
                            "[fastdet] native out: type=%u fmt=%u size=%u size_stride=%u "
                            "dims=[%u,%u,%u]\n",
                            (unsigned)out_attr_io.type, (unsigned)out_attr_io.fmt,
                            out_attr_io.size, out_attr_io.size_with_stride,
                            out_attr_io.n_dims > 0 ? out_attr_io.dims[0] : 0,
                            out_attr_io.n_dims > 1 ? out_attr_io.dims[1] : 0,
                            out_attr_io.n_dims > 2 ? out_attr_io.dims[2] : 0);
                }
                // 3) 几何：整帧 letterbox 或 1:1 局部裁剪（裁剪仍需按模型输入比例缩放）
                int sx = 0, sy = 0, sw = cfg.src_w, sh = cfg.src_h;
                if (cfg.crop_w > 0 && cfg.crop_h > 0) {
                    sx = std::max(0, cfg.crop_x);
                    sy = std::max(0, cfg.crop_y);
                    sw = std::min(cfg.crop_w, cfg.src_w - sx);
                    sh = std::min(cfg.crop_h, cfg.src_h - sy);
                    if (sw <= 0 || sh <= 0) { err = "裁剪矩形超出源帧范围"; return false; }
                }
                ratio = std::min((float)inW / (float)sw, (float)inH / (float)sh);
                int nw = (int)lroundf((float)sw * ratio);
                int nh = (int)lroundf((float)sh * ratio);
                float dw = (inW - nw) / 2.0f, dh = (inH - nh) / 2.0f;
                int left = (int)lroundf(dw - 0.1f);
                int top = (int)lroundf(dh - 0.1f);
                rga_sx = sx; rga_sy = sy; rga_sw = sw; rga_sh = sh;
                rga_dx = left; rga_dy = top; rga_dw = nw; rga_dh = nh;
                pad_l = (float)left; pad_t = (float)top;
                crop_x = (float)sx; crop_y = (float)sy;
                in_attr_io = in_attr;
                in_attr_io.type = RKNN_TENSOR_UINT8;
                in_attr_io.fmt = RKNN_TENSOR_NHWC;
                in_attr_io.pass_through = 0;
                in_attr_io.size = (uint32_t)(inH * inW * 3);
                in_attr_io.w_stride = 0;
                in_attr_io.h_stride = 0;
                in_attr_io.size_with_stride = in_attr_io.size;
                first = false;
            }
            if (model_head6) {
                ptr->post.init_head6(head6_tpl, inW, inH, cfg.conf, ratio, pad_l, pad_t,
                                     crop_x, crop_y);
            } else {
                ptr->post.init(outC, outN, anchor_major, out_type, out_scale, out_zp,
                               cfg.conf, ratio, pad_l, pad_t, crop_x, crop_y);
            }
            for (int b = 0; b < 2; b++) {
                ptr->in_mem[b] = rknn_create_mem(ptr->ctx, in_attr.size);
                if (ptr->in_mem[b] == nullptr) { err = "rknn_create_mem 失败"; return false; }
                if (!rga_fill_bg(ptr->in_mem[b]->fd, inW, inH, 0x727272)) {
                    err = "RGA 填充背景失败";
                    return false;
                }
            }
            if (model_head6) {
                ptr->out_mems.assign(6, nullptr);
                for (int k = 0; k < 6; k++) {
                    ptr->out_mems[k] = rknn_create_mem(ptr->ctx, head6_io[k].size_with_stride);
                    if (ptr->out_mems[k] == nullptr) {
                        err = "rknn_create_mem(输出) 失败";
                        return false;
                    }
                    ret = rknn_set_io_mem(ptr->ctx, ptr->out_mems[k], &head6_io[k]);
                    if (ret != 0) {
                        err = "rknn_set_io_mem(输出) 失败(" + std::to_string(ret) + ")";
                        return false;
                    }
                }
            } else {
                ptr->out_mems.assign(1, nullptr);
                ptr->out_mems[0] = rknn_create_mem(ptr->ctx, out_attr_io.size_with_stride);
                if (ptr->out_mems[0] == nullptr) {
                    err = "rknn_create_mem(输出) 失败";
                    return false;
                }
                ret = rknn_set_io_mem(ptr->ctx, ptr->out_mems[0], &out_attr_io);
                if (ret != 0) {
                    err = "rknn_set_io_mem(输出) 失败(" + std::to_string(ret) + ")";
                    return false;
                }
            }
            cores.push_back(std::move(cp));
        }

        // 帧快照内存（NV12）：仅 OCR / 远景 ROI 需要时才拷一份
        snap_mem = rknn_create_mem(cores[0]->ctx, (uint32_t)(cfg.src_w * cfg.src_h * 3 / 2));
        if (snap_mem == nullptr) { err = "rknn_create_mem(快照) 失败"; return false; }
        snap_req.store(false);
        snap_ready = false;

        // 解码帧环形缓存：按 256MB 预算分配，1080p 约 80 帧（1.3s），4K 约 20 帧。
        // OCR 队列排到后面的任务可能晚几百毫秒才裁图，缓存窗口要盖住这段延迟，
        // 才能仍取回检测那一刻的画面（板端内存余量充足，用内存换内存对齐精度）。
        {
            size_t frame_bytes = (size_t)cfg.src_w * (size_t)cfg.src_h * 3 / 2;
            const size_t budget = (size_t)256 * 1024 * 1024;
            ring_slots = (int)std::max<size_t>(4, std::min<size_t>(80, budget / std::max<size_t>(frame_bytes, 1)));
            ring_mem.assign((size_t)ring_slots, nullptr);
            ring_pts.assign((size_t)ring_slots, 0);
            ring_ref.assign((size_t)ring_slots, 0);
            for (int i = 0; i < ring_slots; i++) {
                ring_mem[i] = rknn_create_mem(cores[0]->ctx, (uint32_t)frame_bytes);
                if (ring_mem[i] == nullptr) {
                    err = "rknn_create_mem(帧环形缓存) 失败";
                    return false;
                }
            }
            ring_head = 0;
        }

        if (!mpp.init(err, codec)) return false;

        stopping = false;
        rga_th = std::thread(&RockchipNpuBackend::rga_loop, this);
        prod_th = std::thread(&RockchipNpuBackend::producer_loop, this);
        for (int ci = 0; ci < ncores; ci++) {
            cores[ci]->th = std::thread(&RockchipNpuBackend::core_loop, this, ci);
        }
        return true;
    }

    int run_bank(int ci, int bank, int64_t pts) {
        CoreCtx* c = cores[ci].get();
        double t0 = now_ms();
        int ret = rknn_set_io_mem(c->ctx, c->in_mem[bank], &in_attr_io);
        double t1 = now_ms();
        if (ret != 0) return -1;
        ret = rknn_run(c->ctx, nullptr);
        double t2 = now_ms();
        // 输出零拷贝：rknn_run 返回后 runtime 已按默认策略失效输出缓存，可直接读 virt_addr
        double t3 = now_ms();
        int nd = 0;
        bool have_out = model_head6
                            ? (c->out_mems.size() == 6)
                            : (!c->out_mems.empty() && c->out_mems[0] && c->out_mems[0]->virt_addr);
        if (ret == 0 && have_out) {
            if (model_head6) {
                for (int k = 0; k < 6; k++) {
                    c->post.hv[k].buf = c->out_mems[k] ? c->out_mems[k]->virt_addr : nullptr;
                }
                nd = c->post.run_head6();
            } else {
                nd = c->post.run(c->out_mems[0]->virt_addr);
            }
            Result res;
            res.pts = pts;
            res.ready_ms = now_ms();
            res.count = std::min<int>((int)c->post.dets.size(), FASTDET_MAX_BOXES);
            for (int i = 0; i < res.count; i++) {
                const Det& d = c->post.dets[i];
                res.boxes[i].cls = d.cls;
                res.boxes[i].score = d.score;
                res.boxes[i].x1 = d.x1;
                res.boxes[i].y1 = d.y1;
                res.boxes[i].x2 = d.x2;
                res.boxes[i].y2 = d.y2;
            }
            {
                std::lock_guard<std::mutex> lk(rmu);
                if (results.size() >= 8) {
                    results.pop_front();
                    dropped.fetch_add(1);
                }
                results.push_back(res);
            }
            rcv.notify_one();
        }
        double t4 = now_ms();
        {
            std::lock_guard<std::mutex> lk(smu);
            st_inferred++;
            t_setio += t1 - t0;
            t_run += t2 - t1;
            t_get += t3 - t2;
            t_post += t4 - t3;
            last_count = nd;
        }
        return nd;
    }

    void producer_loop() {
        while (true) {
            {
                std::lock_guard<std::mutex> lk(mu);
                if (stopping) break;
            }
            MppFrame frame = nullptr;
            MPP_RET ret = mpp.mpi ? mpp.mpi->decode_get_frame(mpp.ctx, &frame) : MPP_NOK;
            if (ret != MPP_OK || frame == nullptr) {
                a_noframe.fetch_add(1, std::memory_order_relaxed);
                usleep(300);
                continue;
            }
            if (mpp_frame_get_info_change(frame)) {
                a_info.fetch_add(1, std::memory_order_relaxed);
                mpp.mpi->control(mpp.ctx, MPP_DEC_SET_INFO_CHANGE_READY, nullptr);
                mpp_frame_deinit(&frame);
                continue;
            }
            if (mpp_frame_get_errinfo(frame) || mpp_frame_get_discard(frame)) {
                a_bad.fetch_add(1, std::memory_order_relaxed);
                mpp_frame_deinit(&frame);
                continue;
            }
            int fw = (int)mpp_frame_get_width(frame);
            int fh = (int)mpp_frame_get_height(frame);
            int hs = (int)mpp_frame_get_hor_stride(frame);
            int vs = (int)mpp_frame_get_ver_stride(frame);
            int64_t pts = (int64_t)mpp_frame_get_pts(frame);
            if (pts <= 0) pts = mpp.last_pts.load();
            {
                // 送包→解码出帧耗时：配对同 pts 的送入时刻，用于区分解码重排延迟与 Python 等待
                double dec_done = now_ms();
                double ft = 0.0;
                std::lock_guard<std::mutex> lk(feed_mu);
                for (int i = 0; i < 256; i++) {
                    if (feed_log[i].t > 0 && feed_log[i].pts == pts) {
                        ft = feed_log[i].t;
                        feed_log[i].t = 0.0;
                        break;
                    }
                }
                if (ft > 0) {
                    std::lock_guard<std::mutex> lk2(smu);
                    // 跳过启动/首关键帧等热身帧的抖动，统计稳态解码延迟
                    if (st_frames > 60) {
                        t_dec += dec_done - ft;
                        n_dec++;
                    }
                }
            }
            MppBuffer mb = mpp_frame_get_buffer(frame);
            int fd = mb ? mpp_buffer_get_fd(mb) : -1;
            if (fd < 0 || fw <= 0 || fh <= 0) {
                mpp_frame_deinit(&frame);
                continue;
            }
            // 等任意 context 的任意 bank 空闲
            double w0 = now_ms();
            int ci = -1, bank = -1;
            {
                std::unique_lock<std::mutex> lk(mu);
                auto any_free = [&]() {
                    for (auto& cp : cores) {
                        if (cp->state[0] == 0 || cp->state[1] == 0) return true;
                    }
                    return false;
                };
                // 只等极短时间（2ms）就拿帧：推理饱和时若像以前那样等 50ms，解码器
                // 输出会被阻塞，MPP 输入队列随之打满、Python 侧 feed 卡住，低清检测流
                // 内容时间会持续落后实时（实测 60fps 输入 vs ~57fps 推理，5 分钟落后
                // 4.5 秒），与 4K 主码流时间轴对不上。这里改成要么立刻有 bank、要么
                // 直接丢这一帧，让 VPU 始终实时消费码流，只牺牲约 5% 的推理帧。
                cv.wait_for(lk, std::chrono::milliseconds(2),
                            [&]() { return stopping || any_free(); });
                if (stopping) { mpp_frame_deinit(&frame); break; }
                for (int k = 0; k < ncores; k++) {
                    int idx = (next_core + k) % ncores;
                    CoreCtx* cp = cores[idx].get();
                    if (cp->state[0] == 0) { ci = idx; bank = 0; break; }
                    if (cp->state[1] == 0) { ci = idx; bank = 1; break; }
                }
                if (ci >= 0) {
                    next_core = (ci + 1) % ncores;
                    cores[ci]->state[bank] = 2;
                }
            }
            if (ci < 0) {
                a_nofree.fetch_add(1, std::memory_order_relaxed);
                mpp_frame_deinit(&frame);
                continue;
            }
            double r0 = now_ms();
            // 选好 bank 后把 RGA 工作交给独立线程：producer 立即回到 decode_get_frame
            // 取下一帧，使 VPU 解码与上一帧的 RGA 缩放真正并行流水。
            RgaJob job;
            job.frame = frame;
            job.fd = fd;
            job.fw = fw;
            job.fh = fh;
            job.hs = hs;
            job.vs = vs;
            job.pts = pts;
            job.ci = ci;
            job.bank = bank;
            {
                std::unique_lock<std::mutex> lk(rq_mu);
                rq_cv.wait_for(lk, std::chrono::milliseconds(20),
                               [&]() { return stopping || rq.size() < 4; });
                if (stopping) {
                    lk.unlock();
                    mpp_frame_deinit(&frame);
                    break;
                }
                if (rq.size() >= 4) {
                    // RGA 线程极端堵塞：丢这一帧并归还 bank，保持解码器实时消费
                    lk.unlock();
                    {
                        std::lock_guard<std::mutex> mlk(mu);
                        cores[ci]->state[bank] = 0;
                    }
                    a_nofree.fetch_add(1, std::memory_order_relaxed);
                    mpp_frame_deinit(&frame);
                    continue;
                }
                rq.push_back(job);
            }
            rq_cv.notify_one();
            {
                std::lock_guard<std::mutex> lk(smu);
                st_frames++;
                t_waitfree += r0 - w0;
            }
        }
    }

    void rga_loop() {
        pin_current_to_big();
        while (true) {
            RgaJob job;
            {
                std::unique_lock<std::mutex> lk(rq_mu);
                rq_cv.wait(lk, [&]() { return stopping.load() || !rq.empty(); });
                if (rq.empty()) {
                    if (stopping.load()) break;
                    continue;
                }
                job = rq.front();
                rq.pop_front();
            }
            rq_cv.notify_all();
            double t_rga0 = now_ms();
            bool ok = rga_blit_rect(job.fd, job.fw, job.fh, job.hs, job.vs,
                                    rga_sx, rga_sy, rga_sw, rga_sh,
                                    cores[job.ci]->in_mem[job.bank]->fd, inW, inH,
                                    rga_dx, rga_dy, rga_dw, rga_dh);
            double t_rga1 = now_ms();
            if (!ok) a_rgafail.fetch_add(1, std::memory_order_relaxed);
            // 模型输入就绪后立刻发布给 NPU 核线程：环形缓存/按需快照的 RGA 拷贝
            // 挪到发布之后，与推理/下一帧解码重叠，不挡「解码出帧 → 模型输入就绪」。
            {
                std::lock_guard<std::mutex> lk(mu);
                if (!ok) {
                    cores[job.ci]->state[job.bank] = 0;
                } else {
                    cores[job.ci]->bank_pts[job.bank] = job.pts;
                    cores[job.ci]->state[job.bank] = 1;
                }
            }
            if (ok) cv.notify_all();
            if (ok && snap_req.exchange(false)) {
                std::lock_guard<std::mutex> lk(snap_mu);
                if (rga_copy_nv12(job.fd, job.fw, job.fh, job.hs, job.vs,
                                  snap_mem->fd, cfg.src_w, cfg.src_h)) {
                    snap_pts = job.pts;
                    snap_ready = true;
                }
            }
            // 顺带把当前解码帧存入内存环形缓存（RGA 拷贝约 1~2ms）：之后 OCR 可按检测
            // 时间戳直接取回同一帧，运动估计也能立即拿到最新帧。按 30Hz 降频拷贝
            // （隔帧写），环形缓存最近帧年龄仍 ≤33ms，足够 15Hz 运动采样和 OCR 对齐，
            // 同时把每帧的 RGA/DDR 拷贝开销减半，避免拖慢下一帧解码送检。
            if (ok && ring_slots > 0 && ((ring_seq++ & 1) == 0)) {
                // 选一个未被 OCR 持有的槽位写入；RGA 拷贝期间该槽位标记为 -1（写入中），
                // 读侧跳过 -1，避免读到半帧数据。拷贝不在锁内做，避免阻塞抓帧查询。
                int slot = -1;
                {
                    std::lock_guard<std::mutex> rlk(ring_mu);
                    for (int k = 0; k < ring_slots; k++) {
                        int cand = (ring_head + k) % ring_slots;
                        if (ring_ref[cand] == 0 && ring_mem[cand]) {
                            ring_ref[cand] = -1;
                            slot = cand;
                            break;
                        }
                    }
                }
                if (slot >= 0) {
                    bool copied = rga_copy_nv12(job.fd, job.fw, job.fh, job.hs, job.vs,
                                                ring_mem[slot]->fd, cfg.src_w, cfg.src_h);
                    std::lock_guard<std::mutex> rlk(ring_mu);
                    if (copied) {
                        ring_pts[slot] = job.pts;
                        ring_head = (slot + 1) % ring_slots;
                    }
                    ring_ref[slot] = 0;
                }
            }
            mpp_frame_deinit(&job.frame);
            {
                std::lock_guard<std::mutex> lk(smu);
                t_rga += t_rga1 - t_rga0;
            }
        }
    }

    void core_loop(int ci) {
        pin_current_to_big();
        CoreCtx* c = cores[ci].get();
        while (true) {
            int bank = -1;
            int64_t pts = 0;
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait_for(lk, std::chrono::milliseconds(50), [&]() {
                    return stopping || c->state[0] == 1 || c->state[1] == 1;
                });
                if (stopping && c->state[0] != 1 && c->state[1] != 1) break;
                if (c->state[0] == 1) bank = 0;
                else if (c->state[1] == 1) bank = 1;
                if (bank >= 0) {
                    c->state[bank] = 2;
                    pts = c->bank_pts[bank];
                }
            }
            if (bank < 0) continue;
            run_bank(ci, bank, pts);
            {
                std::lock_guard<std::mutex> lk(mu);
                c->state[bank] = 0;
            }
            cv.notify_all();
        }
    }

    int push_frame(const uint8_t* data, size_t len, int64_t pts_ms, bool key) override {
        (void)key;
        if (!data || len == 0 || !mpp.mpi) return -1;
        int rc = mpp.feed(data, (int)len, pts_ms);
        if (rc == 0) {
            std::lock_guard<std::mutex> lk(feed_mu);
            feed_log[feed_pos].pts = pts_ms;
            feed_log[feed_pos].t = now_ms();
            feed_pos = (feed_pos + 1) % 256;
        }
        return rc;
    }

    bool get_latest_boxes(DetectFrame& out, int timeout_ms) override {
        Result res;
        {
            std::unique_lock<std::mutex> lk(rmu);
            if (results.empty()) {
                rcv.wait_for(lk, std::chrono::milliseconds(std::max(0, timeout_ms)),
                             [&]() { return !results.empty(); });
            }
            if (results.empty()) return false;
            // 低延迟：只取最新结果，丢弃消费不及时积压在队列里的旧帧检测结果，
            // 避免 Python 侧按 FIFO 逐帧追旧画面（等待变长、框滞后）
            res = results.back();
            if (results.size() > 1) {
                dropped.fetch_add(results.size() - 1, std::memory_order_relaxed);
            }
            results.clear();
        }
        out.pts_ms = res.pts;
        out.src_w = cfg.src_w;
        out.src_h = cfg.src_h;
        out.ready_ms = res.ready_ms;
        last_out_ready_ms.store(res.ready_ms);
        out.boxes.clear();
        out.boxes.reserve((size_t)res.count);
        for (int i = 0; i < res.count; i++) {
            DetectBox b;
            b.cls = res.boxes[i].cls;
            b.score = res.boxes[i].score;
            b.x1 = res.boxes[i].x1;
            b.y1 = res.boxes[i].y1;
            b.x2 = res.boxes[i].x2;
            b.y2 = res.boxes[i].y2;
            out.boxes.push_back(b);
        }
        return true;
    }

    double last_ready_ms() const override { return last_out_ready_ms.load(); }

    void get_stats(BackendStats& st) const override {
        memset(&st, 0, sizeof(st));
        {
            std::lock_guard<std::mutex> lk(smu);
            st.frames = st_frames;
            st.inferred = st_inferred;
            st.rga_ms = st_frames ? t_rga / st_frames : 0.0;
            st.wait_free_ms = st_frames ? t_waitfree / st_frames : 0.0;
            st.run_ms = st_inferred ? t_run / st_inferred : 0.0;
            st.get_ms = st_inferred ? t_get / st_inferred : 0.0;
            st.post_ms = st_inferred ? t_post / st_inferred : 0.0;
            st.setio_ms = st_inferred ? t_setio / st_inferred : 0.0;
            st.last_count = last_count;
            st.dec_ms = n_dec ? t_dec / (double)n_dec : 0.0;
            st.dec_n = n_dec;
        }
        st.dropped = dropped.load();
        st.in_w = inW;
        st.in_h = inH;
        st.out_type = model_head6 ? (int)head6_tpl[0].type : (int)out_attr.type;
        st.out_c = outC;
        st.out_n = outN;
        st.npu_cores = ncores;
        st.state = 0;
        st.bad_frames = a_bad.load(std::memory_order_relaxed);
        st.info_change = a_info.load(std::memory_order_relaxed);
        st.no_frame = a_noframe.load(std::memory_order_relaxed);
        st.no_free = a_nofree.load(std::memory_order_relaxed);
        st.rga_fail = a_rgafail.load(std::memory_order_relaxed);
        st.feed_err = mpp.feed_errors.load(std::memory_order_relaxed);
        int busy = 0;
        for (const auto& cp : cores) {
            if (cp->state[0] != 0) busy++;
            if (cp->state[1] != 0) busy++;
        }
        st.busy_banks = busy;
    }

    void request_snapshot() override { snap_req.store(true); }

    int get_snapshot(uint8_t* dst, size_t cap, int* out_w, int* out_h,
                     int64_t* out_pts) override {
        std::lock_guard<std::mutex> lk(snap_mu);
        if (!snap_ready || !snap_mem || cores.empty()) return 0;
        int w = cfg.src_w, hh = cfg.src_h;
        int need = w * hh * 3 / 2;
        if (out_w) *out_w = w;
        if (out_h) *out_h = hh;
        if (out_pts) *out_pts = snap_pts;
        if (!dst || cap < (size_t)need) return -1;
        rknn_mem_sync(cores[0]->ctx, snap_mem, RKNN_MEMORY_SYNC_FROM_DEVICE);
        memcpy(dst, snap_mem->virt_addr, (size_t)need);
        snap_ready = false;
        return 1;
    }

    int get_snapshot_near(int64_t want_pts, int64_t max_dist_ms, uint8_t* dst,
                          size_t cap, int* out_w, int* out_h, int64_t* out_pts) {
        if (cores.empty() || ring_slots <= 0) return 0;
        std::lock_guard<std::mutex> lk(ring_mu);
        int slot = -1;
        int64_t best = 0;
        if (want_pts < 0) {
            // 取最新一帧
            for (int k = 1; k <= ring_slots; k++) {
                int i = (ring_head + ring_slots - k) % ring_slots;
                if (ring_pts[i] > 0 && ring_ref[i] == 0) { slot = i; best = ring_pts[i]; break; }
            }
        } else {
            int64_t limit = max_dist_ms > 0 ? max_dist_ms : 120;
            int64_t best_dist = limit + 1;
            for (int i = 0; i < ring_slots; i++) {
                if (ring_pts[i] <= 0 || ring_ref[i] != 0) continue;
                int64_t d = ring_pts[i] >= want_pts ? ring_pts[i] - want_pts
                                                    : want_pts - ring_pts[i];
                if (d < best_dist) { best_dist = d; slot = i; best = ring_pts[i]; }
            }
        }
        if (slot < 0) return 0;
        int w = cfg.src_w, hh = cfg.src_h;
        int need = w * hh * 3 / 2;
        if (out_w) *out_w = w;
        if (out_h) *out_h = hh;
        if (out_pts) *out_pts = best;
        if (!dst || cap < (size_t)need) return -1;
        rknn_mem_sync(cores[0]->ctx, ring_mem[slot], RKNN_MEMORY_SYNC_FROM_DEVICE);
        memcpy(dst, ring_mem[slot]->virt_addr, (size_t)need);
        return 1;
    }

    int grab_frame_fd(int64_t want_pts, int64_t max_dist_ms, int* out_fd,
                      int* out_w, int* out_h, int64_t* out_pts, int* out_slot) {
        if (cores.empty() || ring_slots <= 0) return 0;
        std::lock_guard<std::mutex> lk(ring_mu);
        int slot = -1;
        int64_t best = 0;
        if (want_pts < 0) {
            for (int k = 1; k <= ring_slots; k++) {
                int i = (ring_head + ring_slots - k) % ring_slots;
                if (ring_pts[i] > 0 && ring_ref[i] == 0) { slot = i; best = ring_pts[i]; break; }
            }
        } else {
            int64_t limit = max_dist_ms > 0 ? max_dist_ms : 120;
            int64_t best_dist = limit + 1;
            for (int i = 0; i < ring_slots; i++) {
                if (ring_pts[i] <= 0 || ring_ref[i] != 0) continue;
                int64_t d = ring_pts[i] >= want_pts ? ring_pts[i] - want_pts
                                                    : want_pts - ring_pts[i];
                if (d < best_dist) { best_dist = d; slot = i; best = ring_pts[i]; }
            }
        }
        if (slot < 0 || !ring_mem[slot]) return 0;
        ring_ref[slot] += 1;
        if (out_fd) *out_fd = ring_mem[slot]->fd;
        if (out_w) *out_w = cfg.src_w;
        if (out_h) *out_h = cfg.src_h;
        if (out_pts) *out_pts = best;
        if (out_slot) *out_slot = slot;
        return 1;
    }

    int retain_frame_fd(int slot) {
        if (slot < 0) return 0;
        std::lock_guard<std::mutex> lk(ring_mu);
        if (slot >= ring_slots || ring_ref[slot] <= 0 || !ring_mem[slot]) return 0;
        ring_ref[slot] += 1;
        return 1;
    }

    int release_frame_fd(int slot) {
        if (slot < 0) return -1;
        std::lock_guard<std::mutex> lk(ring_mu);
        if (slot >= ring_slots) return -1;
        if (ring_ref[slot] > 0) ring_ref[slot] -= 1;
        return 0;
    }

    void stop() override {
        {
            std::lock_guard<std::mutex> lk(mu);
            stopping = true;
        }
        cv.notify_all();
        rcv.notify_all();
        rq_cv.notify_all();
    }

    void destroy() {
        stop();
        if (prod_th.joinable()) prod_th.join();
        if (rga_th.joinable()) rga_th.join();
        for (auto& cp : cores) {
            if (cp && cp->th.joinable()) cp->th.join();
        }
        mpp.destroy();
        if (snap_mem) {
            if (!cores.empty() && cores[0]->ctx) {
                rknn_destroy_mem(cores[0]->ctx, snap_mem);
            }
            snap_mem = nullptr;
        }
        for (auto* m : ring_mem) {
            if (m && !cores.empty() && cores[0]->ctx) {
                rknn_destroy_mem(cores[0]->ctx, m);
            }
        }
        ring_mem.clear();
        ring_pts.clear();
        ring_ref.clear();
        ring_slots = 0;
        for (auto& cp : cores) {
            if (!cp) continue;
            for (int b = 0; b < 2; b++) {
                if (cp->in_mem[b]) {
                    rknn_destroy_mem(cp->ctx, cp->in_mem[b]);
                    cp->in_mem[b] = nullptr;
                }
            }
            for (auto* m : cp->out_mems) {
                if (m) rknn_destroy_mem(cp->ctx, m);
            }
            cp->out_mems.clear();
            if (cp->ctx) {
                rknn_destroy(cp->ctx);
                cp->ctx = 0;
            }
        }
        cores.clear();
    }
};

}  // namespace

extern "C" {

void* fastdet_create(const FastDetCfg* cfg, char* err, int err_len) {
    if (err && err_len > 0) err[0] = '\0';
    if (!cfg) {
        if (err && err_len > 0) snprintf(err, err_len, "cfg 为空");
        return nullptr;
    }
    RockchipNpuBackend* eng = new RockchipNpuBackend();
    std::string msg;
    if (!eng->init(*cfg, msg)) {
        if (err && err_len > 0) snprintf(err, err_len, "%s", msg.c_str());
        eng->destroy();
        delete eng;
        return nullptr;
    }
    return eng;
}

void fastdet_destroy(void* h) {
    if (!h) return;
    RockchipNpuBackend* eng = (RockchipNpuBackend*)h;
    eng->destroy();
    delete eng;
}

int fastdet_feed(void* h, const uint8_t* data, int len, int64_t pts_ms, int key) {
    if (!h || !data || len <= 0) return -1;
    return ((RockchipNpuBackend*)h)->push_frame(data, (size_t)len, pts_ms, key != 0);
}

int fastdet_wait(void* h, int timeout_ms, FastDetBox* boxes, int max_boxes,
                 int* out_count, int64_t* out_pts_ms) {
    if (!h) return 0;
    DetectFrame df;
    if (!((RockchipNpuBackend*)h)->get_latest_boxes(df, timeout_ms)) return 0;
    int total = (int)df.boxes.size();
    int n = std::min(total, std::max(0, max_boxes));
    if (boxes && n > 0) {
        for (int i = 0; i < n; i++) {
            boxes[i].cls = df.boxes[i].cls;
            boxes[i].score = df.boxes[i].score;
            boxes[i].x1 = df.boxes[i].x1;
            boxes[i].y1 = df.boxes[i].y1;
            boxes[i].x2 = df.boxes[i].x2;
            boxes[i].y2 = df.boxes[i].y2;
        }
    }
    if (out_count) *out_count = total;
    if (out_pts_ms) *out_pts_ms = df.pts_ms;
    return 1;
}

double fastdet_last_ready_ms(void* h) {
    if (!h) return 0.0;
    return ((RockchipNpuBackend*)h)->last_ready_ms();
}

int fastdet_stats(void* h, FastDetStats* st) {
    if (!h || !st) return -1;
    BackendStats bs;
    ((RockchipNpuBackend*)h)->get_stats(bs);
    memset(st, 0, sizeof(*st));
    st->frames = bs.frames;
    st->inferred = bs.inferred;
    st->dropped = bs.dropped;
    st->bad_frames = bs.bad_frames;
    st->info_change = bs.info_change;
    st->no_frame = bs.no_frame;
    st->no_free = bs.no_free;
    st->rga_fail = bs.rga_fail;
    st->feed_err = bs.feed_err;
    st->rga_ms = bs.rga_ms;
    st->run_ms = bs.run_ms;
    st->get_ms = bs.get_ms;
    st->post_ms = bs.post_ms;
    st->setio_ms = bs.setio_ms;
    st->wait_free_ms = bs.wait_free_ms;
    st->last_count = bs.last_count;
    st->in_w = bs.in_w;
    st->in_h = bs.in_h;
    st->out_type = bs.out_type;
    st->out_c = bs.out_c;
    st->out_n = bs.out_n;
    st->state = bs.state;
    st->npu_cores = bs.npu_cores;
    st->busy_banks = bs.busy_banks;
    st->dec_ms = bs.dec_ms;
    st->dec_n = bs.dec_n;
    return 0;
}

int fastdet_request_snapshot(void* h) {
    if (!h) return -1;
    ((RockchipNpuBackend*)h)->request_snapshot();
    return 0;
}

int fastdet_get_snapshot(void* h, uint8_t* dst, int capacity,
                         int* out_w, int* out_h, int64_t* out_pts_ms) {
    if (!h) return 0;
    return ((RockchipNpuBackend*)h)->get_snapshot(dst, (size_t)std::max(0, capacity),
                                                  out_w, out_h, out_pts_ms);
}

int fastdet_get_snapshot_near(void* h, int64_t want_pts_ms, int64_t max_dist_ms,
                              uint8_t* dst, int capacity,
                              int* out_w, int* out_h, int64_t* out_pts_ms) {
    if (!h) return 0;
    return ((RockchipNpuBackend*)h)->get_snapshot_near(
        want_pts_ms, max_dist_ms, dst, (size_t)std::max(0, capacity),
        out_w, out_h, out_pts_ms);
}

int fastdet_grab_frame_fd(void* h, int64_t want_pts_ms, int64_t max_dist_ms,
                          int* out_fd, int* out_w, int* out_h,
                          int64_t* out_pts_ms, int* out_slot) {
    if (!h) return 0;
    return ((RockchipNpuBackend*)h)->grab_frame_fd(
        want_pts_ms, max_dist_ms, out_fd, out_w, out_h, out_pts_ms, out_slot);
}

int fastdet_retain_frame_fd(void* h, int slot) {
    if (!h) return 0;
    return ((RockchipNpuBackend*)h)->retain_frame_fd(slot);
}

int fastdet_release_frame_fd(void* h, int slot) {
    if (!h) return -1;
    return ((RockchipNpuBackend*)h)->release_frame_fd(slot);
}

}  // extern "C"
