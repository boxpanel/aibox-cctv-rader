// 跨平台检测后端统一接口（C++ 层）。
// 所有后端（RockchipNpuBackend / 后续 DesktopGpuBackend）实现同一套
// push_frame() + get_latest_boxes() 协议，上层业务只依赖 DetectFrame。
#ifndef DETECTOR_BACKEND_H
#define DETECTOR_BACKEND_H

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

struct DetectBox {
    int32_t cls = 0;
    float score = 0.0f;
    float x1 = 0.0f, y1 = 0.0f, x2 = 0.0f, y2 = 0.0f;
};

struct DetectFrame {
    int64_t pts_ms = 0;
    int32_t src_w = 0;
    int32_t src_h = 0;
    double ready_ms = 0.0;  // 后处理完成/结果入队时刻（CLOCK_MONOTONIC，ms）
    std::vector<DetectBox> boxes;
};

struct BackendStats {
    uint64_t frames = 0;
    uint64_t inferred = 0;
    uint64_t dropped = 0;
    // 诊断计数：排查「检测结果断档」是解码丢帧、等不到空缓冲还是 RGA 失败
    uint64_t bad_frames = 0;   // MPP 解出但带 errinfo/discard 被丢弃的帧
    uint64_t info_change = 0;  // 解码参数变化帧
    uint64_t no_frame = 0;     // decode_get_frame 无帧次数（轮询）
    uint64_t no_free = 0;      // 等不到空闲 bank 被丢弃的帧
    uint64_t rga_fail = 0;     // RGA 缩放失败次数
    uint64_t feed_err = 0;     // MPP 喂包失败次数
    double rga_ms = 0.0;
    double run_ms = 0.0;
    double get_ms = 0.0;
    double post_ms = 0.0;
    double setio_ms = 0.0;
    double wait_free_ms = 0.0;
    int32_t last_count = 0;
    int32_t in_w = 0, in_h = 0;
    int32_t out_type = 0, out_c = 0, out_n = 0;
    int32_t npu_cores = 1;
    int32_t state = 0;
    int32_t busy_banks = 0;    // 统计时刻被占用（就绪/推理中）的 bank 数
    double dec_ms = 0.0;       // 送包→MPP 解码出帧的平均耗时（含解码重排）
    uint64_t dec_n = 0;        // 上述平均值的样本数（用于差分出逐帧样本）
};

class IDetectorBackend {
public:
    virtual ~IDetectorBackend() = default;
    virtual const char* name() const = 0;
    virtual const char* profile() const = 0;
    virtual void stop() = 0;
    // 送一帧压缩码流（H.264 Annex-B）；返回 0 成功
    virtual int push_frame(const uint8_t* data, size_t len, int64_t pts_ms, bool key) = 0;
    // 取一帧检测结果（统一输出协议）；有结果返回 true
    virtual bool get_latest_boxes(DetectFrame& out, int timeout_ms) = 0;
    virtual void get_stats(BackendStats& st) const = 0;
    virtual void request_snapshot() = 0;
    virtual int get_snapshot(uint8_t* dst, size_t cap, int* out_w, int* out_h,
                             int64_t* out_pts) = 0;
    // 最近返回结果的后处理完成时刻（CLOCK_MONOTONIC ms），用于真实取帧等待耗时
    virtual double last_ready_ms() const { return 0.0; }
};

#endif  // DETECTOR_BACKEND_H
