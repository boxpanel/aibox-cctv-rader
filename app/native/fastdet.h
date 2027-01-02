/* 原生零拷贝检测管线 C ABI（RK3568/RK3588 板端）
 *
 * 链路：MPP 硬解（dma-buf fd）→ RGA 缩放/裁剪直接写入 rknn_create_mem 物理内存
 *      → rknn_run（双缓冲 Ping-Pong 异步）→ C++ 后处理（阈值过滤 + 反量化 + NMS）。
 * Python 侧通过 app/fastdet.py（ctypes）调用，见 tools/build_fastdet.sh。
 */
#ifndef FASTDET_H
#define FASTDET_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define FASTDET_MAX_BOXES 64

typedef struct FastDetBox {
    int32_t cls;      /* 类别 id（COCO 80 类索引） */
    float score;      /* 置信度 */
    float x1, y1, x2, y2; /* 源检测帧像素坐标 */
} FastDetBox;

typedef struct FastDetCfg {
    const char* model_path;
    int32_t src_w;    /* 检测流帧宽（解码输出尺寸） */
    int32_t src_h;
    float conf;       /* 正式置信度阈值；内部按 conf*0.5 粗筛，弱检出交给 Python 过滤 */
    /* 1:1 局部裁剪的源像素矩形；crop_w<=0 表示整帧缩放 letterbox（RGA 缩放约 2ms，
     * 裁剪 640x384 约 0.6ms） */
    int32_t crop_x;
    int32_t crop_y;
    int32_t crop_w;
    int32_t crop_h;
    int32_t npu_cores; /* NPU 并发 context 数：RK3568=1；RK3576=2；RK3588=3（>1 时各自绑定核心） */
    const char* profile; /* 当前路由档位名（npu_single_balanced / npu_dual_highres 等） */
    int32_t codec;     /* 检测流编码：0=H.264 1=HEVC 2=VP9（MPP 解码器选择） */
} FastDetCfg;

typedef struct FastDetStats {
    uint64_t frames;      /* 解码并做过 RGA 的帧数 */
    uint64_t inferred;    /* NPU 推理帧数 */
    uint64_t dropped;     /* 结果队列积压丢弃数 */
    uint64_t bad_frames;  /* MPP 解出但带 errinfo/discard 被丢弃的帧数 */
    uint64_t info_change; /* 解码参数变化帧数 */
    uint64_t no_frame;    /* decode_get_frame 无帧轮询次数 */
    uint64_t no_free;     /* 等不到空闲 bank 被丢弃的帧数 */
    uint64_t rga_fail;    /* RGA 缩放失败次数 */
    uint64_t feed_err;    /* MPP 喂包失败次数 */
    double rga_ms;        /* 平均 RGA 前处理耗时 */
    double run_ms;        /* 平均 rknn_run 耗时 */
    double get_ms;        /* 平均 rknn_outputs_get 耗时 */
    double post_ms;       /* 平均 C++ 后处理耗时 */
    double setio_ms;      /* 平均 rknn_set_io_mem 耗时 */
    double wait_free_ms;  /* 生产者等空缓冲平均耗时 */
    int32_t last_count;   /* 最近一帧检出数（粗筛后） */
    int32_t in_w, in_h;   /* 模型输入尺寸 */
    int32_t out_type;     /* 模型输出张量类型 */
    int32_t out_c, out_n; /* 模型输出 [C, N] */
    int32_t state;        /* 0 正常 */
    int32_t npu_cores;    /* 实际启用的 NPU context 数 */
    int32_t busy_banks;   /* 统计时刻被占用（就绪/推理中）的 bank 数 */
    double dec_ms;        /* 送包→解码出帧平均耗时（含解码与 B 帧重排） */
    uint64_t dec_n;       /* dec_ms 的样本数（差分算 p95/抖动用） */
} FastDetStats;

/* 创建引擎：加载 .rknn、分配两个 rknn 输入内存、启动解码+推理线程。
 * 失败返回 NULL，err 写入原因。 */
void* fastdet_create(const FastDetCfg* cfg, char* err, int err_len);

void fastdet_destroy(void* h);

/* 送入一个访问单元（包，编码见 cfg.codec：H.264 Annex-B / VP9 裸帧）。
 * pts_ms 为显示时间轴毫秒，原样随结果返回。
 * 返回 0 成功，非 0 失败（MPP 输入队列满等）。 */
int fastdet_feed(void* h, const uint8_t* data, int len, int64_t pts_ms, int key);

/* 等待一帧推理结果（最多 timeout_ms）。有结果返回 1，超时返回 0。
 * boxes 最多写 max_boxes 个，out_class 返回截断前的总数。 */
int fastdet_wait(void* h, int timeout_ms, FastDetBox* boxes, int max_boxes,
                 int* out_count, int64_t* out_pts_ms);

/* 最近一次 fastdet_wait 返回结果的后处理完成时刻（CLOCK_MONOTONIC，毫秒）；
 * Python 用 perf_counter()*1000 相减得到真实「结果就绪→Python 取帧」等待耗时。 */
double fastdet_last_ready_ms(void* h);

/* 读取累计统计与平均耗时，返回 0。 */
int fastdet_stats(void* h, FastDetStats* st);

/* 按需抓取最近一帧解码图（NV12，CPU 可读）：OCR/远景 ROI 用，避免 Python 侧再解一路
 * 硬解与原生 MPP 争用 VPU。
 *   fastdet_request_snapshot: 标记下一帧顺带用 RGA 拷一份 NV12 到快照内存；
 *   fastdet_get_snapshot: 已有快照则拷贝到 dst，返回 1；无快照返回 0；容量不足返回 -1。 */
int fastdet_request_snapshot(void* h);
int fastdet_get_snapshot(void* h, uint8_t* dst, int capacity,
                         int* out_w, int* out_h, int64_t* out_pts_ms);

/* 从帧环形缓存取最接近 want_pts_ms 的一帧（want_pts_ms<0 取最新帧），
 * 距离超过 max_dist_ms 返回 0；一般无需先 request_snapshot。 */
int fastdet_get_snapshot_near(void* h, int64_t want_pts_ms, int64_t max_dist_ms,
                              uint8_t* dst, int capacity,
                              int* out_w, int* out_h, int64_t* out_pts_ms);

/* 零拷贝抓帧：直接返回环形缓存槽位的 dma-buf fd（NV12，无 CPU 拷贝），供 RGA 裁剪。
 * 槽位带引用计数，抓取期间写线程不会复用该槽位；用完必须调用 retain/release 配对释放。
 *   fastdet_grab_frame_fd 成功返回 1，out_fd/out_slot 可用于后续 RGA 与释放；
 *   fastdet_retain_frame_fd 对已抓取槽位追加一个引用（同批多任务共用一帧）；
 *   fastdet_release_frame_fd 释放一个引用。 */
int fastdet_grab_frame_fd(void* h, int64_t want_pts_ms, int64_t max_dist_ms,
                          int* out_fd, int* out_w, int* out_h,
                          int64_t* out_pts_ms, int* out_slot);
int fastdet_retain_frame_fd(void* h, int slot);
int fastdet_release_frame_fd(void* h, int slot);

#ifdef __cplusplus
}
#endif

#endif /* FASTDET_H */
