// 车牌检测/识别原生 C API 零拷贝推理（RKNN + RGA）
//
// PlateDetectorNative:
//   输入 BGR numpy 裁图 -> RGA 硬件缩放/letterbox + BGR->RGB 写入 rknn_create_mem 输入缓冲
//   -> rknn_set_io_mem + rknn_run -> 直接从原生输出 dma-buf 解码 2 类 + 4 角点并做类内 NMS，
//   返回 [(cls, score, [x1,y1,x2,y2], [[x,y]x4])]，格式与 Python decode_pose 一致。
// PlateRecognizerNative:
//   输入 168x48 BGR numpy（Python 侧保持原有 cv2.resize/TTA 预处理与精度）
//   -> 按模型 w_stride=176 写入 rknn 输入 dma-buf -> 零拷贝读取 FP16 chars/color 输出
//   -> C++ 侧 softmax + CTC 贪心去重 + 颜色 argmax，返回 (text, conf, color_idx, color_conf)。
// rknn_run 期间释放 Python GIL，避免后台 OCR 阻塞主检测线程。
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include "rknn_api.h"
#include "im2d.h"
#include "rga.h"

namespace plate_native {

namespace py = pybind11;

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
    std::memcpy(&out, &f, 4);
    return out;
}

inline bool load_model_file(const std::string& path, std::vector<uint8_t>& buf, std::string& err) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) { err = "打开模型失败: " + path; return false; }
    std::fseek(f, 0, SEEK_END);
    long sz = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    if (sz <= 0) { std::fclose(f); err = "模型文件为空: " + path; return false; }
    buf.resize((size_t)sz);
    size_t rd = std::fread(buf.data(), 1, (size_t)sz, f);
    std::fclose(f);
    if (rd != (size_t)sz) { err = "读取模型失败: " + path; return false; }
    return true;
}

inline bool rga_fill_fd(int fd, int W, int H, int color) {
    rga_buffer_t dst = wrapbuffer_fd_t(fd, W, H, W, H, RK_FORMAT_RGB_888);
    im_rect rect{0, 0, W, H};
    return imfill_t(dst, rect, color, 1) == IM_STATUS_SUCCESS;
}

inline bool rga_letterbox_bgr_rgb(const uint8_t* src, int sw, int sh, int sws,
                                  int dst_fd, int W, int H,
                                  int dx, int dy, int dw, int dh) {
    rga_buffer_t s = wrapbuffer_virtualaddr_t((void*)src, sw, sh, sws, sh, RK_FORMAT_BGR_888);
    rga_buffer_t d = wrapbuffer_fd_t(dst_fd, W, H, W, H, RK_FORMAT_RGB_888);
    rga_buffer_t p;
    std::memset(&p, 0, sizeof(p));
    im_rect sr{0, 0, sw, sh};
    im_rect dr{dx, dy, dw, dh};
    im_rect pr{0, 0, 0, 0};
    return improcess(s, d, p, sr, dr, pr, 0) == IM_STATUS_SUCCESS;
}

// NV12 dma-buf 源帧 → 指定矩形裁剪并转 BGR888 输出到 numpy 连续内存（RGA 硬件完成
// 裁剪 + CSC，Python 侧不再整帧转换再切片；sx/sy/cw/ch 需偶数对齐由调用方保证）。
inline py::array_t<uint8_t> crop_nv12_fd_bgr(int fd, int sw, int sh,
                                             int sx, int sy, int cw, int ch) {
    if (fd < 0 || sw <= 0 || sh <= 0 || cw <= 0 || ch <= 0)
        throw std::runtime_error("crop_nv12_fd_bgr 参数非法");
    if (sx < 0 || sy < 0 || sx + cw > sw || sy + ch > sh)
        throw std::runtime_error("crop_nv12_fd_bgr 区域越界");
    if ((sx & 1) || (sy & 1) || (cw & 1) || (ch & 1))
        throw std::runtime_error("crop_nv12_fd_bgr 需要 NV12 偶数对齐矩形");
    py::array_t<uint8_t> out({ch, cw, 3});
    uint8_t* dst_ptr = (uint8_t*)out.mutable_data();
    // RGA（尤其 RK3568 的 RGA2）对 RGB888 输出行跨步对齐要求更严：直接写紧凑 numpy 或
    // 4 像素对齐缓冲时，RGA 会按对齐后的跨步越界写，破坏 glibc 堆（free 时报
    // “double free or corruption (!prev)”）。这里统一先写到 64 像素对齐跨步的临时
    // 缓冲（额外留 4KB 余量），RGA 完成后再逐行拷回紧凑 numpy。
    const int pw = (cw + 63) & ~63;
    std::vector<uint8_t> tmp((size_t)pw * (size_t)ch * 3 + 4096, 0);
    uint8_t* rga_dst = tmp.data();
    IM_STATUS st = IM_STATUS_FAILED;
    {
        py::gil_scoped_release rel;
        rga_buffer_t s = wrapbuffer_fd_t(fd, sw, sh, sw, sh, RK_FORMAT_YCbCr_420_SP);
        rga_buffer_t d = wrapbuffer_virtualaddr_t((void*)rga_dst, cw, ch, pw, ch,
                                                  RK_FORMAT_BGR_888);
        rga_buffer_t p;
        std::memset(&p, 0, sizeof(p));
        im_rect sr{sx, sy, cw, ch};
        im_rect dr{0, 0, cw, ch};
        im_rect pr{0, 0, 0, 0};
        st = improcess(s, d, p, sr, dr, pr, 0);
        if (st == IM_STATUS_SUCCESS) {
            for (int y = 0; y < ch; y++) {
                std::memcpy(dst_ptr + (size_t)y * (size_t)cw * 3,
                            tmp.data() + (size_t)y * (size_t)pw * 3,
                            (size_t)cw * 3);
            }
        }
    }
    if (st != IM_STATUS_SUCCESS)
        throw std::runtime_error(std::string("RGA NV12 裁剪转 BGR 失败: ") + imStrError(st));
    return out;
}

struct PoseDet {
    int cls = 0;
    float score = 0.0f;
    float box[4] = {0, 0, 0, 0};
    float quad[4][2] = {{0, 0}, {0, 0}, {0, 0}, {0, 0}};
};

inline float iou_xyxy(const PoseDet& a, const PoseDet& b) {
    float ix1 = std::max(a.box[0], b.box[0]);
    float iy1 = std::max(a.box[1], b.box[1]);
    float ix2 = std::min(a.box[2], b.box[2]);
    float iy2 = std::min(a.box[3], b.box[3]);
    float iw = std::max(0.0f, ix2 - ix1);
    float ih = std::max(0.0f, iy2 - iy1);
    float inter = iw * ih;
    float ua = (a.box[2] - a.box[0]) * (a.box[3] - a.box[1])
             + (b.box[2] - b.box[0]) * (b.box[3] - b.box[1]) - inter;
    return ua > 0.0f ? inter / ua : 0.0f;
}

class PlateDetectorNative {
public:
    PlateDetectorNative(const std::string& model_path, int core_mask)
        : path_(model_path) {
        std::vector<uint8_t> model;
        std::string err;
        if (!load_model_file(model_path, model, err)) throw std::runtime_error(err);
        int ret = rknn_init(&ctx_, model.data(), (uint32_t)model.size(), 0, nullptr);
        if (ret != 0) throw std::runtime_error("rknn_init 失败(" + std::to_string(ret) + ")");
        if (core_mask > 0) rknn_set_core_mask(ctx_, (rknn_core_mask)core_mask);

        rknn_input_output_num io;
        std::memset(&io, 0, sizeof(io));
        if (rknn_query(ctx_, RKNN_QUERY_IN_OUT_NUM, &io, sizeof(io)) != 0 ||
            io.n_input < 1 || io.n_output < 1) {
            release();
            throw std::runtime_error("车牌检测模型 IO 数量异常");
        }
        if (io.n_input != 1 || io.n_output != 1) {
            release();
            throw std::runtime_error("车牌检测模型需要单输入单输出");
        }
        in_attr_ = {};
        in_attr_.index = 0;
        if (rknn_query(ctx_, RKNN_QUERY_INPUT_ATTR, &in_attr_, sizeof(in_attr_)) != 0) {
            release();
            throw std::runtime_error("查询车牌检测输入属性失败");
        }
        if (in_attr_.n_dims < 4) {
            release();
            throw std::runtime_error("车牌检测输入不是 4 维 NHWC");
        }
        in_h_ = (int)in_attr_.dims[1];
        in_w_ = (int)in_attr_.dims[2];
        if (in_h_ <= 0 || in_w_ <= 0 || in_attr_.dims[3] != 3) {
            release();
            throw std::runtime_error("车牌检测输入尺寸异常");
        }
        in_io_ = in_attr_;
        in_io_.type = RKNN_TENSOR_UINT8;
        in_io_.fmt = RKNN_TENSOR_NHWC;
        in_io_.pass_through = 0;
        in_io_.size = (uint32_t)(in_w_ * in_h_ * 3);
        in_io_.w_stride = 0;
        in_io_.h_stride = 0;
        in_io_.size_with_stride = in_io_.size;
        in_mem_ = rknn_create_mem(ctx_, in_io_.size);
        if (!in_mem_) {
            release();
            throw std::runtime_error("车牌检测输入 rknn_create_mem 失败");
        }
        if (!rga_fill_fd(in_mem_->fd, in_w_, in_h_, 0x727272)) {
            release();
            throw std::runtime_error("车牌检测 RGA 背景填充失败");
        }

        out_attr_ = {};
        out_attr_.index = 0;
        if (rknn_query(ctx_, RKNN_QUERY_OUTPUT_ATTR, &out_attr_, sizeof(out_attr_)) != 0) {
            release();
            throw std::runtime_error("查询车牌检测输出属性失败");
        }
        out_native_ = {};
        out_native_.index = 0;
        if (rknn_query(ctx_, RKNN_QUERY_NATIVE_OUTPUT_ATTR, &out_native_, sizeof(out_native_)) != 0) {
            release();
            throw std::runtime_error("查询车牌检测原生输出属性失败");
        }
        if (out_native_.size_with_stride == 0) out_native_.size_with_stride = out_native_.size;
        if (out_attr_.n_dims < 3 || out_attr_.dims[1] < 4 + 2) {
            release();
            throw std::runtime_error("车牌检测输出维度异常");
        }
        out_c_ = (int)out_attr_.dims[1];
        out_n_ = (int)out_attr_.dims[2];
        out_type_ = (int)out_attr_.type;
        if (out_type_ != RKNN_TENSOR_FLOAT16 && out_type_ != RKNN_TENSOR_FLOAT32) {
            release();
            throw std::runtime_error("车牌检测输出类型不支持: " + std::to_string(out_type_));
        }
        out_mem_ = rknn_create_mem(ctx_, out_native_.size_with_stride);
        if (!out_mem_) {
            release();
            throw std::runtime_error("车牌检测输出 rknn_create_mem 失败");
        }
        ret = rknn_set_io_mem(ctx_, out_mem_, &out_native_);
        if (ret != 0) {
            release();
            throw std::runtime_error("车牌检测输出 set_io_mem 失败(" + std::to_string(ret) + ")");
        }
    }

    ~PlateDetectorNative() { release(); }

    void release() {
        std::lock_guard<std::mutex> lk(mu_);
        if (ctx_ != 0) {
            if (src_mem_) { rknn_destroy_mem(ctx_, src_mem_); src_mem_ = nullptr; }
            if (in_mem_) { rknn_destroy_mem(ctx_, in_mem_); in_mem_ = nullptr; }
            if (out_mem_) { rknn_destroy_mem(ctx_, out_mem_); out_mem_ = nullptr; }
            rknn_destroy(ctx_);
            ctx_ = 0;
        }
    }

    const std::string& path() const { return path_; }
    int out_c() const { return out_c_; }
    int out_n() const { return out_n_; }

    py::list detect_bgr(py::object img_obj, float conf) {
        if (ctx_ == 0) throw std::runtime_error("车牌检测原生后端已释放");
        py::array_t<uint8_t, py::array::c_style | py::array::forcecast> arr(img_obj);
        auto info = arr.request();
        if (info.ndim != 3 || info.shape[2] != 3 || info.shape[0] <= 0 || info.shape[1] <= 0) {
            throw std::runtime_error("detect_bgr 需要 HxWx3 uint8 BGR 数组");
        }
        const uint8_t* src = (const uint8_t*)info.ptr;
        int sh = (int)info.shape[0], sw = (int)info.shape[1];
        std::vector<PoseDet> dets;
        std::string err;
        {
            py::gil_scoped_release rel;
            std::lock_guard<std::mutex> lk(mu_);
            try {
                if (sw < 2 || sh < 2) throw std::runtime_error("裁图尺寸过小");
                // 与 app/edge_infer.py::letterbox 保持一致的几何（round 用 nearbyint 模拟 Python round）
                float r = std::min((float)in_w_ / (float)sw, (float)in_h_ / (float)sh);
                int nw = (int)std::nearbyint((float)sw * r);
                int nh = (int)std::nearbyint((float)sh * r);
                if (nw < 1) nw = 1;
                if (nh < 1) nh = 1;
                float dw = ((float)in_w_ - (float)nw) / 2.0f;
                float dh = ((float)in_h_ - (float)nh) / 2.0f;
                int left = (int)std::nearbyint(dw - 0.1f);
                int top = (int)std::nearbyint(dh - 0.1f);
                if (left < 0) left = 0;
                if (top < 0) top = 0;
                if (left + nw > in_w_) nw = in_w_ - left;
                if (top + nh > in_h_) nh = in_h_ - top;
                if (nw < 1 || nh < 1) throw std::runtime_error("letterbox 尺寸无效");

                // RGA RGB888 要求源行跨步 4 像素对齐：已对齐时直接复用 numpy 连续指针，避免逐行拷贝
                const uint8_t* src_aligned = src;
                int sws = sw;
                if (sw % 4 != 0) {
                    sws = ((sw + 3) / 4) * 4;
                    size_t need = (size_t)sws * (size_t)sh * 3;
                    if (scratch_.size() < need) scratch_.resize(need);
                    for (int y = 0; y < sh; y++) {
                        std::memcpy(scratch_.data() + (size_t)y * sws * 3,
                                    src + (size_t)y * sw * 3, (size_t)sw * 3);
                    }
                    src_aligned = scratch_.data();
                }
                if (!(nw == in_w_ && nh == in_h_ && left == 0 && top == 0)) {
                    if (!rga_fill_fd(in_mem_->fd, in_w_, in_h_, 0x727272))
                        throw std::runtime_error("RGA 填背景失败");
                }
                if (!rga_letterbox_bgr_rgb(src_aligned, sw, sh, sws,
                                           in_mem_->fd, in_w_, in_h_,
                                           left, top, nw, nh)) {
                    throw std::runtime_error("RGA letterbox BGR->RGB 失败");
                }
                int ret = rknn_set_io_mem(ctx_, in_mem_, &in_io_);
                if (ret != 0) throw std::runtime_error("输入 set_io_mem 失败(" + std::to_string(ret) + ")");
                ret = rknn_run(ctx_, nullptr);
                if (ret != 0) throw std::runtime_error("rknn_run 失败(" + std::to_string(ret) + ")");
                decode_pose_out((float)left, (float)top, r, 0.0f, 0.0f, conf, dets, err);
            } catch (const std::exception& exc) {
                err = exc.what();
                dets.clear();
            }
        }
        if (!err.empty()) throw std::runtime_error(err);
        return dets_to_py(dets);
    }

    // 原型/测试用：载入一帧 NV12 到内部 dma-buf，再由 RGA 直接 fd→fd 裁剪缩放转 RGB。
    void load_nv12_source(py::bytes data, int w, int h) {
        if (ctx_ == 0) throw std::runtime_error("车牌检测原生后端已释放");
        if (w <= 0 || h <= 0) throw std::runtime_error("NV12 尺寸无效");
        size_t need = (size_t)w * (size_t)h * 3 / 2;
        std::string raw = data;
        if (raw.size() != need) throw std::runtime_error("NV12 数据长度与尺寸不匹配");
        std::lock_guard<std::mutex> lk(mu_);
        if (!src_mem_ || src_w_ != w || src_h_ != h) {
            if (src_mem_) { rknn_destroy_mem(ctx_, src_mem_); src_mem_ = nullptr; }
            src_mem_ = rknn_create_mem(ctx_, (uint32_t)need);
            if (!src_mem_) throw std::runtime_error("NV12 源 rknn_create_mem 失败");
            src_w_ = w;
            src_h_ = h;
        }
        std::memcpy(src_mem_->virt_addr, raw.data(), need);
        rknn_mem_sync(ctx_, src_mem_, RKNN_MEMORY_SYNC_TO_DEVICE);
    }

    py::list detect_nv12_rect(int sx, int sy, int scw, int sch, float conf) {
        if (!src_mem_) throw std::runtime_error("尚未载入 NV12 源帧");
        return detect_nv12_fd_impl(src_mem_->fd, src_w_, src_h_, src_w_, src_h_,
                                   sx, sy, scw, sch, conf);
    }

    py::list detect_nv12_fd(int fd, int sw, int sh, int hs, int vs,
                            int sx, int sy, int scw, int sch, float conf) {
        return detect_nv12_fd_impl(fd, sw, sh, hs, vs, sx, sy, scw, sch, conf);
    }

private:
    py::list dets_to_py(const std::vector<PoseDet>& dets) {
        py::list out;
        for (const auto& d : dets) {
            py::list bb(4);
            for (int k = 0; k < 4; k++) bb[k] = (double)d.box[k];
            py::list q;
            for (int k = 0; k < 4; k++) {
                py::list pt(2);
                pt[0] = (double)d.quad[k][0];
                pt[1] = (double)d.quad[k][1];
                q.append(pt);
            }
            out.append(py::make_tuple(d.cls, (double)d.score, bb, q));
        }
        return out;
    }

    void decode_pose_out(float left, float top, float ratio,
                         float off_x, float off_y, float conf,
                         std::vector<PoseDet>& dets, std::string& err) {
        const int C = out_c_, N = out_n_;
        const bool fp16 = (out_type_ == (int)RKNN_TENSOR_FLOAT16);
        const uint16_t* hbuf = (const uint16_t*)out_mem_->virt_addr;
        const float* fbuf = (const float*)out_mem_->virt_addr;
        auto at = [&](int c, int i) -> float {
            size_t idx = (size_t)c * (size_t)N + (size_t)i;
            return fp16 ? h2f(hbuf[idx]) : fbuf[idx];
        };
        const int ncls = 2;
        const int kpt_base = 4 + ncls;
        if (C < kpt_base + 8) throw std::runtime_error("车牌检测输出通道不足");
        // 关键点每点可能是 2 通道（x,y）或 3 通道（x,y,visibility）：14 列旧权重 / 18 列新权重
        int kpt_dim = (C - kpt_base) / 4;
        if (kpt_dim < 2) kpt_dim = 2;
        for (int i = 0; i < N; i++) {
            int cls = 0;
            float score = at(4, i);
            float s1 = at(5, i);
            if (s1 > score) { score = s1; cls = 1; }
            if (!(score > conf)) continue;
            float cx = at(0, i), cy = at(1, i), bw = at(2, i), bh = at(3, i);
            if (!(bw > 0.0f) || !(bh > 0.0f)) continue;
            PoseDet d;
            d.cls = cls;
            d.score = score;
            d.box[0] = (cx - bw * 0.5f - left) / ratio + off_x;
            d.box[1] = (cy - bh * 0.5f - top) / ratio + off_y;
            d.box[2] = (cx + bw * 0.5f - left) / ratio + off_x;
            d.box[3] = (cy + bh * 0.5f - top) / ratio + off_y;
            for (int k = 0; k < 4; k++) {
                float kx = at(kpt_base + k * kpt_dim, i);
                float ky = at(kpt_base + k * kpt_dim + 1, i);
                d.quad[k][0] = (kx - left) / ratio + off_x;
                d.quad[k][1] = (ky - top) / ratio + off_y;
            }
            dets.push_back(d);
        }
        if (dets.size() > 1) {
            std::stable_sort(dets.begin(), dets.end(),
                             [](const PoseDet& a, const PoseDet& b) { return a.score > b.score; });
            std::vector<uint8_t> dead(dets.size(), 0);
            for (size_t i = 0; i < dets.size(); i++) {
                if (dead[i]) continue;
                for (size_t j = i + 1; j < dets.size(); j++) {
                    if (dead[j] || dets[j].cls != dets[i].cls) continue;
                    if (iou_xyxy(dets[i], dets[j]) > 0.7f) dead[j] = 1;
                }
            }
            size_t wr = 0;
            for (size_t i = 0; i < dets.size(); i++) if (!dead[i]) dets[wr++] = dets[i];
            dets.resize(wr);
        }
        std::stable_sort(dets.begin(), dets.end(),
                         [](const PoseDet& a, const PoseDet& b) { return a.score > b.score; });
    }

    py::list detect_nv12_fd_impl(int fd, int sw, int sh, int hs, int vs,
                                 int sx, int sy, int scw, int sch, float conf) {
        if (ctx_ == 0) throw std::runtime_error("车牌检测原生后端已释放");
        if (fd < 0 || sw <= 0 || sh <= 0 || hs <= 0 || vs <= 0)
            throw std::runtime_error("NV12 源参数无效");
        int x1 = std::max(0, sx), y1 = std::max(0, sy);
        int x2 = std::min(sw, sx + scw), y2 = std::min(sh, sy + sch);
        if (x2 - x1 < 2 || y2 - y1 < 2)
            throw std::runtime_error("NV12 裁剪区域过小");
        // NV12 的 UV 为 2x2 下采样，RGA 要求 src_rect 偶数对齐；向外取整以完整保留原裁剪内容
        int ax = x1 & ~1, ay = y1 & ~1;
        int ax2 = std::min(sw, (x2 + 1) & ~1), ay2 = std::min(sh, (y2 + 1) & ~1);
        if (ax2 - ax < 2 || ay2 - ay < 2)
            throw std::runtime_error("NV12 偶数对齐后裁剪区域过小");
        int aw = ax2 - ax, ah = ay2 - ay;
        std::vector<PoseDet> dets;
        std::string err;
        {
            py::gil_scoped_release rel;
            std::lock_guard<std::mutex> lk(mu_);
            try {
                float r = std::min((float)in_w_ / (float)aw, (float)in_h_ / (float)ah);
                int nw = (int)std::nearbyint((float)aw * r);
                int nh = (int)std::nearbyint((float)ah * r);
                if (nw < 1) nw = 1;
                if (nh < 1) nh = 1;
                float dw = ((float)in_w_ - (float)nw) / 2.0f;
                float dh = ((float)in_h_ - (float)nh) / 2.0f;
                int left = (int)std::nearbyint(dw - 0.1f);
                int top = (int)std::nearbyint(dh - 0.1f);
                if (left < 0) left = 0;
                if (top < 0) top = 0;
                if (left + nw > in_w_) nw = in_w_ - left;
                if (top + nh > in_h_) nh = in_h_ - top;
                if (nw < 1 || nh < 1) throw std::runtime_error("letterbox 尺寸无效");
                if (!rga_fill_fd(in_mem_->fd, in_w_, in_h_, 0x727272))
                    throw std::runtime_error("RGA 填背景失败");
                rga_buffer_t s = wrapbuffer_fd_t(fd, sw, sh, hs, vs, RK_FORMAT_YCbCr_420_SP);
                rga_buffer_t d = wrapbuffer_fd_t(in_mem_->fd, in_w_, in_h_, in_w_, in_h_, RK_FORMAT_RGB_888);
                rga_buffer_t p;
                std::memset(&p, 0, sizeof(p));
                im_rect sr{ax, ay, aw, ah};
                im_rect dr{left, top, nw, nh};
                im_rect pr{0, 0, 0, 0};
                IM_STATUS st = improcess(s, d, p, sr, dr, pr, 0);
                if (st != IM_STATUS_SUCCESS)
                    throw std::runtime_error(std::string("RGA NV12 crop 失败: ") + imStrError(st));
                int ret = rknn_set_io_mem(ctx_, in_mem_, &in_io_);
                if (ret != 0) throw std::runtime_error("输入 set_io_mem 失败(" + std::to_string(ret) + ")");
                ret = rknn_run(ctx_, nullptr);
                if (ret != 0) throw std::runtime_error("rknn_run 失败(" + std::to_string(ret) + ")");
                decode_pose_out((float)left, (float)top, r,
                                (float)(ax - sx), (float)(ay - sy), conf, dets, err);
            } catch (const std::exception& exc) {
                err = exc.what();
                dets.clear();
            }
        }
        if (!err.empty()) throw std::runtime_error(err);
        return dets_to_py(dets);
    }

    std::string path_;
    rknn_context ctx_ = 0;
    rknn_tensor_attr in_attr_{};
    rknn_tensor_attr in_io_{};
    rknn_tensor_attr out_attr_{};
    rknn_tensor_attr out_native_{};
    rknn_tensor_mem* in_mem_ = nullptr;
    rknn_tensor_mem* out_mem_ = nullptr;
    rknn_tensor_mem* src_mem_ = nullptr;
    int src_w_ = 0, src_h_ = 0;
    int in_w_ = 0, in_h_ = 0;
    int out_c_ = 14, out_n_ = 0;
    int out_type_ = 1;
    std::vector<uint8_t> scratch_;
    std::mutex mu_;
};

class PlateRecognizerNative {
public:
    PlateRecognizerNative(const std::string& model_path, int core_mask,
                          const std::vector<std::string>& chars)
        : path_(model_path), chars_(chars) {
        std::vector<uint8_t> model;
        std::string err;
        if (!load_model_file(model_path, model, err)) throw std::runtime_error(err);
        int ret = rknn_init(&ctx_, model.data(), (uint32_t)model.size(), 0, nullptr);
        if (ret != 0) throw std::runtime_error("rknn_init 失败(" + std::to_string(ret) + ")");
        if (core_mask > 0) rknn_set_core_mask(ctx_, (rknn_core_mask)core_mask);

        rknn_input_output_num io;
        std::memset(&io, 0, sizeof(io));
        if (rknn_query(ctx_, RKNN_QUERY_IN_OUT_NUM, &io, sizeof(io)) != 0 ||
            io.n_input != 1 || io.n_output < 1) {
            release();
            throw std::runtime_error("车牌识别模型 IO 数量异常");
        }
        in_attr_ = {};
        in_attr_.index = 0;
        if (rknn_query(ctx_, RKNN_QUERY_INPUT_ATTR, &in_attr_, sizeof(in_attr_)) != 0) {
            release();
            throw std::runtime_error("查询车牌识别输入属性失败");
        }
        if (in_attr_.n_dims < 4) {
            release();
            throw std::runtime_error("车牌识别输入不是 4 维 NHWC");
        }
        in_h_ = (int)in_attr_.dims[1];
        in_w_ = (int)in_attr_.dims[2];
        if (in_h_ <= 0 || in_w_ <= 0 || in_attr_.dims[3] != 3) {
            release();
            throw std::runtime_error("车牌识别输入尺寸异常");
        }
        in_io_ = in_attr_;
        in_io_.type = RKNN_TENSOR_UINT8;
        in_io_.fmt = RKNN_TENSOR_NHWC;
        in_io_.pass_through = 0;
        in_io_.w_stride = in_attr_.w_stride > 0 ? in_attr_.w_stride : (uint32_t)in_w_;
        in_io_.h_stride = 0;
        in_io_.size = in_attr_.size_with_stride > 0 ? in_attr_.size_with_stride : in_attr_.size;
        in_io_.size_with_stride = in_io_.size;
        in_mem_ = rknn_create_mem(ctx_, in_io_.size);
        if (!in_mem_) {
            release();
            throw std::runtime_error("车牌识别输入 rknn_create_mem 失败");
        }
        std::memset(in_mem_->virt_addr, 0, in_io_.size);
        in_row_bytes_ = (int)in_io_.w_stride * 3;

        out_mems_.assign(io.n_output, nullptr);
        for (uint32_t i = 0; i < io.n_output; i++) {
            rknn_tensor_attr oa;
            std::memset(&oa, 0, sizeof(oa));
            oa.index = i;
            if (rknn_query(ctx_, RKNN_QUERY_OUTPUT_ATTR, &oa, sizeof(oa)) != 0) {
                release();
                throw std::runtime_error("查询车牌识别输出属性失败");
            }
            rknn_tensor_attr na;
            std::memset(&na, 0, sizeof(na));
            na.index = i;
            if (rknn_query(ctx_, RKNN_QUERY_NATIVE_OUTPUT_ATTR, &na, sizeof(na)) != 0) {
                release();
                throw std::runtime_error("查询车牌识别原生输出属性失败");
            }
            if (na.size_with_stride == 0) na.size_with_stride = na.size;
            if (oa.type != RKNN_TENSOR_FLOAT16 && oa.type != RKNN_TENSOR_FLOAT32) {
                release();
                throw std::runtime_error("车牌识别输出类型不支持: " + std::to_string((int)oa.type));
            }
            rknn_tensor_mem* mem = rknn_create_mem(ctx_, na.size_with_stride);
            if (!mem) {
                release();
                throw std::runtime_error("车牌识别输出 rknn_create_mem 失败");
            }
            out_mems_[(size_t)i] = mem;
            if (rknn_set_io_mem(ctx_, mem, &na) != 0) {
                release();
                throw std::runtime_error("车牌识别输出 set_io_mem 失败");
            }
            int last = oa.n_dims >= 1 ? (int)oa.dims[oa.n_dims - 1] : 0;
            OutInfo oi;
            oi.mem = mem;
            oi.type = (int)oa.type;
            oi.rows = 1;
            oi.cols = last;
            if (last == (int)chars_.size()) {
                oi.rows = (int)oa.dims[1];
                oi.cols = (int)oa.dims[2];
                chars_out_ = oi;
                chars_idx_ = (int)i;
            } else if (last == 5) {
                oi.rows = 1;
                oi.cols = 5;
                color_out_ = oi;
                color_idx_ = (int)i;
            }
        }
        if (chars_idx_ < 0 || color_idx_ < 0) {
            release();
            throw std::runtime_error("车牌识别输出未找到 chars/color");
        }
        if (chars_.empty() || chars_out_.cols != (int)chars_.size()) {
            release();
            throw std::runtime_error("字符表长度与模型输出不一致");
        }
    }

    ~PlateRecognizerNative() { release(); }

    void release() {
        std::lock_guard<std::mutex> lk(mu_);
        if (ctx_ != 0) {
            if (in_mem_) { rknn_destroy_mem(ctx_, in_mem_); in_mem_ = nullptr; }
            for (auto* m : out_mems_) {
                if (m) rknn_destroy_mem(ctx_, m);
            }
            out_mems_.clear();
            rknn_destroy(ctx_);
            ctx_ = 0;
        }
    }

    const std::string& path() const { return path_; }

    py::tuple recognize_bgr(py::object img_obj) {
        if (ctx_ == 0) throw std::runtime_error("车牌识别原生后端已释放");
        py::array_t<uint8_t, py::array::c_style | py::array::forcecast> arr(img_obj);
        auto info = arr.request();
        if (info.ndim != 3 || info.shape[2] != 3 || (int)info.shape[0] != in_h_ ||
            (int)info.shape[1] != in_w_) {
            throw std::runtime_error("recognize_bgr 需要 48x168x3 uint8 BGR 数组");
        }
        const uint8_t* src = (const uint8_t*)info.ptr;
        std::string text;
        float conf = 0.0f;
        int color_idx = 0;
        float color_conf = 0.0f;
        std::string err;
        {
            py::gil_scoped_release rel;
            std::lock_guard<std::mutex> lk(mu_);
            try {
                uint8_t* dst = (uint8_t*)in_mem_->virt_addr;
                for (int y = 0; y < in_h_; y++) {
                    std::memcpy(dst + (size_t)y * in_row_bytes_,
                                src + (size_t)y * in_w_ * 3, (size_t)in_w_ * 3);
                }
                int ret = rknn_set_io_mem(ctx_, in_mem_, &in_io_);
                if (ret != 0) throw std::runtime_error("识别输入 set_io_mem 失败(" + std::to_string(ret) + ")");
                ret = rknn_run(ctx_, nullptr);
                if (ret != 0) throw std::runtime_error("识别 rknn_run 失败(" + std::to_string(ret) + ")");

                auto value_at = [&](const OutInfo& oi, int row, int col) -> float {
                    size_t idx = (size_t)row * (size_t)oi.cols + (size_t)col;
                    if (oi.type == (int)RKNN_TENSOR_FLOAT16)
                        return h2f(((const uint16_t*)oi.mem->virt_addr)[idx]);
                    return ((const float*)oi.mem->virt_addr)[idx];
                };
                auto softmax_argmax = [&](const OutInfo& oi, int row, int cls, float& prob) -> int {
                    float mx = -1e30f;
                    for (int c = 0; c < cls; c++) {
                        float v = value_at(oi, row, c);
                        if (v > mx) mx = v;
                    }
                    float sum = 0.0f;
                    int best = 0;
                    float bestv = -1e30f;
                    for (int c = 0; c < cls; c++) {
                        float e = std::exp(value_at(oi, row, c) - mx);
                        sum += e;
                        float v = value_at(oi, row, c);
                        if (v > bestv) { bestv = v; best = c; }
                    }
                    prob = sum > 1e-20f ? std::exp(bestv - mx) / sum : 0.0f;
                    return best;
                };
                const int seq = chars_out_.rows;
                const int ncls = (int)chars_.size();
                text.clear();
                float min_conf = 0.0f;
                bool has_char = false;
                int prev = 0;
                for (int i = 0; i < seq; i++) {
                    float prob = 0.0f;
                    int k = softmax_argmax(chars_out_, i, ncls, prob);
                    if (k != 0 && k != prev) {
                        text += chars_[(size_t)k];
                        if (!has_char || prob < min_conf) min_conf = prob;
                        has_char = true;
                    }
                    prev = k;
                }
                conf = has_char ? min_conf : 0.0f;
                float cp = 0.0f;
                color_idx = softmax_argmax(color_out_, 0, color_out_.cols, cp);
                color_conf = cp;
            } catch (const std::exception& exc) {
                err = exc.what();
            }
        }
        if (!err.empty()) throw std::runtime_error(err);
        return py::make_tuple(text, (double)conf, color_idx, (double)color_conf);
    }

private:
    struct OutInfo {
        rknn_tensor_mem* mem = nullptr;
        int type = 1;
        int rows = 0;
        int cols = 0;
    };
    std::string path_;
    std::vector<std::string> chars_;
    rknn_context ctx_ = 0;
    rknn_tensor_attr in_attr_{};
    rknn_tensor_attr in_io_{};
    rknn_tensor_mem* in_mem_ = nullptr;
    std::vector<rknn_tensor_mem*> out_mems_;
    int in_w_ = 0, in_h_ = 0;
    int in_row_bytes_ = 0;
    int chars_idx_ = -1;
    int color_idx_ = -1;
    OutInfo chars_out_{};
    OutInfo color_out_{};
    std::mutex mu_;
};

}  // namespace plate_native
