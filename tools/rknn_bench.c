// RKNN 零拷贝基准工具（与 fastdet 的 rknn_create_mem + rknn_set_io_mem 路径一致）
//
// 编译（板端）:
//   gcc -O2 tools/rknn_bench.c -I/usr/include -L/usr/lib -lrknnrt -lpthread -o /tmp/rknn_bench
// 用法:
//   /tmp/rknn_bench <model.rknn> [--mode single|dual|perf] [--flags 0] [--core 1] [--runs 60]
//     mode=single : 单 context 单核，逐次 set_io_mem + rknn_run 计时
//     mode=dual   : 两 context（rknn_dup_context 共享权重）分别绑 core0/core1，双线程并发，
//                   模拟 fastdet 双核乒乓争用
//     mode=perf   : 带 RKNN_FLAG_COLLECT_PERF_MASK 跑 3 次并打印逐层耗时表
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <pthread.h>
#include "rknn_api.h"

#define MAX_IN 4
#define MAX_OUT 8

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

static int load_file(const char *path, unsigned char **buf, size_t *sz) {
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (n <= 0) { fclose(f); return -1; }
    *buf = (unsigned char *)malloc((size_t)n);
    if (!*buf || fread(*buf, 1, (size_t)n, f) != (size_t)n) {
        fclose(f);
        free(*buf);
        return -1;
    }
    fclose(f);
    *sz = (size_t)n;
    return 0;
}

static void sort_d(double *a, int n) {
    for (int i = 0; i < n; i++)
        for (int j = i + 1; j < n; j++)
            if (a[j] < a[i]) { double t = a[i]; a[i] = a[j]; a[j] = t; }
}

static void stats(const char *tag, double *a, int n) {
    sort_d(a, n);
    double mean = 0;
    for (int i = 0; i < n; i++) mean += a[i];
    mean /= n;
    int i50 = n / 2, i95 = (int)(n * 0.95);
    if (i95 >= n) i95 = n - 1;
    printf("%s n=%d mean=%.2f p50=%.2f p95=%.2f min=%.2f max=%.2f\n",
           tag, n, mean, a[i50], a[i95], a[0], a[n - 1]);
}

typedef struct {
    rknn_context ctx;
    uint32_t n_in, n_out;
    rknn_tensor_attr in_attr[MAX_IN];
    rknn_tensor_attr in_io[MAX_IN];
    rknn_tensor_mem *in_mem[MAX_IN];
    rknn_tensor_mem *out_mem[MAX_OUT];
} Ctx;

static int setup_ctx(Ctx *c, unsigned char *model, size_t sz, unsigned flags,
                     unsigned core_mask, bool dup_from0, rknn_context *shared) {
    memset(c, 0, sizeof(*c));
    int ret;
    if (dup_from0) {
        ret = rknn_dup_context(shared, &c->ctx);
        if (ret != 0) { printf("rknn_dup_context fail %d\n", ret); return -1; }
    } else {
        ret = rknn_init(&c->ctx, model, (uint32_t)sz, flags, NULL);
        if (ret != 0) { printf("rknn_init fail %d\n", ret); return -1; }
    }
    if (core_mask) rknn_set_core_mask(c->ctx, (rknn_core_mask)core_mask);

    rknn_input_output_num io;
    memset(&io, 0, sizeof(io));
    if (rknn_query(c->ctx, RKNN_QUERY_IN_OUT_NUM, &io, sizeof(io)) != 0) {
        printf("query io num fail\n");
        return -1;
    }
    c->n_in = io.n_input > MAX_IN ? MAX_IN : io.n_input;
    c->n_out = io.n_output > MAX_OUT ? MAX_OUT : io.n_output;
    for (uint32_t i = 0; i < c->n_in; i++) {
        rknn_tensor_attr a;
        memset(&a, 0, sizeof(a));
        a.index = i;
        if (rknn_query(c->ctx, RKNN_QUERY_INPUT_ATTR, &a, sizeof(a)) != 0) {
            printf("query input attr %u fail\n", i);
            return -1;
        }
        c->in_attr[i] = a;
        c->in_io[i] = a;
        c->in_io[i].type = RKNN_TENSOR_UINT8;
        c->in_io[i].fmt = RKNN_TENSOR_NHWC;
        c->in_io[i].pass_through = 0;
        c->in_io[i].size = a.size;
        c->in_io[i].w_stride = 0;
        c->in_io[i].h_stride = 0;
        c->in_io[i].size_with_stride = a.size;
        c->in_mem[i] = rknn_create_mem(c->ctx, a.size);
        if (!c->in_mem[i]) { printf("create in mem fail\n"); return -1; }
        memset(c->in_mem[i]->virt_addr, 114, a.size);
        if (rknn_set_io_mem(c->ctx, c->in_mem[i], &c->in_io[i]) != 0) {
            printf("set input io mem %u fail\n", i);
            return -1;
        }
    }
    for (uint32_t i = 0; i < c->n_out; i++) {
        rknn_tensor_attr na;
        memset(&na, 0, sizeof(na));
        na.index = i;
        if (rknn_query(c->ctx, RKNN_QUERY_NATIVE_OUTPUT_ATTR, &na, sizeof(na)) != 0) {
            printf("query native output attr %u fail\n", i);
            return -1;
        }
        if (na.size_with_stride == 0) na.size_with_stride = na.size;
        c->out_mem[i] = rknn_create_mem(c->ctx, na.size_with_stride);
        if (!c->out_mem[i]) { printf("create out mem fail\n"); return -1; }
        if (rknn_set_io_mem(c->ctx, c->out_mem[i], &na) != 0) {
            printf("set output io mem %u fail\n", i);
            return -1;
        }
    }
    return 0;
}

static int bind_inputs(Ctx *c) {
    for (uint32_t i = 0; i < c->n_in; i++) {
        if (rknn_set_io_mem(c->ctx, c->in_mem[i], &c->in_io[i]) != 0) return -1;
    }
    return 0;
}

static int run_once(Ctx *c) {
    if (bind_inputs(c) != 0) return -1;
    return rknn_run(c->ctx, NULL);
}

typedef struct {
    Ctx *c;
    int runs;
    double *ts;
    int rc;
} Worker;

static void *worker_fn(void *arg) {
    Worker *w = (Worker *)arg;
    for (int i = 0; i < 8; i++) run_once(w->c);
    for (int i = 0; i < w->runs; i++) {
        double t0 = now_ms();
        int r = run_once(w->c);
        w->ts[i] = now_ms() - t0;
        if (r != 0) { w->rc = r; break; }
    }
    return NULL;
}

static void print_io(Ctx *c) {
    for (uint32_t i = 0; i < c->n_in; i++) {
        rknn_tensor_attr *a = &c->in_attr[i];
        printf("in[%u] name=%s fmt=%d type=%d dims=[%u,%u,%u,%u] size=%u scale=%.6f zp=%d\n",
               i, a->name, (int)a->fmt, (int)a->type, a->dims[0], a->dims[1], a->dims[2],
               a->dims[3], a->size, a->scale, a->zp);
    }
    printf("n_input=%u n_output=%u\n", c->n_in, c->n_out);
    rknn_mem_size ms;
    memset(&ms, 0, sizeof(ms));
    if (rknn_query(c->ctx, RKNN_QUERY_MEM_SIZE, &ms, sizeof(ms)) == 0) {
        printf("mem weight=%u internal=%u sram_total=%u sram_free=%u dma=%llu\n",
               ms.total_weight_size, ms.total_internal_size, ms.total_sram_size,
               ms.free_sram_size, (unsigned long long)ms.total_dma_allocated_size);
    }
}

int main(int argc, char **argv) {
    if (argc < 2) {
        printf("usage: %s <model.rknn> [--mode single|dual|perf] [--flags N] [--core N] [--runs N]\n", argv[0]);
        return 1;
    }
    const char *model_path = argv[1];
    const char *mode = "single";
    unsigned flags = 0, core = 1;
    int runs = 60;
    for (int i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "--mode") && i + 1 < argc) mode = argv[++i];
        else if (!strcmp(argv[i], "--flags") && i + 1 < argc) flags = (unsigned)strtoul(argv[++i], NULL, 0);
        else if (!strcmp(argv[i], "--core") && i + 1 < argc) core = (unsigned)strtoul(argv[++i], NULL, 0);
        else if (!strcmp(argv[i], "--runs") && i + 1 < argc) runs = atoi(argv[++i]);
    }
    if (runs < 3) runs = 3;

    unsigned char *model = NULL;
    size_t sz = 0;
    if (load_file(model_path, &model, &sz) != 0) { printf("load %s fail\n", model_path); return 1; }

    if (!strcmp(mode, "perf")) {
        flags |= 0x8;  // RKNN_FLAG_COLLECT_PERF_MASK
        Ctx c;
        if (setup_ctx(&c, model, sz, flags, core, false, NULL) != 0) return 1;
        print_io(&c);
        for (int i = 0; i < 3; i++) run_once(&c);
        rknn_perf_detail pd;
        memset(&pd, 0, sizeof(pd));
        int ret = rknn_query(c.ctx, RKNN_QUERY_PERF_DETAIL, &pd, sizeof(pd));
        printf("perf_detail ret=%d len=%llu\n", ret, (unsigned long long)pd.data_len);
        if (ret == 0 && pd.perf_data) printf("%s\n", pd.perf_data);
        rknn_perf_run pr;
        memset(&pr, 0, sizeof(pr));
        ret = rknn_query(c.ctx, RKNN_QUERY_PERF_RUN, &pr, sizeof(pr));
        printf("perf_run ret=%d duration_us=%lld\n", ret, (long long)pr.run_duration);
        rknn_destroy(c.ctx);
        free(model);
        return 0;
    }

    if (!strcmp(mode, "dual")) {
        Ctx c0, c1;
        if (setup_ctx(&c0, model, sz, flags, 1, false, NULL) != 0) return 1;
        if (setup_ctx(&c1, model, sz, flags, 2, true, &c0.ctx) != 0) return 1;
        print_io(&c0);
        double *t0 = (double *)malloc(sizeof(double) * runs);
        double *t1 = (double *)malloc(sizeof(double) * runs);
        Worker w0 = {&c0, runs, t0, 0}, w1 = {&c1, runs, t1, 0};
        pthread_t th0, th1;
        double wall0 = now_ms();
        // 先各预热 8 次，避免把一个上下文的冷启动算进双线程窗口
        for (int i = 0; i < 8; i++) { run_once(&c0); run_once(&c1); }
        wall0 = now_ms();
        pthread_create(&th0, NULL, worker_fn, &w0);
        pthread_create(&th1, NULL, worker_fn, &w1);
        pthread_join(th0, NULL);
        pthread_join(th1, NULL);
        double wall = now_ms() - wall0;
        printf("dual runs_per_ctx=%d wall=%.2fms total_fps=%.2f\n", runs, wall, 2000.0 * runs / wall);
        stats("core0", t0, runs);
        stats("core1", t1, runs);
        printf("rc0=%d rc1=%d\n", w0.rc, w1.rc);
        free(t0); free(t1);
        rknn_destroy(c0.ctx);
        rknn_destroy(c1.ctx);
        free(model);
        return 0;
    }

    Ctx c;
    if (setup_ctx(&c, model, sz, flags, core, false, NULL) != 0) return 1;
    print_io(&c);
    for (int i = 0; i < 8; i++) run_once(&c);
    double *ts = (double *)malloc(sizeof(double) * runs);
    for (int i = 0; i < runs; i++) {
        double t0 = now_ms();
        int r = run_once(&c);
        ts[i] = now_ms() - t0;
        if (r != 0) { printf("rknn_run fail %d at %d\n", r, i); break; }
    }
    stats("single", ts, runs);
    free(ts);
    rknn_destroy(c.ctx);
    free(model);
    return 0;
}
