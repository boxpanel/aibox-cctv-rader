# 检测管线性能与贴合度优化记录

设备：M5（RK3576，2×NPU 核，big.LITTLE 4×A53 + 4×A72）
仓库：`c:/Users/Administrator/Desktop/cctv+rader`
板端：`192.168.1.67:/root/aibox-cctv-rader`

---

## 一、总体结果

| 场景 | 指标 | 优化前 | 优化后 |
|---|---|---|---|
| 文件源 `scene_close2.mp4`（1080p H.264 单流） | 检测帧率 | 47.6 fps | **58.7 ~ 59.2 fps** |
| | 整个流程耗时 | 91.8 ms | **~63 ~ 65 ms** |
| | 推理执行 `run_ms` | 29.7 ms | **23.6 ~ 24.2 ms** |
| | 取输出 `get_ms` | 1.2 ~ 1.4 ms | **0.0002 ms** |
| 网络源（YouTube 4K AV1 主码流 + 1080p 检测流） | 检测帧率 | 50.5 fps | **59 ~ 60 fps** |
| | 整个流程耗时 | 87.1 ms | **37 ~ 44 ms** |
| | 码流送检→解码出帧 | 44.0 ms | **7.5 ms**（p95 ~15） |
| | 推理执行 `run_ms` | 27.5 ms | 24 ~ 27 ms |
| | CPU 占用 | ~26.7% | 13 ~ 22% |
| | 检测流 B 帧 | 有（`det_has_b=1`） | **无（`det_has_b=0`）** |

检测结果正常：`det_err=0`、`bad_frames=0`、`inferred ≈ frames`、`rga_fail=0`。

---

## 二、已实施的优化项

### 1. RKNN 运行时升级 2.5.0（收益最大）

- 问题：板上 `/usr/lib/librknnrt.so` 为 2.3.0，与模型 compiler 2.5.0 不匹配，启动持续告警且推理偏慢。
- 处理：升级为 `librknnrt version: 2.5.0 (74ea630ce8@2026-09-30)`；原文件备份在 `/root/librknnrt_2.3.0.so.bak`。
- 效果：`run_ms` 28.6~29.4 → 23.6 ms，检测帧率 ~53 → 58.7 fps，流程耗时 ~83 → 69.5 ms。
- 回滚：`cp -a /root/librknnrt_2.3.0.so.bak /usr/lib/librknnrt.so` 后重启服务。

### 2. 解码链路低延迟与可观测性

涉及文件：`app/relay.py`、`app/native/fastdet.cpp`、`app/timing.py`、`app/main.py`

- MPP 解码低延迟控制：`MPP_DEC_SET_IMMEDIATE_OUT`、`MPP_DEC_SET_ENABLE_FAST_PLAY`、`base:split_parse=1`。
- 双流按包序号单调节拍送检（`t_pace += frame_dt`），修复 B 帧流 PTS 乱序造成的额外延迟；±0.25s 用真实 PTS 纠偏。
- 新增「送包→解码出帧」耗时观测：`feed_log[256]` 配对送包/出帧时间戳，产出 `dec_ms/dec_n`，Python 侧差分出逐帧 p95/抖动。
- 自动检测检测流是否含 B 帧：日志告警 + `/api/status` 的 `relay_diag.det_has_b`。
- 解码帧内存环形缓存扩到 256MB 预算（1080p 约 80 帧），OCR 与运动估计按检测时间戳取最接近的原图帧，不再只能等未来帧外推。

### 3. 推理与线程调度

涉及文件：`app/native/fastdet.cpp`、`app/relay.py`、`start.sh`

- 结果队列 `get_latest_boxes` 改为**只取最新结果**并丢弃积压旧帧（`dropped` 计数），避免 Python 侧按 FIFO 追旧画面。
- big.LITTLE 大核识别与绑核：C++ `pthread_setaffinity_np`、Python `sched_setaffinity` 把送检/解码/推理/跟踪线程绑到大核（按 `cpu_capacity` 自动识别）。
- `start.sh` 启动时把大核 governor 设为 `performance`（RK3576 大核稳定 2.208GHz；`CCTV_CPU_GOVERNOR=ondemand` 可关闭）。
- NPU 调频核查：`/sys/class/devfreq/27700000.npu` 负载时稳定 950MHz，无降频；双核负载约 66%/64%。

### 4. RKNN 输出零拷贝

涉及文件：`app/native/fastdet.cpp`

- 初始化时用 `RKNN_QUERY_NATIVE_OUTPUT_ATTR` 查询原生输出属性，每个 NPU context 用 `rknn_create_mem` 分配输出内存并 `rknn_set_io_mem` 绑定。
- `run_bank` 推理后直接读取 `out_mem->virt_addr`，去掉每帧 `rknn_outputs_get/release`。
- 效果：`get_ms` 1.2~1.4 ms → 0.0002 ms；文件源总耗时从 ~69.5 ms 降到 ~63~65 ms。

#### init flags A/B（未采纳）

通过临时环境变量对以下 flags 做了实测（每项重启后测 12s 采样）：

| flags | 说明 | run_ms | 总耗时 | 结论 |
|---|---|---|---|---|
| `0x0` | 默认 | 23.8 ms | 63.1 ms | 基线 |
| `0x4000` | `DISABLE_FLUSH_INPUT_MEM_CACHE` | 23.59 ms | 64.1 ms | 噪声内 |
| `0x800` | `ENABLE_SRAM` | 23.65 ms | 63.9 ms | 噪声内 |
| `0x10000` | `MODEL_BUFFER_ZERO_COPY` | 23.87 ms | 63.7 ms | 噪声内 |

全部无稳定收益，已保留默认 flags，测试用环境变量代码已移除。

### 5. 检测流选用无 B 帧的 VP9 硬解（网络源主要收益）

涉及文件：`app/stream.py`、`app/relay.py`、`app/fastdet.py`、`app/det_backend.py`、`app/native/fastdet.h/.cpp`、`app/native/rk_fast_det.cpp`

- 根因：YouTube 的 H.264 检测流全部带 B 帧（`has_b_frames=True`，重排多等约 2 帧 ≈33ms@60fps）；同一视频的 VP9 1080p60 流无 B 帧。板端 MPP 库已确认内置 VP9 硬解（`MPP_VIDEO_CodingVP9`）。
- 原生 MPP 管线扩展支持 VP9：
  - `FastDetCfg` 新增 `codec` 字段（0=H.264 / 1=HEVC / 2=VP9），`MppLive::init` 按编码选择 `mpp_init`；VP9 裸帧包直接送入 MPP。
  - `fastdet.py` / `det_backend.py` / `relay.py` 透传 `codec`；`_fast_init` 允许 `h264` 与 `vp9`。
- 检测流选择策略（`pick_detect_url`）：分辨率优先，同分辨率下优先 VP9，H.264 兜底。
- 效果（网络源）：`dec_ms` 42.3 → 7.5 ms，流程总耗时 87.1 → 37~44 ms，帧率 50.5 → 59~60 fps，CPU ~26.7% → 13~22%。
- 浏览器截屏核对：叠框与车辆贴合正常；文件源 H.264 路径回归测试通过。

### 6. 框贴合与去重

涉及文件：`app/detector.py`、`app/tracker.py`、`app/autotune.py`

- **同车重复框修复**：对同尺度车辆（宽高比均接近 1）收紧检测去重与轨迹合并阈值（IoU ≥ 0.20、包含度 ≥ 0.40、中心距 ≤ 0.55×框尺寸）；轨迹重复检查改用当前时刻的预测框比较，保留「尺寸差很大不合并」保护。
- **推送外推上限** `push_extrap_sec` 默认 0.15 → **0.10 s**（自动校准安全范围 0.04~0.30）：A/B 实测 0.15s 时幽灵框占比 13.4~39.5%，0.10s 时 3.9~8.6%；0.08s 会使推送滞后升到 23ms，故取 0.10s。
- 自动校准 `AutoTuner`：在线监测 lag / jitter / edge / ghost / push_lag / flicker / 显示层指标，坐标下降 + 对称 A/B 小步寻优；`display_smooth_tau`、`kf_q_pos` 等参数由校准动态下发。
- 前端显示时间对齐（既有逻辑，本轮配合校验）：rVFC `mediaTime` 作为上屏帧码流时间、快照前后插值、显示低通及速度提前量补偿。

#### 跟踪滤波 A/B（卡尔曼 vs 初版直接跟随）

新增两个调试开关：`CCTV_TRACK_FILTER=raw`（切回初版直接跟随：框中心直接用检测 + 短窗口差分 EMA 速度）、`CCTV_KF_Q` / `CCTV_KF_R`（覆盖卡尔曼初始 Q/R）。在 `scene_430.mp4`（1080p60 密集车流）上关闭自动寻优各跑 30s，浏览器实测叠框边缘相对图像的有符号位移并折算时间误差：

| 配置 | 服务端抖动 `jitter_px` | 浏览器显示抖动 | 绘制位移 `edge_err` 中位/均值 | 沿运动时间误差 \|terr\| 中位/均值 | 显示滞后 `disp_lag_ms` |
|---|---|---|---|---|---|
| KF 2500/25（默认） | 2.03 | 0.86 | 4.3 / 5.9 px | 27.6 / 42.3 ms | 19.9 |
| KF 2900/29（自动校准后） | 1.99 | 0.80 | 4.8 / 7.4 px | 58.2 / 61.3 ms | 21.6 |
| RAW 直接跟随 | 5.63 | 1.22 | 4.7 / 7.8 px | 36.6 / 56.8 ms | 28.4 |

结论：
- **卡尔曼明显优于初版直接跟随**：抖动约降到 1/2.8，时间误差与显示滞后都更小，保留卡尔曼为默认。
- **KF 2500/25 实测贴合优于自动校准调出的 2900/29**（时间误差约小 30~50%）；自动校准原代价函数只看卡尔曼新息与滤波后抖动，没覆盖外推后的画面贴合，因此先把 Q/R 固定回 2500/25 并暂停自动校准，避免再次调高。
- 服务端外推中位数约 83ms、约 40~50% 的显示框处于 100ms 外推上限，仍是后续需要靠光流补帧/同步缓冲优化的方向。

### 7. 流程耗时面板整理

涉及文件：`app/relay.py`、`app/timing.py`、`static/app.js`、`static/style.css`、`static/index.html`

- 「流程耗时」按**主链路 + 子项 / 独立项**重排，父子关系以缩进竖线展示：
  - 模型输入就绪→AI 推理完成：子项为 推理绑定输入 / 推理执行 / 推理取输出（子项之和 ≈ 本段）。
  - 检测框→跟踪/快照：子项为 检测结果整理 / 跟踪更新 / 雷达匹配 / 快照生成 / OCR 排队。
  - 诊断分段与码流滞后单独分组，不再重复计算。
- `SegmentTimer.snapshot()` 提供长期均值供分组读取；静态资源版本升至 `app.js?v=89`、`style.css?v=30`。

### 8. 缺陷修复

- `_queue_ocr` 中 `count` 未初始化导致每次排队 OCR 抛 `UnboundLocalError`（累计 `det_err` 36 次），已修复为 0。
- 检测流 B 帧告警、重复框、冗余耗时展示等。

### 9. 显示流同步缓冲 + 光流补帧增强 + 外推/冻结显示收紧

涉及文件：`app/relay.py`、`app/motion.py`、`app/tracker.py`、`app/autotune.py`

- **显示流同步缓冲** `CCTV_SYNC_BUFFER_MS`（默认 **150 ms**，设 0 关闭）：主码流转发给浏览器的包整体延后 D ms（`pending_display` 到期队列 + `flush_display`），使浏览器上屏的画面时刻落在「已有真实检测结果」的区间内——`_stream_ts` 落后于最近一次检测，推送目标 `target = max(_stream_ts, last)` 落到最近检测帧时刻（快照 `age = 0`），前端直接用前后快照插值，而不是把框按速度外推 ~100 ms。检测/OCR 仍即时喂入不受影响；流结束时按到期顺序排空缓冲队列。
- **光流补帧增强**（`app/motion.py`）：
  - `FLOW_MIN_GAP` 0.05 → 0.03，覆盖 30 ms 以上的外推窗口；
  - `_pick_pair`：目标时刻之后还没采到帧时，退用最近一对已完成采样帧的速度外推（past-pair）；
  - `_flow_key` 按 track id + 采样帧对缓存，同一目标同一帧对只算一次 LK（`prefetch` 支持 `(bbox, ts0, tid)`）；
  - `CMC_MIN_INTERVAL=0.06` 把相位相关保持在 ~15Hz、`FRAME_BUFFER=48`（约 3.2 s 历史帧）；
  - 采样保持 15Hz / 320×180（30Hz + 480×270 实测把检测帧率从 ~59 拖到 ~53，已回退）。
- **外推/冻结显示收紧**：`PUSH_EXTRAP_MAX_SEC=0.15`；`PUSH_VISIBLE_AGE` 0.22 → 0.18（自动校准下取 `PUSH_EXTRAP_MAX_SEC + 0.03`，下限 0.12）；`predict_and_push` 对同一目标时刻去重（`_last_push_target`）。
- **反向回推**：同步缓冲下若推送目标时刻早于最近检测（`ts < detect_ts`），`Tracker.at()` 按滤波速度反向外推回目标时刻（`BACK_EXTRAP_MAX_SEC=0.30`），不再停在检测时刻的位置导致框整体领先画面。
- 调试开关：`CCTV_TRACK_FILTER=raw`、`CCTV_KF_Q` / `CCTV_KF_R`、`CCTV_SYNC_BUFFER_MS`。

#### A/B：同步缓冲 150 ms vs 关闭（`scene_430.mp4`，各 60 s，关闭自动寻优，KF 2500/25）

测量方法改进：先暂停视频再同时取框坐标与截图（同一冻结帧，消除截图与取坐标之间的时间差）。不暂停时截图比取坐标晚几十毫秒，实测 `terr` 系统偏负 20~37 ms 且方差很大，会把同步缓冲误判成变差。

| 配置 | 检测 fps | 快照 age 中位 / 外推上限占比 | 插值可用率 | 服务端 `jitter_px` | 服务端 `edge_px` | `disp_lag_ms` / `disp_jitter_px` | 边缘位移中位 | 沿运动 \|terr\| 中位/均值/p90 |
|---|---|---|---|---|---|---|---|---|
| 同步缓冲 0（外推） | 59.2 | 83.3 ms / 39.4% | 64.4% | 2.37 | 3.84 | 18.24 / 1.03 | 3.36 px | 20.4 / 30.0 / 82.6 ms |
| **同步缓冲 150 ms（默认）** | 59.6 | **0.0 ms / 22.9%** | **100%** | **2.08** | 4.96 | **14.48 / 0.75** | 3.32 px | **20.0 / 26.4 / 77.4 ms** |

结论：
- 同步缓冲让快照全部来自真实检测（age 0、插值 100%），服务端抖动、显示滞后与显示抖动都略降，画面贴合持平略优；代价是显示端多 150 ms 延迟（监控/车牌场景可接受）。
- D 必须大于检测链路延迟（~60~80 ms）：120 ms 时快照 age 中位仍 ~100 ms、一半在外推；200 ms 相对 150 ms 无额外收益，只增加延迟。
- 板上干净重启后验证：`detect_fps 59.9`、`stream_lag_ms 0`、`run_ms 23.8`、`total 49.0 ms`、`disp_lag_ms 12.6`、`disp_jitter_px 0.59`、`push_lag_ms 0`。自动校准重启后默认重新启用，已再次置为关闭并保持 KF 2500/25。

### 10. 静止车辆防“呼吸”（尺寸/位置锁定）+ 自动校准贴合指标 + 标注样本对齐

涉及文件：`app/tracker.py`、`app/autotune.py`、`app/relay.py`、`app/motion.py`、`static/app.js`

- **静止目标锁定**（`app/tracker.py`）：INT8 量化/关键帧噪点让检测宽高逐帧跳 4~8px，中心噪声也让静止车辆的滤波速度在 ±10px/s 抖动。新增带滞回的静止判定（`STATIC_SPEED=18 / STATIC_EXIT_SPEED=36` px/s@1080p，按 `px_scale` 缩放）：静止时中心观测死区 2.5px、宽高观测死区 4px、宽高滤波用重阻尼参数（`KF_Q_SIZE_STATIC=60 / KF_R_SIZE_STATIC=80`），并把中心/宽高速度归零；观测新息明显越过死区（>5px）立即退出锁定。
- **运动目标尺寸防抖**：单帧宽高变化限幅 `max(3.5px, 1.5%)`，收缩方向额外 0.5 阻尼（放大快、缩小慢）；中心新息 >10px（急加速/转弯）时该帧位置过程噪声 Q ×2.5 提高跟手。离线仿真（60fps，静止车带 ±3.5px 宽高噪声 + 每 90 帧一次 10px 跳变）：宽高输出标准差 1.02→0.30 px、范围 5.8→1.2 px、滤波速度 3.9→0 px/s；匀速/加速运动轨迹误差与改前一致（位置误差 0.68px，尺寸误差 1.15px）。
- **自动校准补“外推后的画面贴合”**（`fit_ms`）：在 4K 关键帧/快照采样中把活动轨迹按快照时刻外推（`Tracker.at`）后与同一帧图像边缘比对，沿运动方向折算时间误差，窗口中位值参与 `kf_q_pos/kf_r_pos/push_extrap_sec` 的 A/B 代价；采样间隔 2s→0.6s，单窗口贴合样本 <4 则作废等待。实测把 `kf_q_pos 2500→2900` 判为明显变差并回滚（代价 0.70→3.33），此前会被误采纳。
- **非 4K 路径标注样本帧对齐**：`_report_frame_bgr` 以前取引擎最新帧（比检测框晚 1~3 帧），改为按检测时间戳从解码帧环形缓存取同帧，避免运动车辆的上传样本框整体落后。
- **模型恢复 960×544**：云端曾把检测模型热更新为 `det-yolo26n-704`（704×704，16:9 画面有效仅 704×396）；已把服务器上遗留的 960×544 int8 产物登记为 `det-yolo26n-544x960.pt`（rk3576，artifact 106，sha `861964b4…`）并激活，板端同步回 960×544，`infer≈23.5ms`、`fps≈60`，与 704 同耗时、有效分辨率 +36%。

### 11. 微调 yolo26n + 混合精度（Detect Head 回归层 float16）

- **微调**：云端用 295 条已标注 det 样本（80 类 COCO 基座，251 train / 44 val，imgsz=960，20 epochs，batch 8，lr0=3e-4）微调 `det-yolo26n-704.pt`：val mAP50 0.8614→0.9595，mAP 0.4958→0.6407。导出矩形 ONNX 输入 `[1,3,544,960]`、输出 `output0`。
- **hybrid 量化**：`hybrid_quantization_step1` → 在其 `custom_quantize_layers` 注入 20 个 float16 层（`output0`、`output0-rs` + 18 个 `/model.23/cv2.*` 回归/激活/Concat 节点）→ `step2` 导出 int8 RKNN（8,231,620 B，sha `fb65b8d2…`）。PC 仿真自检：ref_boxes=9、sim_boxes=8、sim_top_conf 0.604 / ref 0.802、mean_best_iou 0.882。
- **板端部署**：备份旧 960 模型到 `models/rknn/bak_old960/`，覆盖 `yolo26s_640_rk3568.rknn` + `.meta.json`（input `[1,3,544,960]`），`models/det_input.json` pin 为 `det-yolo26n-ft1-544x960-rk3576-int8`。4K 直播实测：`in 960×544`、`run_ms 29.1`、`det_fps 59.6`、`rga_fail=0`、`bad_frames=0`、`det_err=0`。
- **4K 暂停帧叠框偏差**（`fov_diag`，rows=116，旧 960 模型 → 新模型）：`dx` 中位 -0.89→-1.06、`|dx|` 1.22→1.67；`dy` 中位 -2.31→-1.52、`|dy|` 2.87→2.20；按框宽分桶 `dy` 中位：0–200 -0.20→-1.29、200–400 -1.58→-1.62、400–800 -4.92→-1.58、800+ -8.32→-4.69（近景大车垂直偏差明显收敛）。
- **双核乒乓**：板端已是 2 个 RKNN context 各绑一核（`rknn_set_core_mask(1u << ci)`）+ 2 个输出 bank 交替，等价于「两个单核 Worker 交替奇偶帧」；当前 4K 源下吞吐 59~60 fps（受 60fps 源上限）。
- **云端登记**：`det-yolo26n-ft1-544x960.pt`（model id 22，active）+ artifact 108（rknn/rk3576/int8，sha `fb65b8d2…`），板端 pin 与云端 payload 版本名/哈希一致，`ensure_pinned` 不再 404。
- **yolo26s 混合精度试跑（未采纳）**：同数据集微调 yolo26s（imgsz=832，val mAP50 0.8339→0.9588、mAP 0.4771→0.6605）→ 导出 480×832 ONNX → hybrid int8（17 层 float16，PC 自检 mean_best_iou 0.799）→ 登记为 `det-yolo26s-ft1-480x832.pt`（model 24 未激活 / artifact 112）。板端实测 `run_ms 44.0 ms`、`det_fps 39.6~47.5`（受双核吞吐 ~45fps 限制，达不到 60fps），4K 叠框 `dx -0.91 / dy -0.97`、`|dx| 1.53 / |dy| 2.50`（与 n-ft1 的 -1.06/-1.52、1.67/2.20 基本持平），精度/贴合无实质提升而帧率损失大，已切回 n-ft1 960×544（`run_ms ~29.5 ms`、fps 45~60）。
- **矩形云端变体切换修复**（`app/det_input.py`、`app/cloud_sync.py`）：`_parse_variant` 支持带连字符族名与「高x宽」非方形版本名；`_write_model_files` 按版本名声明的输入尺寸同步 `meta.input/input_h/w/imgsz`（此前热切换只换 rknn 不更新 meta，沿用了 544×960 的旧 input，导致新输入尺寸模型热身/自检按错误尺寸推理而失败）。

### 12. OCR 抢核隔离（检测帧率 50 → ~59）

- **根因定位**（4K 直播 A/B）：把 OCR 间隔临时设 3600s（等同禁用 OCR）后，检测推理 `26.0ms`、`p95 29ms`、`det_fps ~60`、`det_loops 59/s`；开启 OCR 时 `det_infer 30.2ms`、`p95 44ms`、`det_fps` 中位 50.5。OCR 的 `plate_pose_640` / `plate_rec` 用 RKNNLite 默认核掩码（RK3576 上落到 0_1 双核），每次 OCR 推理同时抢占两个检测 context，单次 OCR 的 `检测推理` 被拖到 ~150ms，反过来又造成大量重试。
- **车牌模型绑单核**（`app/plate.py`、`app/rknn_backend.py`、`app/edge_infer.py`）：多核 NPU 上车牌检测/识别默认 `core_mask=NPU_CORE_0`（环境变量 `CCTV_PLATE_CORE` 可覆盖；单核 NPU 不变），检测双核乒乓中另一核不再被打断。实测 `det_infer 30.2→26.3ms`、`p95 44→29~30ms`、`det_fps` 中位 50.5→**59.3**（前 10 个采样 56.7~61.3）。
- **OCR 重试收敛**（`app/tracker.py`、`app/relay.py`、`app/hardware.py`）：`vehicles_needing_ocr` 增加高置信度合法车牌后的 4s 冷却（`OCR_GOOD_COOLDOWN_SEC`，期间不再因车身框变大重复触发）；`OCR_MAX_ATTEMPTS 16→8`；`npu_dual_highres` 档位 `ocr_gap 0.25→1.0`、`ocr_batch 3→2`；高档位自适应 OCR 间隔目标由 源帧率×0.65 提到 ×0.92（低于目标就放宽间隔）。
- **通用 OCR（RapidOCR CPU）开关**（`app/ocr.py`）：`CCTV_OCR_GENERIC=0` 可关闭专用车牌模型失败后的通用 OCR 兜底（CPU 上数百毫秒/次、反复占 GIL）；关闭后 `det_fps` 中位再 +1~2，但脏污/模糊车牌兜底识别会失效，默认保留开启。
- **残余掉帧**：OCR 不再拖慢推理后，4K 密集车流时偶发掉到 35~48fps 与 `跟踪更新` 耗时（0.6→8~12ms）同步。
- **跟踪更新热点优化**（`app/tracker.py`、`app/motion.py`）：`_assign` 匹配矩阵、重复框判定（`_is_duplicate`→`_dup_matrix`/`_dup_mask` 批量版，已做等价性校验）、确认轨迹两两查重全部改为 numpy 整表计算；`MotionTracker` 增加无锁帧快照、二分选帧、手写小数组中位数、统一用「最近一对采样帧」算光流速度（此前各轨迹按 detect_ts 选帧把一次更新拆成 5~6 个 LK 分组），并为失活轨迹光流预取加 `LOST_MATCH_MAX` 上限。合成密集场景（50 框、35% 漏检）`tracker.update` 平均耗时 42.4→18.9ms（全匹配 50 框：42.4→8.95ms）。实机密集车流仍有 9~11ms 尖峰（与轨迹数不完全相关、低轨迹数时也会出现），主要是其他线程（OCR 4K 裁图/通用 OCR/解码）抢 GIL 造成的等待，不是 tracker 纯计算。
- **远景 ROI 与蒸馏**：`far.json` 的 ROI 补检此前已实测（叠加 24px 阈值后增益很小却掉 ~10% 帧率，见 `relay.py` `TRACK_MIN_CAR_W` 注释）；本轮的「4K 源 1:1 裁 960×544 复用同一权重」需要改 far 裁图源帧与方形 letterbox 约束，尚未实施；yolo26s-ft1 蒸馏 yolo26n-ft1 尚未开始。

### 13. 剥离 Detect Head 尾部解码（head6 六输出）+ 纯 INT8 + 双核共享权重

- **问题验证**：直接把含尾部解码的单输出 ONNX 纯 INT8 量化时，`output0` 用 per-tensor 量化（bbox 0~960 与 conf 0~1 共用 scale≈3.76），参考图所有类别分数被量化成 0（同图 hybrid 检出 car 0.5186，int8only cls_max=0.0），不可用。
- **ONNX 截断导出**（云端 `/root/export_head6_onnx.py`）：在 `model.23` 最后卷积后截断，输出 6 张量 `box_p3/p4/p5`（`[1,4,H,W]`，ltrb 网格单位）+ `cls_p3/p4/p5`（`[1,K,H,W]` logits），去掉尾部 grid 解码 / Sigmoid / Concat / Reshape。与原始 `output0` 逐点校验：box 最大误差 0、cls 1.4e-7。CPU 解码：`cx=(x+0.5+(r-l)/2)*stride`、`cy=(y+0.5+(b-t)/2)*stride`、`w=(l+r)*stride`、`h=(t+b)*stride`、`score=sigmoid(logit)`。
- **纯 INT8 RKNN**（云端 `/root/conv_head6_rknn.py`）：`det-ft1-544x960_head6_int8.rknn`（7,433,624 B，0 层 FP16）；box 输出 scale 0.05~0.07/zp -115~-127，cls 输出 scale 0.257~0.853/zp 118~124。
- **C++ 后处理**（`app/native/fastdet.cpp`）：自动识别 6 输出模型（按输出名 `box_p*/cls_p*` 映射槽位）；6 路输出各自 `rknn_set_io_mem` 零拷贝；原生输出为 NC1HWC2 `[1,C1,Hn,Wn,C0]`（box/cls 8bit 时 C0=16，P5 空间维合并为 1×512），新增 `Head6View` 统一按 c1/c0+行主序读取（已与 RKNNLite 输出逐点校验一致）；先对 8 个保留类别做 INT8 整数阈值粗筛（阈值由 `conf*0.5` 取 logit 换算），只对命中锚点反量化 box 的 4 通道并做 grid 还原；类内 NMS 不变。`rknn_outputs_get` 6 路拷贝实测比零拷贝慢 ~30 ms，故必须走原生零拷贝。
- **Python 兼容**（`app/edge_infer.py`、`app/detector.py`）：`decode_detect` 支持 6 输出列表（`_decode_head6`），自检/预热、`_resolve_head_meta`、`detect_far` 均传完整输出列表。
- **精度（24 张实景帧，`scene_close.mp4`/`scene_430.mp4`；均经 `_dedupe`；参考=ONNX float32）**：

| 模型 | 框数(参考86) | 精确率 IoU≥0.7 | 召回 IoU≥0.7 | 平均 IoU 精确/召回 | 匹配框置信度差 |
|---|---|---|---|---|---|
| 旧 hybrid（20 层 FP16） | 93 | 35.5% | 38.4% | 0.558 / 0.589 | -0.035 |
| **head6 纯 INT8** | 90 | **95.5%** | **98.8%** | 0.893 / 0.924 | +0.002 |
| head6 输出 FP16 | 88 | 95.5% | 97.7% | 0.897 / 0.918 | -0.007 |
| head6 cv2 分支+输出 FP16 | 88 | 95.5% | 97.7% | 0.905 / 0.926 | -0.007 |

  结论：head6 纯 INT8 的框与置信度已贴合 float32 参考（旧 hybrid 产物相对 float 有 ~10~15px 偏移和更多重复框）；再给输出/cv2 加 FP16 无必要，故采用纯 INT8。
- **实机 4K A/B**：旧 hybrid `run_ms 27.47 ms`、`post_ms 0.21 ms`、`detect_fps` 中位 43.4 / p95 52.0；head6 纯 INT8 `run_ms 20.55~22.13 ms`、`post_ms 0.55 ms`、`detect_fps` 中位 53.9~54.7 / p95 59.2~60.0（`inferred` 2280 帧/38.7s ≈ 59/s、NPU 60%、`det_err=""`、`rga_fail=0`、`bad_frames=0`）。NPU 推理净省 ~5.5~6.9 ms，CPU 解码多 0.34 ms。
- **双核共享权重**：第二个 context 改用 `rknn_dup_context(&cores[0]->ctx, &ptr->ctx)`（替代二次 `rknn_init`），共享只读权重内存；4K 实测功能正常（fps 中位 59.05、run_ms 26.4~27.0、p95 29~31、pred 12/keep 4）。
- **NPU/DMC 频率锁定（未采纳）**：负载下 `27700000.npu`/`dmc` 本就跑在 max（950 MHz / 2736 MHz）；强设 `performance` 后 run_ms 26.54~26.62（几乎不变）、p95 29~35 未收窄、fps 中位 47.95，无收益，已还原 `rknpu_ondemand`/`dmc_ondemand`。
- **云端与板端同步**：云端 artifact 108 已替换为 head6 纯 INT8（sha `a4ba7365e939…`、7,433,624 B，旧 hybrid 备份 `det-yolo26n-ft1-544x960_rk3576_int8.hybrid.bak`），model 22 metrics 增加 `head6` 记录；板端 `models/rknn/yolo26s_640_rk3568.rknn` 为 head6 模型、`models/det_input.json` pin sha 同步更新，服务已重启运行（`cctv-radar-start7.log`）。注意：云端 `convert_worker` 自动转换尚未内置 head6 截断，重新转换该版本需手工跑上述两个脚本，否则会被覆盖回 hybrid。
- **重启后长稳验证**（4K 直播源连续运行 6704 s）：`running=True`、`out_type=2`、`run_ms 21.17 ms`、`post_ms 0.57 ms`、`detect_fps 52.8`、`infer_ms 21.7`、`pred 7 / keep 3`、`det_err=""`、`rga_fail=0`、`bad_frames=0`、`feed_err=0`。

### 14. 车牌黄框跟随车辆移动修复（定位刷新加速 + 平滑/投影对齐）

- **重定位不再被冷却/OCR 间隔拖住**（`app/tracker.py`、`app/relay.py`）：
  - `vehicles_needing_ocr`：`good_cooldown` 4s 只限制重复读牌，`plate_stale` 时允许立即进入重定位；
  - 检测循环新增 `_needs_plate_reloc` + `PLATE_RELOC_SCAN_SEC=0.6`：已读好车牌但车身框缩放/视角已变（`plate_stale`）的车辆，不等最长 3s 的 OCR 间隔，按 0.6s 触发扫描；
  - `PLATE_STALE_RATIO 0.2→0.15`、`PLATE_STALE_ASPECT 0.12→0.10`，快速驶近/转弯时更早重定位。
- **重定位只做定位、不跑 CRNN**（`app/plate.py`、`app/ocr.py`、`app/pipeline.py`）：新增 `plate.locate_crop` 与 `read_plate_crop(locate_only=True)`；`PlateWorker` 对已读好车牌（`plate_valid && conf≥0.6`）的 `hint=None` 重定位走轻量路径（整车/分带 `_detect_boxes` 定位，跳过字符识别与预览编码，约省 100ms/次且不上报样本），结果带 `det_conf` 交 `apply_plate_result` 更新 `plate_rel`。
- **平滑提速 + 大偏差直达**（`app/tracker.py`）：`PLATE_REL_RATE 1.2→3.0`（车身归一化比例/秒）；`_move_plate_rel` 增加 `_rel_max_delta` 判定，偏差超过车牌自身宽度 30% 时直接 `plate_rel = plate_rel_target`，只对小幅抖动平滑（避免高速驶近/转弯时黄框拖尾）。
- **抓图帧时空对齐补齐尺寸外推**（`app/relay.py` `_make_fast_prepare`）：计算 `plate_rel` 的分母仍绑定抓图帧的 `ref_bbox`（非当前 `track.bbox`），并把 `bb` 的宽高按 `_kf_w/_kf_h` 速度随 `dt` 外推（±6% 限幅，与 `Tracker.predict_bbox` 一致），修正快照帧比检测帧新几十毫秒时框只平移不缩放导致的归一化误差。
- **前端刚体绑定**（`app/tracker.py` `to_dict`、`static/app.js`）：目标数据额外下发 `plate_rel / plate_quad_rel`；前端在完成速度外推 + 前后快照插值 + 显示低通平滑后，用最终车辆框 `(x,y,w,h)` 重新投影出 `plate_bbox / plate_quad` 再绘制，黄框与车身框零相对延迟（无相对字段时仍用原绝对坐标兼容）。
- **验证**：`_move_plate_rel` 单元检查通过（大偏差一步到位、小偏差平滑）；实机 4K 重启后 `out_type=2`、`run_ms 20.9 ms`、`fps` 中位 ~52 / p95 59.9、NPU ~59%、`det_err=""`；日志中重定位时段 `检测推理×10 / 字符识别×2`，确认轻量 `locate_only` 路径生效。

### 15. Python 侧 GIL/CPU 堵点治理（跟踪更新 5.4→0.75 ms、总耗时 42.5→33.7 ms）

- **问题定位**（`pipeline_timing` + 板端回放 cProfile）：C++ 后处理仅 0.55ms，但 `跟踪更新` 5.4ms（p95 11.6ms，峰值 ~10ms）、`后处理完成→Python 取帧` 2.7ms（p95 18.9ms，即 NPU 20ms 算完结果在队列里等 Python 取）、`坐标推送` 1.4ms（p95 7.3ms）。Linux 调度未绑核（进程亲和 0-7，小核 capacity 442 vs 大核 1024）。
- **Tracker 小矩阵走纯 Python 标量**（`app/tracker.py`）：卡尔曼 `AxisKF` 本就是纯标量；真正热点是 `_assign`（每帧 3~5 次）与 `_dup_matrix/_dup_mask`（每帧 2~3 次）在实时车流（5~15 个目标）下每次构造十几个 numpy 小数组，ARM 上 C-API 调度开销远超标量运算。新增 `_SMALL_MAT_PAIRS=400` 阈值：nt×nd ≤ 400 时走标量循环（`_dup_pair` 单对判定 / `_assign` 逐对算 IoU 或中心距），大于阈值仍走 numpy 整表广播；与 numpy 分支做随机等价校验（assign iou/dist、dup_matrix/dup_mask 全部一致）。合成 10 车 60fps 场景 `update` 中位 3.66→1.12 ms（p95 7.95→1.62），cProfile 中 `_dup_matrix+_assign` 占比从 ~6 成降到可忽略。
- **Python 进程绑大核**（`start.sh`）：按 `cpu_capacity` 取最高档核心（RK3576 为 cpu4-7 A72），`exec taskset -c "$BIG_CPUS" python -u -m app.main` 整进程绑定（`CCTV_NO_CPU_PIN=1` 可关闭；顺带修正原 CPU governor 循环里 `cpu4` 路径拼错的问题）。
- **热点 JSON 换 orjson**（`app/main.py`）：`/ws/targets` 推送与 `/api/targets` 改用 orjson（板端 venv 已装 3.13.0；`OPT_SERIALIZE_NUMPY`，不可用时回退标准库），减少坐标推送与 GIL 占用。
- **GIL 切换间隔**（`app/main.py`）：启动时 `sys.setswitchinterval(0.001)`（默认 5ms 一次的话，后台 OCR 纯 Python 片段最多能把检测线程憋 5ms，放大取帧/跟踪 p95 毛刺）。
- **外部 HTTP 轮询零序列化**（`app/state.py`、`app/main.py`）：检测线程在 `state.update_frame` 时把目标列表用 orjson 序列化成只读字节 `state.targets_json`，`/api/targets` 直接返回现成 bytes（零锁、零重复序列化、零对象遍历）；`/api/status` 增加 0.35s 响应字节缓存（加锁重建，避免多路轮询同时 miss 重复拼装 sysmon/hardware/timing）。
- 检查确认：`tracker.py` 无 `deepcopy`、无界历史列表（`_vel_hist` 按时间窗 pop、`_size_hist` 有 `maxlen`，轨迹按 `STALE_SEC` 清理）；`deepcopy` 仅雷达继承车牌缓存时偶发使用，不在热路径。
- **视觉确认**（浏览器实测板端 4K 页面）：视频正常播放、绿色车辆框持续绘制；有牌车辆黄色车牌框严格嵌在车辆框内并随车绑定（如 `#68` 车辆 `[1381,1214,557,495]`、车牌框 `[1604,1415,141,45]`、`plate_rel=[0.400,0.406,0.253,0.091]`；`#56` 车牌框 `[2381,1332,58,20]`、`plate_rel=[0.490,0.447,0.215,0.096]`）。验证后已恢复 4K 中继模式：`fps 58.1`、`run_ms 20.85ms`、`post_ms 0.56ms`、`server_draw=False`、`det_err=""`。
- **实机 4K A/B（同一数据源、同一采样口径）**：

| 指标 | 优前（中位 / p95） | 优后（中位 / p95） |
|---|---|---|
| 跟踪更新 | 5.38 / 11.61 ms | **0.75 / 2.68 ms** |
| 后处理完成→Python 取帧 | 2.74 / 18.85 ms | **1.19 / 9.40 ms** |
| 跟踪快照→坐标推送 | 1.37 / 7.28 ms | **0.36 / 1.24 ms** |
| 检测框→跟踪/快照 | 6.77 / 17.43 ms | **1.40 / 3.32 ms** |
| 单帧总耗时 TOTAL | 42.48 / 65.14 ms | **33.67 / 42.15 ms** |
| detect_fps | ~52（抖动大） | **59.6** |

  进程亲和：`4-7`（大核）；`py_prep 0.22ms / trk_upd 0.58ms / py_snap 0.29ms / py_push 0.32ms`；`det_err=""`。同一时段多次采样（外部多路轮询 + 车牌重定位 OCR 并发）：`跟踪更新` 中位在 0.2~3.3ms 间波动（绝大多数 1ms 内，偶发密集帧 3~4ms，仍远低于优前 10.8ms），`后处理完成→Python 取帧` 中位约 1.2~2.4ms / p95 9~16ms，`detect_fps` 58~60。

### 16. 原生热路径扩展、异步光流、HTTP/OCR 治理与 C++ Tracker Core

- **C++ 取帧与结果整理**（`app/native/fastdet.cpp`、`app/native/rk_fast_det.cpp`、`app/fastdet.py`）：`wait_flat(timeout_ms)` 用条件变量阻塞取帧（C++ 等待路径释放 GIL），64×8 float 平铺共享缓冲 `flat_ptr` + `np.frombuffer` 一次映射，每帧只返回 `(pts_ms, count)`；`configure_format/format_flat` 把类别表/中文名/阈值/车辆限高编进 C++ 完成结果整理（实测 0.0485ms vs Python 0.1236ms，2.55×）。
- **C++ 跟踪匹配工具**（`rk_fast_det.cpp`）：`tracker_assign/_dup_matrix/_dup_mask/tracker_leftover_accept` 纯标量实现，持 GIL 计算避免回拿 GIL 被其他线程拖慢；数组大小分支与 Python/numpy 行为逐项一致，等价性测试（dup 300 组、assign 3600 组、10/30 车回放）0 差异；`Tracker.update` 10 车 median 1.341→1.121ms，30 车 3.296→2.318ms（-30%）。
- **C++ Tracker Core**（`app/native/tracker_core.h`、`app/native/tracker_core_pybind.h`、`app/tracker.py`）：逐轴卡尔曼、尺寸中值/限幅、静止滞回锁、ByteTrack 两段匹配、剩余框查重、确认去重、失活/出画/回收、类别投票与自动校准质量累计量整体下沉 C++；`rk_fast_det.so` 暴露 `TrackerCore`，Python `Track` 只保留车牌/OCR/雷达等附加字段并同步镜像状态，扩展缺失或 `CCTV_TRACK_FILTER=raw` 时自动回退原 Python 路径。600 帧离线 Golden Test（多车/静止再启动/遮挡重连/低分框/重复框/跨类/非车辆/出画/丢帧/动态 KF 参数/分辨率切换/CMC+光流）Python 与 C++ 逐帧一致：12840 行 max_abs 2.27e-13，含 `apply_kf_params` 与 motion 路径的集成测试同样 0 差异；M5 板端重编译 `rk_fast_det.so` 后同一 Golden Test 逐帧（6 位小数）完全相等。实机 4K 恢复后：`fps 59.2`、`tracking 0.41ms / p95 0.66ms`、`总耗时 33.24ms / p95 41.73ms`、`det_err=""`、日志 0 Traceback，自动校准正常基于 core 质量计数迭代。
- **异步光流**（`app/motion.py`、`app/tracker.py`、`app/relay.py`）：检测线程只 `queue_prefetch` 登记（mean 0.0049ms / p95 0.0051ms），运动线程 `service_pending()` 执行 LK；只对 active 轨迹算光流（失活轨迹不再参与 LK），LK `winSize=(15,15)/maxLevel=2`，速度缓存按 0.12s 时间桶（调用 15→7 次/s）。
- **调度与 GIL 治理**（`app/relay.py`、`app/main.py`）：解码/送检/检测线程 `nice=-10`；`/api/status` 1.5s、`_model_status` 5s、`pipeline_timing` 2s 快照、`/api/radar/adc` 空闲 2s、`/api/plate/{tid}` 短缓存、`/api/targets` 返回预序列化字节；OCR `OCR_MAX_ENQUEUE_PER_FRAME=1` 单帧最多入队 1 辆并把多车尖峰摊到后续帧（繁忙窗口 p95 未再出现 62.64ms，最高 48.22ms，fps 58.7~60.6）。
- **雷达 ADC 去假噪声/FFT**（`app/radar_adc.py`、`app/main.py`）：删除 32×512 复矩阵假噪声合成与 2D FFT，改为按目标 range/doppler bin 直接写稀疏频域复数 IQ 谱 `rd_iq` 并缓存（`snapshot_adc`，目标快照不变时零计算复用）；空目标时 `rd/range` 为全零空谱，前端文案同步为「空谱」。
- **4K I 帧与 MPP 解码核查**：`fastdet.cpp` 已开启 `base:split_parse=1`、`MPP_DEC_SET_IMMEDIATE_OUT`、`MPP_DEC_SET_ENABLE_FAST_PLAY`；当前解码出帧均值 ~6.7ms / p95 12.1ms，仍在 16.67ms 帧预算内。GOP 长度/Smart P 属于推流源侧配置，代码内无需改动。
- **RGA 关键路径瘦身 + 解码/RGA 线程解耦**（`app/native/fastdet.cpp` `producer_loop/rga_loop`）：主 RGA 缩放完成后立即发布推理 bank 并唤醒 NPU 核线程，把环形缓存拷贝与按需快照拷贝挪到发布之后（与推理/下一帧解码重叠）；环形缓存改为隔帧拷贝（30Hz，最近帧年龄仍 ≤33ms，满足 15Hz 运动采样与 OCR 对齐）；producer 只负责 `decode_get_frame` + 选空闲 bank，RGA（缩放/快照/环形缓存）移入独立线程 `rga_loop`，与下一帧 VPU 解码并行（RGA 工作队列上限 4，阻塞超时丢帧归还 bank，避免拖住解码）。实测 `解码出帧→RGA 缩放` 4.23ms→1.86~2.0ms，`码流送检→解码出帧` 5.5~7.0ms→4.5~5.2ms / p95 10.6→8.3~9.7ms，低负载总耗时 33.24ms→29.26~30.54ms / p95 41.73→36.12~37.28ms；6~7 目标繁忙窗口 32.9~34.9ms（推理 21.4ms / p95 25ms 为主导），`fps 59~60.8`、0 Traceback，OCR/运动估计正常。注：当前检测走 1920×1080 VP9 双流，并非解码 4K 整帧；板端 MPP 头文件未暴露通用 downscale/PP 命令（仅 thumbnail 钩子），且主 RGA 已压到 ~1.9ms，硬件缩小收益有限、暂未启用。
- **模型侧三方案摸底（云端 251/44 微调集 + M5 rknnlite 同口径）**：
  - 方案3（激活替换）：`yolo26n-ft1` 训练期受 `Conv.default_act` 共享单例影响，需先改 `Conv.default_act` 再微调；ReLU 微调 18 epoch 后 val mAP50 0.9595→0.9492、mAP50-95 0.6407→0.6146，但 ONNX 生成 87 个 Relu（Sigmoid 仅剩检测头 1 个），RKNN 纯 INT8 体积 7.4M→3.9M；M5 单核 rknnlite 单帧 p50 **23.04ms→20.54ms（-2.5ms，-11%）**，p95 23.6→24.5ms（再测 20.4ms 级）。Hardswish mAP50 0.9537/mAP 0.6647（mAP 反超），但 RKNN 未融合加速，p50 23.00ms 无收益，淘汰。
  - 方案2（通道剪枝+KD）：Torch-Pruning 1.3.1/1.5.1 在 YOLO26 的 C3k2/C2PSA/Concat 依赖图上报 `IndexError: list index out of range`（`_fix_dependency_graph_non_recursive`），1.6.0 构造剪枝组时挂起超时；本轮未得到可训练的剪枝模型，未验证。Ultralytics 8.4.250 已内置 `distill_model` 蒸馏参数，待剪枝/替换骨干跑通后可直接复用。
  - 方案1（单路轻量/重参数化骨干原型，脚本 `_probe/model_exp/exp_backbone.py`，云端产物 `/root/model_exp/{lite,lite1,repvgg}`）：向 ultralytics `parse_model` 注入自定义 `LiteBlock`（DWConv + 1×1 expand/project，单路残差）与 `RepVGGBlock`（train 3×3+1×1+identity 分支，`switch_to_deploy()` 融合为单路 3×3，随机输入融合前后 9 块 max_abs_diff=6.1e-5）；backbone 11 层保持 P3/P4/P5 通道 64/128/256 与 neck/Detect 索引不变，全局激活改 ReLU，用 `pretrained=det-yolo26n-ft1` 迁移 neck/head 权重，251 张训练图 20 epoch 跑通“训练→deploy→ONNX→head6→纯 INT8 RKNN→M5 bench”闭环。M5 单核 rknnlite（停服务同口径，多次复测）：基线 p50 22.8~23.0ms / p95 23.3~23.5ms；ReLU p50 20.25~20.48ms / p95 20.7ms；Lite(e=2，4.01GFLOPs，3.2MB) p50 **17.5~17.7ms** / p95 18~19ms；Lite(e_hi=1，3.52GFLOPs，3.1MB) p50 **16.8~17.0ms** / p95 17.1ms（相对基线 -26%，相对 ReLU -17%）；RepVGG(deploy 单路 3×3，5.77GFLOPs，3.6MB) p50 **17.8ms** / p95 18.2ms——静态 FLOPs 仅 -5%，但把 backbone 的 C3k2/C2PSA 换成纯 Conv+ReLU 后 RKNN 调度效率明显更高，实测接近轻量块。三者均未达 13~16ms。**局限**：新骨干无预训练权重、仅 251 张训练图，20 epoch 后 val 精度不可用（Lite/Lite1 mAP50 < 0.001，RepVGG 0.005），当前结果只能作为 NPU 测速参考，不能作为上线模型；要达到可用精度需 ImageNet/COCO 预训练骨干、更大训练集与蒸馏，并同步替换 neck 的 C3k2（占 ~1.8GFLOPs）才可能进一步压到 13ms 级。
- **RKNN 底层开关 / NV12 输入 / 逐层 profile 复核（M5 停服务、C API 零拷贝 `set_io_mem` 同口径）**：
  - C API 零拷贝单帧 p50：基线 16.3ms / ReLU 14.0ms / Lite1 10.7ms（同模型 rknnlite 测为 22.9/20.4/17.0ms，差额来自 rknnlite 每帧输入/输出拷贝；fastdet 走零拷贝，应以 C API 数字为准）；单 context core0/core1 均 ~16.3ms，`mask=3` 双核合跑 18.3ms 更慢。
  - SRAM：`rknn_query(RKNN_QUERY_MEM_SIZE)` 返回 `total_sram_size=0 / free_sram_size=0`，`RKNN_FLAG_ENABLE_SRAM` 对基线/Lite1 的 p50 均无变化（16.32 vs 16.24ms、10.70 vs 10.70ms）；`rknn_dup_context` 已在双核 context 使用，无可再挖的 SRAM 共享收益。
  - NV12 输入：`rknn.config(inputs_yuv_fmt=['nv12'])` 可用，但编译器在模型头插入整套 YUV 预处理（输入变为 Y 544×960 + UV 272×960 两路，并插入 `imagesyuv2rgb` Conv + `ConvTranspose:imagesyuv2rgb_inverse_tile`）；逐层 profile 显示该 ConvTranspose 单算子 17.7ms，整模型 C API p50 30.96ms vs RGB 10.70ms（多 ~20ms），不可用；当前 RGA NV12→RGB888 整段仅 ~1.9ms。
  - 编译等级与逐层 profile：rknn-toolkit2 2.5.0 的 `rknn.config` 默认 `optimization_level=3`，无需再设；用 `RKNN_FLAG_COLLECT_PERF_MASK` + `RKNN_QUERY_PERF_DETAIL` 在 M5 拿到逐层耗时：除 InputOperator 外全部 Target=NPU，无 CPU fallback；主要热点为 neck layer22 C3k2 内 attention Softmax（perf 模式下基线 1.49ms / Lite1 2.12ms）、Detect layer23（2.75/3.28ms）及高分辨率首层 Conv/depthwise，后续 neck 轻量化应优先处理 layer22 的注意力与 C3k2。
- **零拷贝 C API 基准工具与真实流水线 A/B（M5，`tools/rknn_bench.c`）**：工具固化到仓库 `tools/rknn_bench.c`（`/tmp/rknn_bench`，用法见文件头注释：`--mode single|dual|perf`），single 与 fastdet 一样每次 `rknn_set_io_mem + rknn_run`（120 次取 p50/p95），dual 用 `rknn_dup_context` 建两 context 分别绑 core0/core1 双线程并发模拟双核乒乓。结果（ms）：

  | 模型 | single p50 | dual p50/p95 | dual 合计 fps |
  |---|---:|---:|---:|
  | 生产基线（sha `a4ba7365…`） | 16.74 | 18.67 / 18.93 | 100.3 |
  | ReLU | 14.33 | 16.37 / 16.65 | 113.1 |
  | Lite (e=2) | 11.55 | 12.94 / 13.15 | 144.4 |
  | Lite1 | 10.92 | 12.30 / 12.41 | 152.3 |
  | RepVGG | 10.25 | 11.2~11.6 / 11.3~11.7 | 162~168 |
  | Hardswish | 16.72 | 18.72 / 18.90 | 100.3 |
  | YUV Lite1 | 32.67 | 31.89 / 32.01 | 58.6 |

  零拷贝口径下排名与 rknnlite 不同：RepVGG 最快（单核 -39%、双核吞吐 +62%），Lite1 次之；双核并发争用使单帧比单核多约 1.4~1.9ms（基线 16.9→18.9、ReLU 14.3→16.4、Lite1 10.9→12.3）。
- **fastdet 实机流水线 A/B**（本地 `uploads/scene_430.mp4` 1080p59.94 80s，临时替换 `models/rknn/yolo26s_640_rk3568.rknn`、`CLOUD_URL=` 关闭云端同步、关闭 autotune，运行 20s 取 10 次 `/api/status` 中位）：基线 `fps 58.9 / infer 18.17 / run 17.95 / total 58.27 / p95 124.75 / det 4`；ReLU `59.9 / 15.14 / 15.14 / 55.18 / 122.79 / 6`；Lite `59.9 / 11.74 / 11.85 / 49.67 / 117.61 / 0`；Lite1 `60.0 / 11.84 / 11.73 / 53.04 / 121.55 / 6.5`；RepVGG `59.9 / 10.42 / 10.39 / 48.44 / 99.9 / 0`。注意本地 MP4 为含 B 帧 H.264（`det_has_b=1`，`dec_ms ~31~36ms`），total/p95 绝对值不能与网络 VP9 源（dec ~5ms、total ~29~30ms）直接对比；`infer/run/fps` 为同源可比项；所有模型均跑到源 60fps 上限，因此 fps 差异被拉平。Lite/Lite1/RepVGG 精度不可用（val mAP≈0，Lite/RepVGG 在本视频 0 检出），只有 ReLU 可直接上线（实测推理 -2.8ms、total -3.1ms、fps +1）。测试后已恢复原模型（sha `a4ba7365e939…`）并重启单进程生产服务。
- **方案A：ReLU yolo26n-ft1 + yolo26s-ft1 蒸馏微调**（脚本 `_probe/model_exp/exp_distill.py`，云端 `/root/model_exp/distill/`）：以 ReLU 微调 `best.pt` 为 student、`det-yolo26s-ft1-480x832.pt` 为 teacher，`distill_model`/`dis=6.0`、20 epoch、batch4、lr0=2e-4、251 张训练图。val：mAP50 **0.9410** / mAP **0.6378** / mAP75 **0.7344**（ReLU 0.9492/0.6146/0.7162，基线 0.9595/0.6407/0.7683）：mAP50-95 较 ReLU 回升 +2.3pt、距基线仅 -0.3pt，但 mAP50 较基线 -1.9pt。ONNX 确认 87 个 Relu / 1 个 Sigmoid；RKNN 纯 INT8 4.0MB；M5 零拷贝 C API：single p50 14.32ms、dual p50 16.28ms / 114.7fps（与 ReLU 持平，较基线单核 -15%、双核吞吐 +15%）；fastdet 实机同源（scene_430）：`fps 60.0 / infer 15.12 / run 15.29 / total 48.75 / p95 92.98 / det 7`，`keep=4` 与基线/ReLU 一致。结论：蒸馏有效补回 mAP50-95，但 mAP50 尚未回到 0.95 门槛；模型产物保留在 `/root/model_exp/distill/exp_head6_int8.rknn`（M5 `/tmp/distill_head6_int8.rknn`），暂未替换生产，已恢复基线 sha `a4ba7365e939…`。
- **车牌 OCR 链路核查（2026-12-31）**：识别网络 `app/plate_net.py::myNet_ocr_color` 为纯 CNN（VGG 风格）+ 高度 MaxPool + 1×1 字符头 + CTC 贪心去重，带并行颜色分支，无 LSTM/RNN，不是 LPRNet/SVTR；板端走 Python `rknnlite`（`RknnRunner`，core_mask=NPU_CORE_0）。板端 `plate_pose_640_rk3568.rknn`（sha `9af8720b3d9a…`）与云端 `pdet-yolo26n-plate-detect_rk3576_int8.rknn` 逐字节一致，`plate_rec_rk3568.rknn`（sha `b0357668316f…`）与 `rec-plate_rec_color_rk3576_int8.rknn` 一致——两者本来就是 rk3576 目标编译，仅沿用旧文件名，不存在 rk3568 兼容模式降速。M5 单核 rknnlite：plate_pose p50 16.55ms、plate_rec p50 1.85ms；plate_pose C 零拷贝单核 p50 14.63ms（rknnlite 开销仅 ~1.9ms，rec 更小），改 C 零拷贝总收益约 2ms，不是 10ms。车牌检测输入为整车/分带 crop 经 letterbox 到 640，降 320 会明显影响小/远车牌检出，需专用验证集确认。hint 快速路径已存在，当前边距 x -8%/+8%、y -18%/+18%。随后已统一把板端本地 rknn 文件改名为 `yolo26s_640_rk3576.rknn` / `plate_pose_640_rk3576.rknn` / `plate_rec_rk3576.rknn`，并同步 `detector.py`、`plate.py`、`cloud_sync.py` 注释、README 与 `tools/rknn/convert_rk3568.py` 输出后缀规则（`--target rk3576` → `*_rk3576.rknn`），避免本地旧 `_rk3568` 文件名继续造成误解。
- **车牌 OCR 迁入 C API 零拷贝**（`app/native/plate_native.h`、`app/native/rk_fast_det.cpp`、`app/plate.py`）：新增 `PlateDetectorNative`（BGR 裁图 → RGA 硬件 letterbox + BGR→RGB 直接写入 `rknn_create_mem` 输入，零拷贝绑定原生输出，在 C++ 内完成 2 类 + 4 角点解码与类内 NMS）和 `PlateRecognizerNative`（168×48 BGR 按模型 `w_stride=176` 写入输入 dma-buf，零拷贝读 FP16 chars/color 输出，在 C++ 内完成 softmax + CTC 贪心去重 + 颜色 argmax）；`rknn_run` 期间释放 GIL，`CCTV_PLATE_NATIVE=0` 可回退 Python rknnlite。识别输出与旧 Python 解码逐项一致（20 组随机输入 text/color 0 差异，min-conf max diff 1.8e-7），248 张车牌裁图抽检旧/新检测命中均 103/103、top1 框 IoU>0.5 96/97（均值 0.91）、top1 识别文本 91/91 一致；极端小图（如 34×34 放大 18.8 倍）超出 RGA 缩放上限时 `plate.py` 自动回退 rknnlite。单次耗时：plate_pose 18.65→16.05ms（-2.6ms），plate_rec 2.67→1.11ms（-1.56ms，TTA 多路时累计收益更大）；实机 scene_close2 主检测 `run_ms 17.88ms` / `fps ~60` 不变，OCR 分段单轮耗时由旧 79~147ms 降至 63~104ms（同源有波动），车牌列表正常识别。
- **NV12 DMA-BUF 直裁剪原型评估（暂不替换 BGR numpy 裁图）**：在 `PlateDetectorNative` 增加原型 `load_nv12_source / detect_nv12_rect / detect_nv12_fd`，用 RGA 从 NV12 fd 一次完成车辆框裁剪+缩放+NV12→RGB+灰边写入 NPU 输入。微基准（800×600→640×480，含服务并发）：fd NV12→RGB `0.71~0.89ms`，当前 numpy virtualaddr 逐行 copy+RGA `2.9~3.6ms`（RGA 单独 1.8~2.3ms），整幅 fill640 另占 `0.6~0.8ms`。样图测试：偶数框坐标检测框与旧路径基本重合（±1px，分数略变，如 0.9893→0.9775），奇数框需向外偶对齐并映射 offset 否则框偏移。结论：当前 pose 总耗时约 16ms 中纯 NPU 已占 ~14.6ms，现有预处理+解码平均开销仅 ~1.4ms，替换路径预计平均每轮 OCR 只能再省 0.5~1.5ms；而当前 `pipeline.py` 的 OCR 任务依赖同一份 BGR numpy 裁图做后续 CRNN/TTA/增强/预览，若仅 pose 改 fd 仍保留 numpy 裁图，净收益很小；若整链路改 fd 需给 fastdet 增加 ring 帧 fd 暴露与槽位锁生命周期管理，风险高。因此生产仍保留当前原生 BGR RGA 零拷贝路径，`detect_nv12_fd` 仅保留为后续重构候选，不接入 OCR。
- **OCR 车辆取图去 BGR numpy（快照环形缓存 dma-buf fd + RGA 裁图 + cv2 ROI 转换，2026-12-31 已完成并上线）**：
  - **单算子基线**（板端实际 `app.plate` 函数，服务并发下）：`_enhance` p50 1.01ms、`_flatten` 0.54ms、`_tophat_candidates`(2 路) 0.67ms、`_warp` 0.33ms、`_preview`(resize+JPEG) 1.86ms、`_native_jpeg` 0.13ms、`cv2.resize(168×48)` 0.043ms；PyAV 侧 `VideoFrame.from_ndarray(nv12 1080p)` 5.58ms、`nv12→yuv420p` 1.65ms、`_crop_roi_yuv420p` PyAV swscale 4.93ms（空载 2.6~3.8ms；4K ROI 尺寸在并发下 4.7~13.9ms）。
  - **fastdet 环形缓存支持零拷贝抓帧**（`app/native/fastdet.cpp/h`、`rk_fast_det.cpp`、`app/fastdet.py`、`app/det_backend.py`）：环形槽位增加 `ring_ref`（0 空闲 / >0 OCR 持有 / -1 写入中），写线程选空闲槽位且拷贝在锁外完成，读侧跳过写入中槽位；新增 C API `fastdet_grab_frame_fd / retain_frame_fd / release_frame_fd` 与 pybind `grab_snapshot_fd(want_pts, max_dist) -> (slot, fd, w, h, pts)`；同批多辆车各 `retain` 一次、`pipeline.OcrWorker` 在识别结束后 `finally` 释放。`CCTV_OCR_FD=0` 可回退旧 PyAV 快照路用于 A/B。
  - **RGA 从帧 fd 直接裁车辆 BGR**（`plate_native.h::crop_nv12_fd_bgr`、`relay._crop_roi_fd`）：NV12 dma-buf → RGA 裁剪+CSC 输出 BGR888；RGA 要求 BGR 行跨步 4 字节对齐，非 4 倍宽度先输出到临时缓冲再逐行拷回紧凑 numpy。正确性：与 cv2 NV12→BGR 逐像素对比 mean_abs 0.26~0.40、max 1（含 130×90/260×220/640×480 及非 4 倍宽 258/262）；耗时 0.23ms（130×90）/0.41ms（260×220）/0.68ms（640×480）。
  - **pose 检测直接走 NV12 fd**：`plate._detect_boxes` 在 `fd_ctx` 存在时调用 `PlateDetectorNative.detect_nv12_fd`（RGA 从帧 fd 裁剪盒区域+letterbox+转 RGB 写 NPU 输入），`recognize_crop/locate_crop/ocr.read_plate_crop` 透传 `fd_ctx`；与 `detect_bgr` 框偏差 ≤1px、分数略升（0.73→0.82 等），单次耗时基本持平（16.3 vs 15.7ms，NPU 主导）。失败自动回退 `detect_bgr`。
  - **4K 主码流 CPU 帧裁图去 PyAV**（`relay._crop_roi_yuv420p`）：保留 Y/U/V 平面切片，但拼成 I420 后改用 `cv2.cvtColor(..., COLOR_YUV2BGR_I420)` 替代 `av.VideoFrame.from_ndarray + reformat`；像素差 mean 0.03~1.32、max ≤3；4K ROI 并发实测：240×200 4.69→0.29ms、400×300 5.21→0.75ms、640×480 7.25→1.62ms、800×600 10.44→3.30ms、1200×900 13.93→3.19ms（生产 YouTube 4K 源 `车牌取图·裁ROI` 均值 ~1.4ms）。
  - **整链路 A/B**（板端文件源 `scene_close2.mp4` 1920×1080 35s，`CCTV_OCR_FD=0` vs 默认，20s/30s 两个窗口一致）：`车牌取图·裁ROI` **15.46/15.51ms → 1.25/1.40ms（-14ms/次 OCR）**；`OCR 取帧时间差` 13.47ms p95 50.0 → 11.14ms p95 33.0（20s 窗口 13.77/50.0 → 11.5/33.0）；主链路 `fps 61.0/61.2 → 61.3/58.9`、`infer 18.2/18.4 → 18.0/18.1`（OCR 在后台线程，不影响主链路帧率）。
  - **精度回归**：60 张难例车牌裁图（可定位 4 张：RGA 路与旧路结果 4/4 一致、框差 ≤1px）+ 4 张检测帧 ×6 位置（含奇偶坐标）对比 RGA fd 路 vs 旧 cv2/BGR 路：定位框差异平均 1.2px（最大 8px 出现在一张难例读字变化时），有效车牌 6/6 vs 6/6，同位置可读车牌结果一致或 RGA 路置信度更高（如 `粤H8X766` conf0.636 → `粤HBX766` conf0.998），无系统性回退；生产 YouTube 4K 源运行 30s 诊断：定位成功率 86%、识别成功率 64%、0 Traceback、fps~59、infer~21ms、lag~33ms。
  - **CRNN 增强/TTA 预处理未迁 C++ 的依据**：实测 `_enhance/_flatten/_tophat/_warp` 均在 0.3~1.0ms，且只在基线 CRNN 失败时才触发（已实现惰性 TTA 首个合法高置信即停）；OCR 单轮 60~150ms 中主导是 pose/rec 在 NPU 上的排队与争核（空载 pose 16ms / rec 1.1ms，并发下 30~60ms），迁 C++ OpenCV（板端 4.6.0，与 Python cv2 5.1.0 版本不同）预计每次仅省 <1~2ms 却有 CLAHE/插值精度漂移风险，收益/风险不划算，保留 Python 预处理。
  - **推送快照 C++ 化试验（测试后回退）**：
    - 临时细粒度插桩（生产 YouTube 4K 源、繁忙时刻 targets=4~8）：主链路剩余 Python 成本为 `trk_state` 0.2~0.7ms、`trk_pair` 0.2~0.5ms（偶发 3.5ms 尖峰，随 GIL/调度波动）、两次 `_snapshot` 的 `to_dict` 各 0.3~0.5ms（8 目标时 0.8/1.8ms）、`state.update_frame`/orjson 0.2~0.5ms、`push` 其余 0.1~0.3ms；OCR 后台线程 4K 裁图 1.4~4.2ms、CRNN 预处理 0.3~1.0ms/算子；整体仍由 RKNN 推理 20~21ms 主导。
    - 原型实现 `rk_fast_det.build_targets`（C++ 复刻 `Track.to_dict` 全字段：保留 `at()` 外推，将 26 次 `round()` 与 dict 构造下沉 C++，含雷达/地面坐标分支）。等价性：120 组随机化用例（多类目标/plate_rel/plate_quad_rel/雷达/地面/过期条件）JSON 逐字节 0 差异；离线 9 活动目标 0.311→0.209ms（-33%，每次快照省 ~0.1ms，每帧两次约 0.2ms）。
    - 生产同源 A/B（YouTube live 连续两轮 ×6 采样）受车流/负载波动（开启轮 track_n 41/19 更忙）影响未见可测收益；该模块与 Python `to_dict` 21 字段强耦合、后续改字段存在漂移维护风险，而收益 <1% 总链路，故回退并清理临时插桩，生产保留 Python 路径（服务已恢复运行）。
    - 结论：当前剩余可下沉 C++ 的 Python 工作均在亚毫秒级（每帧合计 1~2ms 量级），分散在快照/跟踪镜像/推送状态更新；主链路已被 NPU 推理 20~21ms 限制，继续搬 Python glue 的边际收益很低，后续若要继续压延迟应优先看模型/NPU 调度或端到端链路，而非继续 C++ 化 Python 胶水。
  - **总耗时 p95 波动点治理（取帧等待口径 + AI 推理尾部）**：
    - **波动点 1「Python 取帧 p95 18.9ms」实为统计口径虚高，不是 GIL 抢占**：旧公式 `engine_p95 − (dec_mean + rga_mean + infer_mean + post_mean)` 从总耗时 **p95** 里扣各段 **均值**，把各段尾部方差全部累计进「取帧」一项。改为真实测量：C++ `run_bank` 入队时记录 `ready_ms=now_ms()`（CLOCK_MONOTONIC），`fastdet_last_ready_ms()` / pybind `last_ready_ms` 暴露到 Python，`relay` 取到结果后按 `perf_counter()*1000 − ready_ms` 记 `pick_wait_ms`，`timing_info` 的「后处理完成→Python 取帧」优先使用该真实样本（旧公式仅作无样本回退）。生产 60s（15 样本）实测该段 **0.54ms 均值 / 1.78ms p95（p95_max 3.07ms）**，与 18.9ms 差一个量级。
    - 自动校准运行态检查：状态在 cand/back 间切换、代价长期 4.5 vs 最优 1.57 未收敛（参数 `kf_q_pos` 3300→2900 回滚、`push_extrap`、`lost_hide` 持续变动），但自动校准 ON/OFF 双轮 A/B（各 12 样本）取帧 p95 无改善（OFF 轮 19.68 vs ON 轮 16.84，同为旧口径），证明其并非取帧 p95 主因。仍保留低开销治理：`CCTV_AUTOTUNE=0` 启动即关闭（`_autotune_loop` 直接跳过取样）、`autotune.is_locked()` 收敛锁定后边缘采样 0.6s→1.5s、`CCTV_AUTOTUNE_EDGE_SEC` 可调、`_autotune_edge_sample` 优先读 fastdet 环形缓存快照（免按需 RGA 拷贝）。
    - **波动点 2「AI 推理 p95 28.5ms」确认为后台 OCR 与主检测抢 NPU**：多组环境 A/B（生产 YouTube 源各 12 样本）——默认 infer 21.45/27.61ms；`CCTV_OCR_EDGE_GAP=60`（几乎停 OCR）19.96/22.29ms；`CCTV_OCR_EDGE_GAP=2.0` 20.30/23.13ms；`CCTV_PLATE_CORE=NPU_CORE_AUTO` 20.26/23.16ms；`CCTV_AUTOTUNE=0` 21.69/27.71ms（无改善）；文件源 scene_430 17.43/18.76ms。可见 OCR 提交频率（尤其未定位时的分带二次扫描与 pose_640）是推理尾部主因，自动校准无关。
    - 治理措施：`relay._adapt_ocr_gap` 增加 `infer_tail = infer_p95 − infer_mean ≥ 4.5ms` 作为抢核判据（≤3.5ms 才回收），日志带 `infer_tail=xx.xms`；`plate._bands_enabled()` 增加 `CCTV_PLATE_BANDS=0` 关闭分带二次扫描（文件源对比几乎无差异但省掉无谓分带推理）。
    - 生产复测（YouTube 源，重启后 15×4s）：`fps 59.6`、`npu 57.3%`、`targets 2.9`、`ocr_gap` 1.15s 均值 / 2.20s 最大，日志可见 1.00→1.30→1.69→2.20→1.87 随 `infer_tail` 自动伸缩；**AI 推理 20.33ms 均值 / 23.30ms p95（p95_max 27.37）**（原报告 21.4/28.5），**后处理完成→Python 取帧 0.54/1.78ms**（原报告 2.4/18.9），其余段：推理输出→后处理 0.55/0.60、检测框→跟踪/快照 1.50/2.73、码流送检→解码 5.04/10.22、解码→RGA 1.86/3.24、跟踪快照→坐标推送 0.48/1.52，0 Traceback。
    - 顺带修复：板端 `app/radar_adc.py` 为 12-27 旧版（缺 `snapshot_adc`），导致重启后 `/api/radar/adc` 持续 500 `AttributeError`，重新上传后恢复 200；其余 `app/*.py` 本地/板端 MD5 已逐一核对一致。

---

## 三、评估过但未采纳的方案

| 方案 | 实测结果 | 结论 |
|---|---|---|
| 单 RKNN context 双核合跑 | `run_ms` 29.2→22.2 ms，但检测帧率 43~56→34~41 fps，端到端持平 | 已还原 |
| `RKNN_FLAG_ENABLE_SRAM` / `DISABLE_FLUSH_INPUT_MEM_CACHE` / `MODEL_BUFFER_ZERO_COPY` | `run_ms` 均在 23.6~23.9 ms 噪声内 | 保留默认 |
| `push_extrap_sec` 调到 0.08s | 推送滞后最高 23 ms | 取 0.10s |
| 检测流 H.264 | 全带 B 帧，解码等待 +33 ms | 改用 VP9（同分辨率优先） |
| 光流采样 30Hz + 480×270 | 检测帧率 59→53 fps，CPU 24% | 保持 15Hz / 320×180 |
| 同步缓冲 200 ms | age 同为 0、插值同为 100%，仅显示延迟再 +50 ms | 取 150 ms |
| NPU/DMC governor 锁 performance | run_ms 26.54~26.62 不变、p95 29~35 未收窄、fps 中位 47.95 | 已还原 ondemand |
| 单输出 ONNX 全模型纯 INT8（不剥离 Head） | 输出张量 bbox+conf 共用量化尺度，参考图 cls 全部变 0 | 不可用，改 6 输出 head6 |
| head6 输出/cv2 分支保留 FP16 | 精度与纯 INT8 持平（IoU 0.9 vs 0.893），多占 FP16 层 | 采用纯 INT8 |

---

## 四、构建、重启与验证

### 板端编译与重启

```sh
# 上传改动的源码到 /root/aibox-cctv-rader 后，在板端执行：
cd /root/aibox-cctv-rader && sh tools/build_fastdet.sh
# 重启服务（新日志另起文件，避免旧日志过大）
cd /root/aibox-cctv-rader && ./stop.sh
cd /root/aibox-cctv-rader && setsid nohup ./start.sh >> cctv-radar-start7.log 2>&1 < /dev/null &
```

服务日志：`/root/aibox-cctv-rader/cctv-radar-start7.log`
启动后可看到：
- 旧单输出模型：`[fastdet] native out: type=1 ...`
- head6 六输出模型：`[fastdet] head6 out[0] box_p3: type=2 ...`（6 行）+ `原生零拷贝检测管线就绪 ... out=[84,0] type=2 cores=2`
- `检测流 vp9 1920x1080 无 B 帧`

### 验证指标入口

- `/api/status` → `pipeline_timing`（耗时主链路及子项）、`relay_diag.fast`（`run_ms/rga_ms/dec_ms/get_ms/post_ms/frames/inferred/bad_frames/det_err`）、`relay_diag.det_has_b`。
- 回归检查：文件源 `scene_close2.mp4` 与网络源各跑 ≥12s，确认 `det_err=0`、`bad_frames=0`、`inferred≈frames`、检出数正常。

---

## 五、本轮未提交改动文件（git status）

```
app/autotune.py
app/cloud_sync.py
app/det_backend.py
app/detector.py
app/edge_infer.py
app/fastdet.py
app/hardware.py
app/main.py
app/motion.py
app/native/fastdet.cpp
app/native/fastdet.h
app/native/rk_fast_det.cpp
app/relay.py
app/stream.py
app/tracker.py
start.sh
static/app.js
static/index.html
static/style.css
OPTIMIZATION.md（新增）
```

---

## 六、遗留问题与后续方向

1. **模型元数据已修正**：实际加载的是 `yolo26s_640_rk3568.rknn`（ONNX 元数据为 `Ultralytics YOLO26s`，输入 960×544）。已删除板端过期的云端 pin `models/det_input.json`（备份为 `models/det_input.json.bak-20261230`），`hardware.py` 路由表由 `yolo11n/640×384` 改为 `yolo26s/960×544` 并由 `route()/policy()` 按实际已加载模型动态覆盖；`cloud_sync.update_model_now` 增加网络异常保护，避免云端不可达时轮询线程退出。
2. **模型侧进一步优化**：已上线 head6 六输出纯 INT8（剥离 Detect Head 尾部解码，`run_ms 21.2~22.1 ms`，相对 float 参考 IoU≥0.7 精确率/召回 95.5%/98.8%），云端 artifact 108（sha `a4ba7365…`）与板端 pin 已同步；旧 hybrid 与 yolo26s 480×832 产物保留为备份/未激活。后续可继续用近景大车/难例样本微调 yolo26n；并建议把 head6 截断（`export_head6_onnx.py`）+ 纯 INT8 转换（`conv_head6_rknn.py`）内置进云端 `convert_worker`，避免重新转换时被覆盖回旧导出格式。
3. **显示时间对齐**：已改为「同步缓冲 150 ms（默认）+ 快照前后插值」，快照全部来自真实检测（age 0、插值 100%）；浏览器实测边缘位移中位 ~3.3 px、沿运动时间误差中位 ~20 ms。后续可考虑按运动目标细化光流采样或前端直接下发原始检测帧时间戳。
4. **自动校准**：已补 `fit_ms`（外推后画面贴合）并重新放开自动寻优；当前板端运行态 `kf_q_pos` 2500→2100 被采纳（代价 1.65→0.32，`fit 10.6ms`）、`push_extrap_sec` 0.10→0.12 被采纳，其余候选回滚。自动校准重启后默认启用，如需固定工作点需手动关闭。
