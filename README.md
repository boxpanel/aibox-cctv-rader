# CCTV Radar

实时道路视频分析客户端：YOLO 车辆 / 车牌识别、雷达 ADC 信号面板、浏览器（手机）摄像头输入，支持 RK3568 / RK3588 等瑞芯微开发板边缘推理，并可从云端模型服务器自动拉取对应平台模型。

## ✨ 功能特性

- **视频输入源**：本地视频文件、RTSP / 网络视频流、YouTube 等网络链接、本机 / 手机浏览器摄像头
- **车辆与车牌识别**：YOLO 车辆检测、车牌定位（带 4 角点透视校正）、CRNN 车牌字符识别；桌面端 PyTorch，边缘端 RKNN / ONNX 自动切换
- **雷达 ADC 信号面板**：由雷达目标合成 77GHz FMCW ADC 信号（时域波形 / 距离谱 / 距离-多普勒 / 目标表）
- **边缘端自动适配**：自动判断操作系统、平台（RK3568/RK3588/x86_64…）、推理后端（RKNN / ONNXRuntime / PyTorch）与加速器（NPU/GPU/CPU）
- **RK3568/RK3588 硬件解码**：板端自动安装 `pyav-rkmpp`，视频 H.264/H.265/VP9 解码走 VPU（RKMPP）硬解，不可用或失败时自动回退 OpenCV 软解（`CCTV_HWDECODE=0` 可强制关闭）；网络视频高于 1080p 时自动选 VP9（如 YouTube 4K），原始码流透传浏览器 WebCodecs 解码
- **云端模型同步**：按设备平台向后端请求匹配的模型产物（`.rknn` / `.onnx` / `.pt`），校验 sha256 后热更新，失败自动回滚
- **Web 页面无登录**：不设置账号和密码，打开页面即可使用

## 🚀 一键安装（Linux，推荐）

要求：**Linux（Ubuntu/Debian 或 CentOS/RHEL）**，Python 3.10-3.12，root / sudo 权限。

```bash
curl -fsSL https://raw.githubusercontent.com/boxpanel/aibox-cctv-rader/main/install.sh | bash
```

该命令会自动完成：

1. 检测并安装 `git`，克隆 / 更新仓库到 `~/aibox-cctv-rader`（目录已存在时自动 `git pull`）
2. 安装系统依赖（apt / dnf：python3-venv、OpenCV 运行库、curl 等）
3. 创建项目 `venv` 并安装 Python 依赖
   - 桌面 / 服务器：`requirements.txt` 全部依赖
   - 瑞芯微开发板（RK3568/RK3588 等）：板端精简依赖 + `rknn-toolkit-lite2`（不安装 torch）
4. 交互设定 **Web 页面端口**（默认 `8443`，写入 `.cctv_port`；不设置登录账号和密码）
5. 交互设定 **云端模型服务器地址**（默认 `http://192.168.1.223`，写入 `.cctv_cloud`；输入 `off` 关闭云端同步）
6. 注册开机自启（systemd `cctv-radar.service`）与全局命令
7. 自动启动服务并轮询 `/api/status` 确认就绪

安装时也可以非交互指定端口和云端地址：

```bash
curl -fsSL https://raw.githubusercontent.com/boxpanel/aibox-cctv-rader/main/install.sh | bash -s -- --port=8443 --cloud=http://192.168.1.223
```

其他参数：`--no-sudo`（跳过系统依赖安装）、`--skip-rknn`（板端不安装 `rknn-toolkit-lite2`）。

### 访问页面

安装完成后会打印访问地址：

- **HTTPS 页面**：`https://<本机IP>:<端口>/`（默认 8443）
  - 手机调用摄像头请打开此地址
  - **配置了云端服务器（`CLOUD_URL` / `.cctv_cloud`）时**：设备启动会自动向云端 `/api/pki/sign` 申请由云端 Root CA 签发的证书（SAN 含本机局域网 IP、配置的公网 IP/域名）。手机/电脑访问前导入一次根证书（云端 `http://<云端服务器>/cert` 下载页，或设备 `http://<本机IP>:8001/rootCA.crt`），之后访问设备 HTTPS 不再提示证书警告；设备换 IP 会自动用同一 Root CA 重签，无需重新安装
  - 云端未配置或暂时不可达时回退为本地自签名证书，首次访问点「高级 → 继续前往」/「显示详细信息 → 访问此网站」
- **桌面 HTTP 兼容入口**：`http://localhost:8001/`（无需接受自签名证书，仅本机可访问）

> 说明：Web 页面端口以 HTTPS 监听（手机浏览器调用摄像头必须 HTTPS）；同时自动开启 HTTP 兼容入口（默认 8001，可用 `CCTV_HTTP_COMPAT_PORT` 修改）。
>
> 公网访问：如需通过公网 IP 访问设备，把公网 IP 写入 `CCTV_PUBLIC_IPS`（或仓库目录下 `.cctv_public_ips`，逗号/换行分隔），证书 SAN 会同时包含内网 IP 与公网 IP；用域名/DDNS 访问时把域名写入 `CCTV_CERT_HOSTS`（`.cctv_cert_hosts`），并确保云端配置了 `PKI_ALLOWED_DOMAINS` 白名单。设备当前证书信息可访问 `http://<本机IP>:8001/api/cert/info` 查看。

### 常用命令

```bash
cctv-radar              # 启动服务
cctv-radar-stop         # 停止服务
cctv-radar-uninstall    # 卸载（保留 models/、certs/、uploads/）
```

更换端口：修改仓库目录下的 `.cctv_port`（纯数字），然后重启：

```bash
cctv-radar-stop && cctv-radar
# 或使用 systemd
sudo systemctl restart cctv-radar
```

### 手动安装（已克隆仓库）

```bash
git clone https://github.com/boxpanel/aibox-cctv-rader.git ~/aibox-cctv-rader
cd ~/aibox-cctv-rader
bash install.sh
```

## 🪟 Windows 启动

```bat
start.bat
```

端口优先级：环境变量 `PORT` > 仓库目录下的 `.cctv_port` > 默认 `8443`。

## ⚙️ 环境变量

| 变量 | 说明 | 默认值 |
| --- | --- | --- |
| `PORT` | Web 页面端口 | `8443` |
| `CCTV_HTTPS_PORT` | HTTPS 监听端口（与 `PORT` 一致时主监听为 HTTPS） | 同 `PORT` |
| `CCTV_HTTP_COMPAT_PORT` | 桌面 HTTP 兼容入口端口，`0` 关闭 | `8001` |
| `CLOUD_URL` | 云端模型服务器地址（优先级：环境变量 > `.cctv_cloud` > 默认值），留空关闭云端同步 | 安装时写入 `http://192.168.1.223` |
| `CLOUD_TOKEN` | 云端写接口令牌（与服务器一致时携带） | 空 |
| `CLOUD_DEVICE_ID` | 设备唯一标识 | 主机名 |
| `CCTV_PUBLIC_IPS` | 额外写入 HTTPS 证书 SAN 的公网 IP（逗号分隔；也可写入 `.cctv_public_ips`） | 空 |
| `CCTV_CERT_HOSTS` | 额外写入 HTTPS 证书 SAN 的域名（需在云端 `PKI_ALLOWED_DOMAINS` 内；也可写入 `.cctv_cert_hosts`） | 空 |
| `CCTV_CERT_DAYS` | 云端不可用时本地自签证书有效期（天） | `365` |
| `PLATE_COUNTRY` | 车牌规则国家代码 | `CN` |
| `CCTV_BACKEND` | 强制推理后端：`rknn` / `ort` / `torch` | 自动判断 |
| `CCTV_DET_BACKEND` / `CCTV_PLATE_BACKEND` | 分别指定检测 / 车牌推理后端 | 自动判断 |
| `CCTV_PLATFORM` | 强制平台名（如 `rk3568`、`x86_64`） | 自动识别 |
| `CCTV_HWDECODE` | 设为 `0` 强制关闭 RKMPP 硬件解码，回退 CPU 软解 | `1`（自动） |
| `CCTV_HW_OWNED` | 设为 `0` 让 RKMPP 硬解帧每帧自动下载到系统内存（排查用；默认留设备内存按需下载） | `1` |
| `CCTV_RKNN_QUANT` | RKNN 模型请求的量化精度（服务端 `int8` 输出层修好后可设 `int8` 提速约 2 倍） | `fp16` |

## 📦 模型文件说明

模型权重体积较大，未随仓库分发，请按运行环境准备：

- **桌面端（PyTorch 后端）**：将权重放入仓库目录
  - `yolo26s.pt`（车辆主检测）
  - `models/yolo26s-plate-detect.pt`（车牌检测，带 4 角点）
  - `models/plate_detect.pt`（旧版车牌检测兜底）
  - `models/plate_rec_color.pth`（CRNN 车牌字符识别）
  - `models/twinlitenet.onnx`（车道线）、`models/realesr_general_x4v3.onnx`（超分，可选）
- **瑞芯微开发板（RKNN / ONNX 后端）**：`models/rknn/` 下放置 `.rknn` / `.onnx` 及对应 `.meta.json`
  - `yolo26s_640_rk3568.rknn`、`plate_pose_640_rk3568.rknn`、`plate_rec_rk3568.rknn`
  - 配置 `CLOUD_URL` / `.cctv_cloud` 后，客户端启动会自动按平台 / 格式向后端请求并拉取匹配模型（校验 sha256，热加载失败自动回滚）：
    - 启动约 10 秒后全量检查一次；本地缺模型文件时每 60 秒重试，云端出现匹配产物即自动下载
    - 之后每 5 分钟只检查 sha 点亮「升级」图标，每 1 小时自动下载并热更新
    - 服务器需先登记激活源模型，并生成对应平台产物（`model_artifacts`），否则 `/api/label/models/latest` 返回 `{"model": null}`，客户端无可拉取内容
- **模型转换脚本**：`tools/rknn/`
  - `export_rk3568.py` 导出 ONNX 与 `.meta.json`
  - `make_calib.py` 生成 INT8 校准集
  - `convert_rk3568.py` 在 Linux 上使用 `rknn-toolkit2` 转换为 RK3568 `.rknn`

## 📁 目录结构

```
.
├── app/                    # FastAPI 后端
│   ├── main.py             # 服务入口、端口 / HTTPS / API / WebSocket
│   ├── detector.py         # 车辆检测（PyTorch / ONNX / RKNN）
│   ├── plate.py            # 车牌检测与 CRNN 识别（含 RKNN / ONNX 分支）
│   ├── edge_infer.py       # 平台 / 后端自动判断与 ONNX 推理
│   ├── rknn_backend.py     # RKNNLite 封装（RK3568 单核 NPU）
│   ├── cloud_sync.py       # 云端模型拉取、校验、热更新与设备上报
│   ├── camera_src.py       # 浏览器 / 手机摄像头帧缓冲输入
│   ├── radar.py            # 雷达数据源（串口 / 模拟）
│   ├── radar_adc.py        # FMCW ADC 信号合成
│   └── ...                 # pipeline / tracker / lane3d / relay / depth3d 等
├── static/                 # 前端页面（原生 JS，无框架）
├── tools/
│   ├── rknn/               # RK3568 模型导出 / 校准 / 转换脚本
│   └── mediamtx/           # MediaMTX 配置（可执行文件需自行放入）
├── install.sh              # 一键安装（支持 curl | bash 自引导）
├── start.sh / stop.sh / uninstall.sh
├── start.bat               # Windows 启动脚本
└── requirements.txt
```

## 📄 说明

- 车牌识别模型来源：<https://github.com/we0091234/yolo26-plate>（上游未附独立 License，父仓库为 GPL-3.0 系列；内部使用无碍，对外分发前请先确认授权）
