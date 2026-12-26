# 启动客户端（边缘端），并接入云端
# 可选环境变量：CLOUD_URL / CLOUD_TOKEN / CLOUD_DEVICE_ID / CLOUD_UPLOAD_WORKERS / CLOUD_AUTO_UPLOAD / CLOUD_AUTO_RELOAD / CLOUD_POLL_SEC
if (-not $env:CLOUD_URL) { $env:CLOUD_URL = "http://127.0.0.1:8100" }
python -u -m app.main
