@echo off
chcp 65001 >nul
cd /d "%~dp0"
rem Web 页面端口：优先使用环境变量 PORT，其次读取安装时写入的 .cctv_port，默认 8443（HTTPS）
if not defined PORT if exist ".cctv_port" set /p PORT=<.cctv_port
if not defined PORT set PORT=8443
rem 云端地址：优先使用环境变量 CLOUD_URL，其次读取安装时写入的 .cctv_cloud
if not defined CLOUD_URL if exist ".cctv_cloud" set /p CLOUD_URL=<.cctv_cloud
if not defined CLOUD_URL set CLOUD_URL=http://127.0.0.1:8100
rem 车牌规则国家：云端按国家隔离样本与训练，必须与本地车牌规则一致
if not defined PLATE_COUNTRY set PLATE_COUNTRY=CN
rem 设备标识：多台客户端共用一个云端时务必改成唯一名称，否则样本会混在同一设备下
if not defined CLOUD_DEVICE_ID set CLOUD_DEVICE_ID=%COMPUTERNAME%
echo 正在启动 CCTV Radar ... Web 端口：%PORT% 云端：%CLOUD_URL% 国家：%PLATE_COUNTRY% 设备：%CLOUD_DEVICE_ID%
python -m app.main
pause
