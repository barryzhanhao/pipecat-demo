# Pipecat FunASR 中文 STT Demo

基于 Pipecat + WebSocket + FunASR 的中文语音识别演示。

## 环境准备

```bash
# 设置代理（如果使用）
export https_proxy=http://127.0.0.1:7897 http_proxy=http://127.0.0.1:7897 all_proxy=socks5://127.0.0.1:7897

# 安装 uv（如果尚未安装）
curl -LsSf https://astral.sh/uv/install.sh | sh

# 同步依赖（使用阿里云镜像）
uv sync --index aliyun
```

## 运行

```bash
# 启动服务器
uv run server.py
```

服务器启动后在 http://localhost:7860 提供服务。

## 客户端

用浏览器打开 `client/index.html`：

```bash
open client/index.html
```

点击 "Connect" 按钮，允许麦克风权限，开始说话即可看到中文识别结果。

## 工作原理

1. 客户端通过 POST /start 获取 WebSocket 连接信息
2. 建立 WebSocket 连接后，客户端发送麦克风音频
3. 服务端使用 Silero VAD 检测语音起止
4. FunASR (SenseVoiceSmall) 模型进行中文语音识别
5. 识别结果通过日志打印，并回传给客户端显示

## 依赖说明

- FunASR 模型首次运行时会自动下载（约 800MB）
- 模型文件缓存位置: `~/.cache/modelscope/hub/`
