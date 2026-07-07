# Pipecat + FunASR + ChatTTS 中文语音 Demo

基于 Pipecat 框架的全双工中文语音对话演示，支持 **语音识别 (STT)**、**语音合成 (TTS)**、**降噪 (RNNoise)**、**VAD** 和 **关键词打断**。

## ✨ 功能

| 功能 | 说明 |
|---|---|
| **STT (FunASR)** | SenseVoiceSmall 中文语音识别（本地模型） |
| **TTS (ChatTTS)** | ChatTTS 语音合成，音频通过 WebSocket 回传浏览器播放 |
| **VAD (Silero)** | 语音活动检测，精准检测说话起止 |
| **降噪** | HighPass 80Hz 高通滤波器（服务端） |
| **AEC (回声消除)** | 浏览器端 `echoCancellation: true` |
| **关键词打断** | 仅说「停下来」触发 TTS 打断 |

## 🏗 架构

```
浏览器麦克风 (AEC + 降采样)
    ↓ WebSocket (JSON)
服务器:
  ┌─ transport.input([RNNoiseFilter]) ──────── RNNoise 降噪
  ├─ user_aggregator(SileroVAD) ────────────── VAD 检测
  ├─ vad_notifier ──────────────────────────── VAD 状态 → 客户端
  ├─ FunASRSTTService ──────────────────────── 中文 STT
  ├─ KeywordBargeInStrategy ────────────────── "停下来"打断
  ├─ STTResponseHandler ────────────────────── 生成回答文本
  ├─ STTResponseHandler ────────────────── ChatTTS 合成 + 音频回传
  ├─ transport.output() ────────────────────── 音频回传浏览器
  └─ assistant_aggregator
    ↓ WebSocket (JSON + base64 PCM16)
浏览器播放 (Web Audio API)
```

## 🔧 环境准备

```bash
# 设置代理（国内环境）
export https_proxy=http://127.0.0.1:7897 http_proxy=http://127.0.0.1:7897 all_proxy=socks5://127.0.0.1:7897

# 安装 uv（如未安装）
curl -LsSf https://astral.sh/uv/install.sh | sh

# 同步依赖
uv sync --index-strategy unsafe-best-match
```

## 🚀 启动

```bash
# 启动服务端（日志输出到 server.log）
source .venv/bin/activate && LOGURU_LEVEL=INFO nohup python3 server.py > server.log 2>&1 &

# 打开客户端
open client/index.html
```

## 🎯 使用

1. 点击 **「连接」** 按钮
2. 允许麦克风权限
3. 对着麦克风说话
4. 浏览器会收到 ChatTTS 合成的语音回复
5. 说 **「停下来」** 打断 TTS 播放

## 📡 WebSocket 协议

**客户端 → 服务端:**

```json
{"type": "audio", "data": "<base64 PCM16 16kHz mono 音频块>"}
```

**服务端 → 客户端:**

| 消息类型 | 说明 |
|---|---|
| `{"type":"vad","state":"started"|"stopped"}` | VAD 状态变化 |
| `{"type":"transcription","text":"...","language":"zh"}` | STT 识别结果 |
| `{"type":"tts_text","text":"...","is_user":false}` | TTS 将要朗读的文本 |
| `{"type":"tts_audio","data":"<base64 PCM16>","sample_rate":16000}` | TTS 音频数据 |
| `{"type":"tts_state","state":"started"|"stopped"}` | TTS 播放状态 |
| `{"type":"interrupt","keyword":"停下来"}` | 关键词打断事件 |

## 📁 模型缓存

- FunASR (SenseVoiceSmall): `~/.cache/modelscope/hub/` (~800MB)
- ChatTTS: `asset/` 目录下（首次自动从 HuggingFace 下载）
- ChatTTS 缓存: `~/.cache/huggingface/hub/`

## ⚠️ ChatTTS 首次加载

ChatTTS 首次运行时需从 HuggingFace 下载模型文件（约 2GB），请确保网络畅通。
模型缓存后后续启动会更快。
