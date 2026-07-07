"""
Pipecat + FunASR + ChatTTS 增强版 Demo

功能：
- FunASR 中文语音识别 (STT)
- ChatTTS 中文语音合成 (TTS) → 音频回传浏览器播放
- Silero VAD 语音活动检测
- RNNoise 降噪/噪声抑制
- 关键词"停下来"打断 TTS
- 回声消除 (AEC) 由浏览器端处理
"""

import asyncio
import base64
import json
import time
from collections.abc import AsyncGenerator
from typing import override

import numpy as np

from dotenv import load_dotenv
from loguru import logger

from pipecat.audio.filters.rnnoise_filter import RNNoiseFilter
from pipecat.audio.utils import create_stream_resampler
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.frames.frames import (
    CancelFrame,
    EndFrame,
    Frame,
    InputAudioRawFrame,
    InterruptionFrame,
    OutputTransportMessageFrame,
    OutputTransportMessageUrgentFrame,
    StartFrame,
    TranscriptionFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.runner.types import RunnerArguments
from pipecat.runner.utils import create_transport
from pipecat.serializers.base_serializer import FrameSerializer
from pipecat.services.funasr.stt import FunASRSTTService
from pipecat.transports.base_transport import BaseTransport
from pipecat.transports.websocket.fastapi import FastAPIWebsocketParams
from pipecat.workers.runner import WorkerRunner

load_dotenv(override=True)

# Fix: FunASR expects raw PCM16 (not WAV-wrapped)
FunASRSTTService.wants_wav_segments = property(lambda self: False)

# ===================================================================
# 预加载 FunASR 模型（全局共享，避免每次连接重新加载）
# ===================================================================
_funasr_model_name = "iic/speech_paraformer-large-vad-punc_asr_nat-zh-cn-16k-common-vocab8404-pytorch"
_funasr_shared_model = None

async def preload_funasr_model():
    """服务器启动时预加载 FunASR 模型。"""
    global _funasr_shared_model
    from funasr import AutoModel
    logger.info("正在预加载 FunASR 模型 (Paraformer-Large 901MB)...")
    _funasr_shared_model = await asyncio.to_thread(
        lambda: AutoModel(
            model=_funasr_model_name, device='cpu', disable_update=True,
            model_revision='v2.0.4',
        )
    )
    logger.info("FunASR 模型预加载完成")

# ===================================================================
# pyrnnoise x86_64 兼容：加载模型文件代替内置默认模型
# ===================================================================
import pyrnnoise.rnnoise as _pr
import ctypes

_model_path = b"/tmp/rnnoise/models/rnnoise10Ga_12.pth"
_orig_create_fn = _pr.create

def _patched_create_fn():
    lib = _pr.lib
    model = lib.rnnoise_model_from_filename(_model_path)
    if not model:
        raise RuntimeError("Failed to load RNNoise model")
    state = lib.rnnoise_create(model)
    if not state:
        raise RuntimeError("Failed to create RNNoise state")
    return state

_pr.create = _patched_create_fn

# ===================================================================
# FunASRSTTService 复用预加载模型
# ===================================================================
import pipecat.services.funasr.stt as _stt_mod
_stt_original_auto = _stt_mod.AutoModel

def _stt_auto_model(*args, **kwargs):
    if _funasr_shared_model is not None:
        return _funasr_shared_model
    return _stt_original_auto(*args, **kwargs)

_stt_mod.AutoModel = _stt_auto_model

# ===================================================================
# 在模块加载时启动后台预加载（首次连接不被阻塞）
# ===================================================================
def _background_preload():
    """在后台线程中预加载 FunASR 模型。"""
    import asyncio
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        loop.run_until_complete(preload_funasr_model())
    finally:
        loop.close()

import threading
threading.Thread(target=_background_preload, daemon=True).start()

# ===================================================================
# Custom JSON Frame Serializer (音频 + 消息)
# ===================================================================

class JsonFrameSerializer(FrameSerializer):
    """WebSocket JSON 帧序列化器。

    协议：
      Client → Server:
        {"type":"audio", "data":"<base64 PCM16 16kHz mono>"}

      Server → Client:
        {"type":"vad", "state":"started"|"stopped"}
        {"type":"transcription", "text":"...", "language":"zh"}
        {"type":"tts_start"}
        {"type":"tts_audio", "data":"<base64 PCM16 16kHz mono>"}
        {"type":"tts_end"}
        {"type":"tts_text", "text":"...", "is_user":true|false}
    """

    def __init__(self):
        super().__init__()
        self._sample_rate = 16000

    @override
    async def serialize(self, frame: Frame) -> str | bytes | None:
        # 消息帧（包括常规和紧急）
        if isinstance(frame, (OutputTransportMessageFrame, OutputTransportMessageUrgentFrame)):
            if isinstance(frame.message, dict) and "type" in frame.message:
                payload = json.dumps(frame.message, ensure_ascii=False)
                if frame.message.get("type") == "tts_audio" and not hasattr(self, '_logged_ser'):
                    sr = frame.message.get("sample_rate", "?")
                    logger.info(f"[采样率] 服务器→客户端: {sr}Hz, {len(payload)}字节")
                    self._logged_ser = True
                return payload

        return None

    @override
    async def deserialize(self, data: str | bytes) -> Frame | None:
        text = data.decode("utf-8") if isinstance(data, bytes) else data
        try:
            msg = json.loads(text)
        except json.JSONDecodeError:
            return None

        if msg.get("type") == "audio":
            try:
                audio_bytes = base64.b64decode(msg["data"])
                if not hasattr(self, '_logged_client_audio'):
                    logger.info(f"[链路] 客户端→服务器: {self._sample_rate}Hz, {len(audio_bytes)}字节/块")
                    self._logged_client_audio = True
                return InputAudioRawFrame(
                    audio=audio_bytes,
                    sample_rate=self._sample_rate,
                    num_channels=1,
                )
            except Exception as e:
                logger.error(f"音频解码失败: {e}")
                return None
        return None


# ===================================================================
# Custom ChatTTS Service
# ===================================================================


# ===================================================================
# 关键词打断策略
# ===================================================================

class KeywordBargeInStrategy(FrameProcessor):
    """检测关键词"停下来"，触发 TTS 打断。

    流程：
    1. 监听 TranscriptionFrame
    2. 如果文本包含"停下来"且机器人正在说话
    3. 推送 UserStartedSpeakingFrame → 触发 InterruptionFrame → TTS 停止
    """

    def __init__(self):
        super().__init__()
        self._bot_speaking = False
        self._keywords = ["停下来", "停一下", "别说了", "停止"]

    @override
    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        if isinstance(frame, TTSStartedFrame):
            self._bot_speaking = True
            await self.push_frame(OutputTransportMessageFrame(message={
                "type": "tts_state", "state": "started"
            }))
            await self.push_frame(frame, direction)
            return

        if isinstance(frame, TTSStoppedFrame):
            self._bot_speaking = False
            await self.push_frame(OutputTransportMessageFrame(message={
                "type": "tts_state", "state": "stopped"
            }))
            await self.push_frame(frame, direction)
            return

        if isinstance(frame, InterruptionFrame):
            self._bot_speaking = False
            await self.push_frame(frame, direction)
            return

        if isinstance(frame, TranscriptionFrame):
            text = frame.text.strip()
            if text and self._bot_speaking:
                for kw in self._keywords:
                    if kw in text:
                        logger.info(f"[打断] 检测到关键词 '{kw}'，打断 TTS！")
                        await self.push_frame(UserStartedSpeakingFrame())
                        # 也通知客户端
                        await self.push_frame(OutputTransportMessageFrame(message={
                            "type": "interrupt", "keyword": kw
                        }))
                        break
            await self.push_frame(frame, direction)
            return

        await self.push_frame(frame, direction)


# ===================================================================
# STT → TTS 响应处理器
# ===================================================================

class STTResponseHandler(FrameProcessor):
    """接收 STT 结果，直接运行 ChatTTS 并发送音频给客户端。

    注意：此实现绕过 TTSService 管道，直接调用 ChatTTS 并将音频
    以 OutputTransportMessageFrame 推送给客户端。
    """

    # 所有实例共享同一个 ChatTTS 模型
    _shared_chat = None

    def __init__(self):
        super().__init__()
        self._start_time = time.time()
        self._counter = 0
        self._last_text = ""
        self._resampler = create_stream_resampler()

    async def _ensure_chattts(self):
        if STTResponseHandler._shared_chat is not None:
            return
        # 首次加载（每个进程生命周期只执行一次）
        logger.info("正在加载 ChatTTS 模型...")
        loop = asyncio.get_running_loop()
        def _load():
            import ChatTTS
            chat = ChatTTS.Chat()
            chat.load(compile=False, source="huggingface")
            return chat
        STTResponseHandler._shared_chat = await loop.run_in_executor(None, _load)
        logger.info("ChatTTS 模型加载完成")

    async def _synthesize_and_send(self, text: str):
        """合成 TTS 音频并通过 push_frame 发送给客户端。"""
        await self._ensure_chattts()
        chat = STTResponseHandler._shared_chat
        logger.info(f"[TTS] 合成: {text}")
        try:
            wavs = await asyncio.to_thread(
                chat.infer, [text], use_decoder=True
            )
            audio = wavs[0]
            if audio.ndim > 1:
                audio = audio.squeeze()
            audio_int16 = np.clip(audio * 32767, -32768, 32767).astype(np.int16)
            audio_resampled = await self._resampler.resample(
                audio_int16.tobytes(), 24000, 16000
            )
            logger.info(f"[采样率] ChatTTS原生: 24000Hz → 服务器降采样: 16000Hz, 输出{len(audio_resampled)}字节")
            encoded = base64.b64encode(audio_resampled).decode()
            msg_frame = OutputTransportMessageUrgentFrame(message={
                "type": "tts_audio",
                "data": encoded,
                "sample_rate": 16000,
            })
            logger.info(f"[TTS] 正在推送 tts_audio 帧 ({len(encoded)} base64 chars)...")
            await self.push_frame(msg_frame)
            logger.info(f"[TTS] tts_audio 推送完成")
            await self.push_frame(OutputTransportMessageFrame(message={
                "type": "tts_state", "state": "stopped",
            }))
        except Exception as e:
            logger.error(f"ChatTTS 合成失败: {e}")
            import traceback
            traceback.print_exc()

    @override
    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        if isinstance(frame, TranscriptionFrame):
            text = frame.text.strip()
            if not text or text == self._last_text:
                await self.push_frame(frame, direction)
                return
            self._last_text = text
            self._counter += 1
            elapsed = time.time() - self._start_time

            # 日志打印 STT 结果 + 采样率
            logger.info("=" * 60)
            logger.info(f"[采样率] FunASR STT 输入: 16000Hz (Pipecat STT 默认)")
            logger.info(f"[STT #{self._counter}] [{elapsed:7.2f}s] {text}")
            logger.info(f"[STT] Language: {frame.language}")
            logger.info("=" * 60)

            # 推送识别文本到客户端
            await self.push_frame(OutputTransportMessageFrame(message={
                "type": "transcription",
                "text": text,
                "language": str(frame.language) if frame.language else "auto",
                "timestamp": time.time(),
            }))

            # 生成并发送 TTS 音频
            reply = f"你说的是：{text}。"
            await self.push_frame(OutputTransportMessageFrame(message={
                "type": "tts_text", "text": reply, "is_user": False,
            }))
            await self.push_frame(OutputTransportMessageFrame(message={
                "type": "tts_state", "state": "started",
            }))
            # 非阻塞方式合成 TTS（不阻塞管道帧处理）
            asyncio.create_task(self._synthesize_and_send(reply))

        elif isinstance(frame, (StartFrame, EndFrame, CancelFrame)):
            await self.push_frame(frame, direction)
        else:
            await self.push_frame(frame, direction)


# ===================================================================
# VAD 通知处理器
# ===================================================================

class VADNotificationHandler(FrameProcessor):
    """将 VAD 状态变化通知客户端。"""

    @override
    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        if isinstance(frame, type(frame)):
            pass

        from pipecat.frames.frames import (
            VADUserStartedSpeakingFrame,
            VADUserStoppedSpeakingFrame,
        )

        if isinstance(frame, VADUserStartedSpeakingFrame):
            logger.debug("[VAD] 用户开始说话")
            await self.push_frame(OutputTransportMessageFrame(message={
                "type": "vad", "state": "started"
            }))
            await self.push_frame(frame, direction)
        elif isinstance(frame, VADUserStoppedSpeakingFrame):
            logger.debug("[VAD] 用户停止说话")
            await self.push_frame(OutputTransportMessageFrame(message={
                "type": "vad", "state": "stopped"
            }))
            await self.push_frame(frame, direction)
        else:
            await self.push_frame(frame, direction)


# ===================================================================
# 轻量降噪滤波器（替代有兼容问题的 RNNoise）
# ===================================================================
import scipy.signal as _signal

transport_params = {
    "websocket": lambda: FastAPIWebsocketParams(
        audio_in_enabled=True,
        audio_out_enabled=True,
        add_wav_header=False,
        serializer=JsonFrameSerializer(),
        audio_in_filter=RNNoiseFilter(resampler_quality="VHQ"),  # RNNoise 降噪（高质量重采样）
    ),
}


async def run_bot(transport: BaseTransport, runner_args: RunnerArguments):
    logger.info("╔════════════════════════════════════════════════╗")
    logger.info("║   Pipecat + FunASR + ChatTTS 增强版 Demo    ║")
    logger.info("║   ✅ STT (FunASR SenseVoice)                  ║")
    logger.info("║   ✅ TTS (ChatTTS) → 浏览器播放                ║")
    logger.info("║   ✅ VAD (Silero)                             ║")
    logger.info("║   ✅ 降噪 (RNNoise VHQ)                      ║")
    logger.info("║   ✅ AEC (浏览器端)                           ║")
    logger.info('║   ✅ 关键词打断 ("停下来"打断 TTS)               ║')
    logger.info("╚════════════════════════════════════════════════╝")

    # ---- STT (Paraformer 中文大模型，更高准确率 + 标点) ----
    stt = FunASRSTTService(
        settings=FunASRSTTService.Settings(
            model=_funasr_model_name,
            language="zh",
            use_itn=True,
        ),
    )

    # ---- VAD ----
    vad_analyzer = SileroVADAnalyzer(
        params=VADParams(
            confidence=0.75,
            start_secs=0.2,
            stop_secs=0.5,
            min_volume=0.65,
        ),
    )

    # ---- Context & Aggregator ----
    context = LLMContext()
    context.add_message({
        "role": "system",
        "content": "你是一个语音助手。请用中文简短回答。",
    })

    user_aggregator, assistant_aggregator = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(
            vad_analyzer=vad_analyzer,
        ),
    )

    # ---- Custom Services ----
    stt_handler = STTResponseHandler()
    barge_in = KeywordBargeInStrategy()
    vad_notifier = VADNotificationHandler()


    # 预加载 ChatTTS 模型
    logger.info("正在预加载 ChatTTS 模型...")
    await stt_handler._ensure_chattts()
    logger.info("ChatTTS 预加载完成")

    # ---- Pipeline ----
    pipeline = Pipeline([
        transport.input(),       # WebSocket 输入 + RNNoise 降噪
        user_aggregator,         # VAD + 话轮管理
        vad_notifier,            # VAD 状态 → 客户端
        stt,                     # FunASR 中文 STT
        barge_in,                # 关键词打断检测
        stt_handler,             # STT处理 + ChatTTS合成 + 音频回传
        transport.output(),      # WebSocket 输出
        assistant_aggregator,    # 上下文管理
    ])

    worker = PipelineWorker(
        pipeline,
        params=PipelineParams(
            enable_metrics=True,
            enable_usage_metrics=True,
        ),
        idle_timeout_secs=runner_args.pipeline_idle_timeout_secs,
    )

    @transport.event_handler("on_client_connected")
    async def on_client_connected(transport, client):
        logger.info("✅ 客户端已连接 — 准备接收语音输入")
        await worker.queue_frame(OutputTransportMessageFrame(message={
            "type": "tts_text", "text": "你好，我是语音助手。请对我说话。",
        }))
        await worker.queue_frame(OutputTransportMessageFrame(message={
            "type": "tts_state", "state": "started",
        }))
        # 后台任务：合成欢迎 TTS
        asyncio.create_task(stt_handler._synthesize_and_send(
            "你好，我是语音助手。请对我说话。"
        ))

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(transport, client):
        logger.info("❌ 客户端已断开")
        await worker.cancel()

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(transport, client):
        logger.info("❌ 客户端已断开")
        await worker.cancel()

    runner = WorkerRunner(handle_sigint=runner_args.handle_sigint)
    await runner.add_workers(worker)
    await runner.run()


async def bot(runner_args: RunnerArguments):
    transport = await create_transport(runner_args, transport_params)
    await run_bot(transport, runner_args)


if __name__ == "__main__":
    from pipecat.runner.run import main
    main()
