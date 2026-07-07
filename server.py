"""
Pipecat + FunASR 中文 STT Demo

WebSocket-based Chinese speech-to-text demo using:
- Pipecat framework
- Silero VAD for voice activity detection
- FunASR (SenseVoice) for speech recognition
- FastAPI WebSocket transport

Pipeline: transport.input() → user_aggregator(VAD) → stt → handler → transport.output()
"""

import asyncio
import base64
import json
import os
import time
from dataclasses import dataclass, field

from dotenv import load_dotenv
from loguru import logger
from typing_extensions import override

from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.frames.frames import (
    CancelFrame,
    EndFrame,
    Frame,
    InputAudioRawFrame,
    OutputTransportMessageFrame,
    StartFrame,
    TranscriptionFrame,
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
# FunASR expects raw PCM16 audio (not WAV-wrapped). The base class defaults
# to WAV-wrapping for cloud APIs, but FunASR is a local model that reads
# the raw buffer directly.
FunASRSTTService.wants_wav_segments = property(lambda self: False)
from pipecat.transports.base_transport import BaseTransport
from pipecat.transports.websocket.fastapi import (
    FastAPIWebsocketParams,
)
from pipecat.workers.runner import WorkerRunner

load_dotenv(override=True)

# ---------------------------------------------------------------------------
# Custom JSON Frame Serializer
# ---------------------------------------------------------------------------

class JsonFrameSerializer(FrameSerializer):
    """Simple JSON frame serializer.

    Protocol:
      Client → Server:  {"type":"audio", "data":"<base64 PCM16 16kHz mono>"}
      Server → Client:  {"type":"transcription", "text":"...", "language":"zh"}
                         {"type":"vad", "state":"started"|"stopped"}
    """

    def __init__(self):
        super().__init__()
        self._sample_rate = 16000

    async def serialize(self, frame: Frame) -> str | bytes | None:
        if isinstance(frame, OutputTransportMessageFrame):
            if isinstance(frame.message, dict) and "type" in frame.message:
                return json.dumps(frame.message, ensure_ascii=False)
        return None

    async def deserialize(self, data: str | bytes) -> Frame | None:
        text = data.decode("utf-8") if isinstance(data, bytes) else data
        try:
            msg = json.loads(text)
        except json.JSONDecodeError:
            logger.warning(f"Invalid JSON message: {text[:100]}")
            return None

        if msg.get("type") == "audio":
            try:
                audio_bytes = base64.b64decode(msg["data"])
                logger.debug(f"Audio chunk received: {len(audio_bytes)} bytes")
                return InputAudioRawFrame(
                    audio=audio_bytes,
                    sample_rate=self._sample_rate,
                    num_channels=1,
                )
            except Exception as e:
                logger.error(f"Failed to decode audio: {e}")
                return None
        else:
            logger.debug(f"Ignored message type: {msg.get('type')}")
        return None


# ---------------------------------------------------------------------------
# Transcription handler: logs STT results and sends them back to the client
# ---------------------------------------------------------------------------

class TranscriptionHandler(FrameProcessor):
    """Custom processor that logs transcriptions and forwards them to the client."""

    def __init__(self):
        super().__init__()
        self._start_time = time.time()
        self._counter = 0

    @override
    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        if isinstance(frame, TranscriptionFrame):
            text = frame.text.strip()
            if not text:
                return

            self._counter += 1
            elapsed = time.time() - self._start_time

            # 🎯 打印 STT 识别结果到日志
            logger.info("=" * 60)
            logger.info(f"[STT #{self._counter}] [{elapsed:7.2f}s] {text}")
            logger.info(f"[STT] Language: {frame.language}")
            logger.info("=" * 60)

            # 将识别结果通过 WebSocket 回传给客户端
            msg = {
                "type": "transcription",
                "text": text,
                "language": str(frame.language) if frame.language else "auto",
                "timestamp": time.time(),
            }
            await self.push_frame(OutputTransportMessageFrame(message=msg))
        elif isinstance(frame, (StartFrame, EndFrame, CancelFrame)):
            await self.push_frame(frame, direction)
        else:
            await self.push_frame(frame, direction)


# ---------------------------------------------------------------------------
# VAD event handler: forwards VAD state changes to the client
# ---------------------------------------------------------------------------

class VADNotificationHandler(FrameProcessor):
    """Forwards VAD state changes to the client for real-time feedback."""

    @override
    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        from pipecat.frames.frames import (
            VADUserStartedSpeakingFrame,
            VADUserStoppedSpeakingFrame,
        )

        if isinstance(frame, VADUserStartedSpeakingFrame):
            logger.debug("[VAD] User started speaking")
            msg = {"type": "vad", "state": "started"}
            await self.push_frame(OutputTransportMessageFrame(message=msg))
            await self.push_frame(frame, direction)
        elif isinstance(frame, VADUserStoppedSpeakingFrame):
            logger.debug("[VAD] User stopped speaking")
            msg = {"type": "vad", "state": "stopped"}
            await self.push_frame(OutputTransportMessageFrame(message=msg))
            await self.push_frame(frame, direction)
        else:
            await self.push_frame(frame, direction)


# ---------------------------------------------------------------------------
# Bot entry point
# ---------------------------------------------------------------------------

transport_params = {
    "websocket": lambda: FastAPIWebsocketParams(
        audio_in_enabled=True,
        audio_out_enabled=False,
        add_wav_header=False,
        serializer=JsonFrameSerializer(),
    ),
}


async def run_bot(transport: BaseTransport, runner_args: RunnerArguments):
    """Run the STT bot with the provided transport."""
    logger.info("╔════════════════════════════════════════════════╗")
    logger.info("║   Pipecat + FunASR 中文语音识别 Demo          ║")
    logger.info("╚════════════════════════════════════════════════╝")

    # STT Service: FunASR with Chinese
    stt = FunASRSTTService(
        settings=FunASRSTTService.Settings(
            language="zh",
            use_itn=True,
        ),
    )

    # Context & User Aggregator (for VAD + user turn management)
    context = LLMContext()
    context.add_message({"role": "system", "content": "STT demo - transcribe Chinese speech."})

    user_aggregator, assistant_aggregator = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(
            vad_analyzer=SileroVADAnalyzer(),
        ),
    )

    # Custom processors
    transcription_handler = TranscriptionHandler()
    vad_notifier = VADNotificationHandler()

    # Pipeline
    pipeline = Pipeline([
        transport.input(),       # WebSocket 音频输入
        user_aggregator,         # VAD + 用户话轮管理
        vad_notifier,            # VAD 状态通知客户端
        stt,                     # FunASR 中文语音识别
        transcription_handler,   # 日志 + 回传结果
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
        logger.info("✅ 客户端已连接 — 准备接收中文语音输入")

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(transport, client):
        logger.info("❌ 客户端已断开")
        await worker.cancel()

    runner = WorkerRunner(handle_sigint=runner_args.handle_sigint)
    await runner.add_workers(worker)
    await runner.run()


async def bot(runner_args: RunnerArguments):
    """Main bot entry point."""
    transport = await create_transport(runner_args, transport_params)
    await run_bot(transport, runner_args)


if __name__ == "__main__":
    from pipecat.runner.run import main
    main()
