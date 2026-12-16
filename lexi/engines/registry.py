"""Build engine instances from config. Construction is cheap (no model load);
the heavy load is deferred to each engine's first use (lazy _ensure)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Union

from ..config import EngineConfig
from .stt import WhisperStt
from .stt_remote import RemoteStt
from .tts import PiperTts
from .vad import WebrtcVad
from .wake import OpenWakeWord
from .wake_check import WakeCheck


@dataclass
class Engines:
    stt: Union[WhisperStt, RemoteStt]  # remote when stt_remote_url is set, else local
    tts: PiperTts
    vad: WebrtcVad
    wake: OpenWakeWord | None
    wake_check: WakeCheck | None = None  # needs the remote speech server


def build_engines(cfg: EngineConfig) -> Engines:
    stt = RemoteStt(cfg) if cfg.stt_remote_url else WhisperStt(cfg)
    wake_check = None
    if cfg.wake_enabled and cfg.wake_check_word and isinstance(stt, RemoteStt):
        wake_check = WakeCheck(stt, cfg.wake_check_word, cfg.sample_rate)
    return Engines(
        stt=stt,
        tts=PiperTts(cfg),
        vad=WebrtcVad(cfg),
        wake=OpenWakeWord(cfg) if cfg.wake_enabled else None,
        wake_check=wake_check,
    )
