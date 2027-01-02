"""Zonos3-Small inference engine: speech synthesis and cloning, transcription and translation, spoken and audio
chat, sound generation, raw audio and text continuation on NVIDIA Hopper.

    from zonos3 import Engine
    engine = Engine.load("/path/to/artifact")
    pcm = engine.speak("Hello there.").audio()
"""

from __future__ import annotations

_EXPORTS = {
    "Engine": "engine", "Voice": "engine", "Turn": "engine", "FedStream": "engine", "AudioFedStream": "engine",
    "Stream": "stream", "Audio": "stream", "Text": "stream", "Logprob": "stream", "Done": "stream",
    "EngineError": "stream", "PromptTooLong": "stream", "Overloaded": "stream", "InvalidAudio": "stream",
    "Sampling": "sampling", "ModelConfig": "config",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str):
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module 'zonos3' has no attribute {name!r}")
    import importlib

    return getattr(importlib.import_module(f".{module}", __name__), name)
