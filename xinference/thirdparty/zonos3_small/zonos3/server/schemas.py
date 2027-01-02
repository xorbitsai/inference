"""Request models. Field names follow the OpenAI API and the two reference servers (sglang-omni
``serve/protocol.py`` ``CreateSpeechRequest``, vLLM-Omni ``protocol/audio.py`` ``OpenAICreateSpeechRequest`` /
``StreamingSpeechSessionConfig``). Fields this model cannot honour are not declared; unknown fields are ignored."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, field_validator, model_validator

from .. import textnorm

AudioFormat = Literal["mp3", "opus", "aac", "flac", "wav", "pcm"]
SampleRate = Annotated[int, Field(ge=8000, le=48000)]
SAMPLING_FIELDS = ("temperature", "top_k", "top_p", "repetition_penalty", "seed")
MAX_SPEECH_INPUT_CHARS = 4096
MAX_REFERENCES = 16
MAX_HISTORY = 16


class _Model(BaseModel):
    model_config = ConfigDict(extra="ignore", populate_by_name=True)


class SamplingFields(_Model):
    temperature: float | None = Field(None, ge=0.0, le=5.0)
    top_p: float | None = Field(None, gt=0.0, le=1.0)
    top_k: int | None = Field(None, ge=0)
    repetition_penalty: float | None = Field(None, gt=0.0, le=10.0)
    seed: int | None = Field(None, ge=0, lt=2**63)
    max_new_tokens: int | None = Field(None, ge=1)

    def sampling(self, **defaults: Any) -> dict[str, Any] | None:
        """The sampling fields the client set, over ``defaults``; ``None`` when neither sets any."""
        out = dict(defaults)
        out.update({k: getattr(self, k) for k in SAMPLING_FIELDS if getattr(self, k) is not None})
        return out or None


class SpeechReference(_Model):
    """One reference speaker: inline audio (base64 or ``data:`` URL) or a registered voice name."""

    audio: str | None = Field(None, validation_alias=AliasChoices("audio", "ref_audio", "data"))
    voice: str | None = None
    text: str | None = Field(None, validation_alias=AliasChoices("text", "ref_text"))

    @model_validator(mode="after")
    def _one_source(self):
        if (self.audio is None) == (self.voice is None):
            raise ValueError("each reference needs exactly one of 'audio' or 'voice'")
        return self


class HistoryItem(_Model):
    """One earlier dialogue turn: its text, its 1-based speaker index and optionally its audio (base64 or ``data:``
    URL)."""

    text: str = Field(min_length=1, max_length=MAX_SPEECH_INPUT_CHARS)
    speaker: int = Field(1, ge=1, le=16)
    audio: str | None = None


class _VoiceFields(_Model):
    voice: str = Field("default", validation_alias=AliasChoices("voice", "speaker"))
    instructions: str | None = Field(None, max_length=MAX_SPEECH_INPUT_CHARS)
    ref_audio: str | None = None
    ref_text: str | None = None
    references: list[SpeechReference] | None = Field(None, max_length=MAX_REFERENCES)

    @field_validator("voice", mode="before")
    @classmethod
    def _voice_id(cls, v):
        # OpenAI clients may send {"id": "<name>"}.
        return v.get("id") if isinstance(v, dict) else v


class _LanguageField(_Model):
    """Language of the input text; when set, the text is normalized to its spoken form before synthesis."""

    language: str | None = Field(None, max_length=64)

    @field_validator("language")
    @classmethod
    def _language(cls, v):
        textnorm.language_code(v)               # ValueError for an unsupported language
        return v


GuidanceScale = Annotated[float, Field(ge=1.0, le=5.0)]


class _GuidanceFields(_Model):
    """Classifier-free guidance scales of a speech request (1: off): toward its voices, its instructions and the
    expressive bracket tags of its text. Each one above 1 runs the request a second time without that condition."""

    reference_cfg: GuidanceScale | None = None
    instruction_cfg: GuidanceScale | None = None
    tag_cfg: GuidanceScale | None = None

    def guidance(self) -> dict[str, float]:
        """The scales the client explicitly set (including 1.0 to override engine defaults off)."""
        return {k: v for k in ("reference_cfg", "instruction_cfg", "tag_cfg") if (v := getattr(self, k)) is not None}


class SpeechRequest(SamplingFields, _VoiceFields, _LanguageField, _GuidanceFields):
    model: str | None = None
    input: str = Field(min_length=1, max_length=MAX_SPEECH_INPUT_CHARS)
    response_format: AudioFormat = "mp3"
    speed: float = 1.0
    stream: bool = True
    stream_format: Literal["audio", "sse"] = "audio"
    sample_rate: SampleRate | None = None
    pauses: bool = True
    history: list[HistoryItem] | None = Field(None, max_length=MAX_HISTORY)

    @field_validator("speed")
    @classmethod
    def _speed(cls, v: float) -> float:
        if v != 1.0:
            raise ValueError("speed must be 1.0 (speed control is not supported)")
        return v


class AudioGenerationRequest(SamplingFields):
    model: str | None = None
    prompt: str = Field(max_length=MAX_SPEECH_INPUT_CHARS)
    response_format: AudioFormat = "mp3"
    stream: bool = True
    stream_format: Literal["audio", "sse"] = "audio"
    sample_rate: SampleRate | None = None
    max_seconds: float | None = Field(None, gt=0.0, le=600.0)


class ContinuationForm(SamplingFields):
    model: str | None = None
    response_format: AudioFormat = "mp3"
    stream: bool = True
    stream_format: Literal["audio", "sse"] = "audio"
    sample_rate: SampleRate | None = None
    max_seconds: float | None = Field(None, gt=0.0, le=600.0)


class TranscriptionForm(SamplingFields):
    model: str | None = None
    prompt: str | None = None
    response_format: Literal["json", "text"] = "json"
    stream: bool = False
    speaker_labels: bool = False
    instructions: str | None = None
    pauses: bool = False


class TranslationForm(SamplingFields):
    model: str | None = None
    language: str = Field("English", min_length=1, max_length=64)
    response_format: Literal["json", "text"] = "json"


class VoiceForm(_Model):
    name: str = Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")
    consent: str = Field(min_length=1)
    ref_text: str | None = None


class TextPart(_Model):
    type: Literal["text"]
    text: str


class InputAudio(_Model):
    data: str
    format: str | None = None


class InputAudioPart(_Model):
    type: Literal["input_audio"]
    input_audio: InputAudio


ContentPart = Annotated[TextPart | InputAudioPart, Field(discriminator="type")]


class ChatMessage(_Model):
    role: Literal["system", "developer", "user", "assistant"]
    content: str | list[ContentPart]


class StreamOptions(_Model):
    include_usage: bool = False


class ChatCompletionRequest(SamplingFields):
    model: str | None = None
    messages: list[ChatMessage] = Field(min_length=1)
    max_tokens: int | None = Field(None, ge=1)
    max_completion_tokens: int | None = Field(None, ge=1)
    stream: bool = False
    stream_options: StreamOptions | None = None
    task: Literal["chat", "caption"] = "chat"
    modalities: list[str] | None = None
    logprobs: bool = False
    top_logprobs: int | None = Field(None, ge=0, le=100)

    @model_validator(mode="after")
    def _logprobs(self):
        if self.top_logprobs is not None and not self.logprobs:
            raise ValueError("top_logprobs needs logprobs: true")
        return self


class CompletionRequest(SamplingFields):
    model: str | None = None
    prompt: str | list[str]
    max_tokens: int | None = Field(None, ge=1)
    stream: bool = False
    stream_options: StreamOptions | None = None

    @field_validator("prompt")
    @classmethod
    def _one_prompt(cls, v):
        if isinstance(v, list):
            if len(v) != 1:
                raise ValueError("exactly one prompt is supported")
            return v[0]
        return v


class SessionConfig(SamplingFields, _VoiceFields, _LanguageField, _GuidanceFields):
    """``session.config`` of ``WS /v1/audio/speech/stream`` (fields may also sit under a ``session`` key)."""

    type: Literal["session.config"] = "session.config"
    response_format: AudioFormat = "pcm"
    sample_rate: SampleRate | None = None
    max_seconds: float | None = Field(None, gt=0.0, le=600.0)
    pauses: bool = True
    lookahead: int = Field(1, ge=0, le=3)   # words previewed after each chunk of text (⟨ahead⟩)


class TranscriptionSessionConfig(SamplingFields):
    """``session.config`` of ``WS /v1/audio/transcriptions/stream`` (fields may also sit under a ``session`` key)."""

    type: Literal["session.config"] = "session.config"
    sample_rate: SampleRate = 16000          # of the PCM the client sends (signed 16-bit little-endian, mono)
    chunk_seconds: float = Field(2.0, ge=0.5, le=10.0)   # audio given to the model at a time (trained: 0.5-3 s)
    instructions: str | None = Field(None, max_length=MAX_SPEECH_INPUT_CHARS)
    max_seconds: float | None = Field(None, gt=0.0, le=300.0)
