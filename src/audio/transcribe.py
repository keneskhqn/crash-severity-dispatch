"""Speech to text with faster-whisper (CPU, int8)."""
from functools import lru_cache


@lru_cache(maxsize=1)
def _model(size: str = "small"):
    from faster_whisper import WhisperModel  # imported here so tests without audio stay fast

    return WhisperModel(size, device="cpu", compute_type="int8")


def transcribe(audio_path: str) -> str:
    """Return the English text of an audio file. The model is loaded once and cached."""
    segments, _info = _model().transcribe(audio_path, language="en", beam_size=5)
    return " ".join(seg.text.strip() for seg in segments).strip()
