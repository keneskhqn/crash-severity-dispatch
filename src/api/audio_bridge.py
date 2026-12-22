"""Connection to the audio part (Role 2, src/audio/): speech-to-text and fact extraction."""
import logging
import os
from importlib.util import find_spec

from src.audio.extract import extract_facts as _extract_facts

log = logging.getLogger("uvicorn.error")


class AudioNotReady(RuntimeError):
    """Speech-to-text cannot run here: the faster-whisper package is not installed."""


def speech_to_text_installed() -> bool:
    return find_spec("faster_whisper") is not None


def status() -> dict:
    return {"fact_extraction": "ready",
            "speech_to_text": "ready" if speech_to_text_installed() else "not_available"}


def extract_facts(transcript: str) -> dict:
    return _extract_facts(transcript)


def transcribe(audio_path: str) -> str:
    if not speech_to_text_installed():
        raise AudioNotReady("Speech-to-text is not installed (pip install faster-whisper). Type the call instead.")
    from src.audio.transcribe import transcribe as _transcribe
    return _transcribe(audio_path)


def preload_whisper() -> None:
    """Load the Whisper model at start-up, so the first audio call does not wait for it (or for the ~480 MB
    download on a new machine). Off with PRELOAD_WHISPER=0 (the tests do this). Never stops the server."""
    if os.environ.get("PRELOAD_WHISPER", "1") == "0" or not speech_to_text_installed():
        return
    try:
        from src.audio.transcribe import _model
        log.info("Loading the Whisper model (downloads ~480 MB the first time)...")
        _model()
        log.info("Whisper is ready.")
    except Exception as error:  # no internet and no cached model: text calls still work
        log.warning("Whisper could not be loaded: %s. Audio calls will try again.", error)
