"""Connection to the audio part (Role 2, src/audio/).

transcribe.py and extract.py are looked up on every call, so nothing here changes when Role 2 merges them.
Until then extract_facts() is a stub that finds no facts, and transcribe() raises AudioNotReady.
"""
from importlib import import_module
from importlib.util import find_spec


class AudioNotReady(RuntimeError):
    """Speech-to-text is not in the repository yet."""


def status() -> dict:
    return {"fact_extraction": "ready" if find_spec("src.audio.extract") else "stub",
            "speech_to_text": "ready" if find_spec("src.audio.transcribe") else "not_available"}


def extract_facts(transcript: str) -> dict:
    if status()["fact_extraction"] == "stub":
        return {"caller_facts": {}, "red_flags": [], "evidence": {}}
    return import_module("src.audio.extract").extract_facts(transcript)


def transcribe(audio_path: str) -> str:
    if status()["speech_to_text"] != "ready":
        raise AudioNotReady("Speech-to-text is not connected yet (src/audio/transcribe.py). Type the call instead.")
    return import_module("src.audio.transcribe").transcribe(audio_path)
