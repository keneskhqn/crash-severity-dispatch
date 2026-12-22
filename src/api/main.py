"""HTTP service around predict_call().

    uvicorn src.api.main:app          -> demo page http://localhost:8000, API docs http://localhost:8000/docs

The service contains no model logic: it checks the input, gets facts from the call (audio_bridge.py),
calls predict_call() and returns its answer.
"""
import logging
import tempfile
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import ValidationError

from src.api import audio_bridge
from src.api.schemas import Call, CallerFacts, RedFlag, TextCall
from src.features.call_features import UK_TIME, build_call_features
from src.models.predict import model_info, predict_call
from src.schema import UNKNOWN

log = logging.getLogger("uvicorn.error")
PAGE = Path(__file__).parent / "static" / "index.html"
MAX_AUDIO_BYTES = 25 * 1024 * 1024


@asynccontextmanager
async def lifespan(app: FastAPI):
    """The first prediction loads the road lookup and both models (up to ~30 s). Do it before the server
    accepts requests, so no caller waits for it and /health can only answer when the models are loaded."""
    log.info("Loading the models, this can take up to 30 seconds...")
    predict_call(53.4808, -2.2426, "2026-12-08T08:10")
    log.info("Models are ready.")
    audio_bridge.preload_whisper()
    yield


app = FastAPI(title="Crash Severity Dispatch", version="1.0", lifespan=lifespan,
              description="Priority of an emergency call about a road crash in Great Britain. "
                          "Advice only: the dispatcher makes the decision.")


def now_uk() -> str:
    return datetime.now(UK_TIME).isoformat(timespec="minutes")


def bad_input(error: Exception) -> HTTPException:
    return HTTPException(status_code=422, detail=str(error))


def run_prediction(call: Call, facts: dict | None = None) -> dict:
    """facts: output of extract_facts(). What the dispatcher set by hand wins over the extracted caller
    facts; red flags from both are added together, so a flag is never lost."""
    facts = facts or {}
    by_hand = {k: v for k, v in call.caller_facts.model_dump().items() if v != UNKNOWN}
    try:
        return predict_call(latitude=call.latitude, longitude=call.longitude, time=call.time or now_uk(),
                            caller_facts={**facts.get("caller_facts", {}), **by_hand},
                            red_flags=[*facts.get("red_flags", []), *call.red_flags])
    except (ValueError, OverflowError) as error:  # outside Great Britain, unreadable time, ...
        raise bad_input(error) from error


def predict_from_text(call: Call, transcript: str) -> dict:
    facts = audio_bridge.extract_facts(transcript)
    return {"transcript": transcript, "extracted": facts,
            "fact_extraction": audio_bridge.status()["fact_extraction"], **run_prediction(call, facts)}


@app.get("/", include_in_schema=False)
def demo_page():
    return FileResponse(PAGE)


@app.get("/health")
def health() -> dict:
    """Answers only after the models are loaded. Also says whether the audio part is connected."""
    return {"status": "ready", **audio_bridge.status()}


@app.get("/model/info")
def get_model_info() -> dict:
    """Model versions, features, thresholds and validation metrics."""
    return model_info()


@app.post("/predict")
def predict(call: Call) -> dict:
    """Priority from location, time and facts that are already structured."""
    return run_prediction(call)


@app.post("/predict/text")
def predict_text(call: TextCall) -> dict:
    """Priority from the text of the call. Also returns the facts found in the text."""
    return predict_from_text(call, call.transcript)


@app.post("/predict/audio")
def predict_audio(audio: UploadFile = File(description="Recording of the call, English, up to 25 MB"),
                  latitude: float = Form(), longitude: float = Form(), time: str | None = Form(None),
                  red_flags: list[RedFlag] = Form([]),
                  caller_facts: str = Form("{}", description='JSON, e.g. {"has_motorcycle": "yes"}')) -> dict:
    """Priority from a recording: speech-to-text, then the same steps as /predict/text."""
    try:
        call = Call(latitude=latitude, longitude=longitude, time=time, red_flags=red_flags,
                    caller_facts=CallerFacts.model_validate_json(caller_facts))
        build_call_features(call.latitude, call.longitude, call.time or now_uk())  # fail before the slow step
    except ValidationError as error:
        raise HTTPException(422, "; ".join(f"caller_facts {e['loc']}: {e['msg']}" for e in error.errors())) from error
    except (ValueError, OverflowError) as error:
        raise bad_input(error) from error

    content = audio.file.read(MAX_AUDIO_BYTES + 1)
    if not content:
        raise HTTPException(422, "The audio file is empty.")
    if len(content) > MAX_AUDIO_BYTES:
        raise HTTPException(413, "The audio file is larger than 25 MB.")

    with tempfile.TemporaryDirectory() as folder:  # the recording is deleted right after transcription
        path = Path(folder) / f"call{Path(audio.filename or '').suffix}"
        path.write_bytes(content)
        try:
            transcript = audio_bridge.transcribe(str(path))
        except audio_bridge.AudioNotReady as error:
            raise HTTPException(503, str(error)) from error
        except Exception as error:
            log.exception("Transcription failed")
            raise HTTPException(422, "Could not read speech from this file. Is it a valid recording?") from error
    if not transcript.strip():
        raise HTTPException(422, "No speech was found in the recording.")
    return predict_from_text(call, transcript)
