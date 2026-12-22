"""The HTTP service: normal calls, bad input, red flags, text and audio."""
import os

import pytest
from fastapi.testclient import TestClient

from src.api import audio_bridge
from src.api.main import app

M6_NIGHT = {"latitude": 53.7956, "longitude": -2.6806, "time": "2026-12-12T02:15"}
LOW_CALL = {"latitude": 53.4808, "longitude": -2.2426, "time": "2026-12-08T08:10",
            "caller_facts": {"n_vehicles": "2", "has_motorcycle": "no"}}
AUDIO = {"audio": ("call.wav", b"not really audio", "audio/wav")}
os.environ["PRELOAD_WHISPER"] = "0"  # no 480 MB download during tests


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:  # "with" runs the warm-up
        yield c


def fake_extract(transcript):
    return {"caller_facts": {"n_vehicles": "2", "has_motorcycle": "yes"}, "red_flags": ["not_moving"],
            "evidence": {"has_motorcycle": "motorbike", "not_moving": "isn't moving"}}


def test_health_and_model_info(client):
    assert client.get("/health").json()["status"] == "ready"
    info = client.get("/model/info").json()
    assert {"model_version", "thresholds", "val_metrics", "fatal_model"} <= set(info)


def test_demo_page_opens(client):
    r = client.get("/")
    assert r.status_code == 200 and "text/html" in r.headers["content-type"]


def test_valid_call_returns_all_fields(client):
    r = client.post("/predict", json={**M6_NIGHT, "caller_facts": {"n_vehicles": "1", "has_motorcycle": "yes"},
                                      "red_flags": ["trapped"]})
    assert r.status_code == 200
    body = r.json()
    assert {"p_ksi", "p_fatal", "priority", "critical", "red_flags", "escalated_by", "top3", "road",
            "model_version", "fatal_model_version"} <= set(body)
    assert body["priority"] == "High" and body["critical"] is True and len(body["top3"]) == 3


def test_api_gives_the_same_answer_as_the_model(client):
    from src.models.predict import predict_call
    assert client.post("/predict", json=LOW_CALL).json() == predict_call(**LOW_CALL)


def test_time_is_optional(client):
    assert client.post("/predict", json={"latitude": 53.48, "longitude": -2.24}).status_code == 200


@pytest.mark.parametrize("change", [
    {"caller_facts": {"has_motorcycle": "maybe"}},
    {"caller_facts": {"has_rocket": "yes"}},
    {"red_flags": ["sleepy"]},
    {"latitude": 43.24, "longitude": 76.89},  # Almaty
    {"time": "yesterday"},
    {"time": "0001-01-01T00:00+05:00"},
    {"latitude": None},
])
def test_bad_input_is_422(client, change):
    r = client.post("/predict", json={**M6_NIGHT, **change})
    assert r.status_code == 422 and r.json()["detail"]


def test_red_flag_raises_low_call_to_high(client):
    assert client.post("/predict", json=LOW_CALL).json()["priority"] == "Low"
    r = client.post("/predict", json={**LOW_CALL, "red_flags": ["not_breathing"]}).json()
    assert (r["priority"], r["critical"], r["escalated_by"]) == ("High", True, "red_flags")


def test_text_uses_extracted_facts(client, monkeypatch):
    monkeypatch.setattr(audio_bridge, "extract_facts", fake_extract)
    r = client.post("/predict/text", json={**M6_NIGHT, "transcript": "A motorbike hit a car"}).json()
    assert r["features"]["has_motorcycle"] == "yes"
    assert r["red_flags"] == ["not_moving"] and r["priority"] == "High"
    assert r["extracted"]["evidence"]["has_motorcycle"] == "motorbike"


def test_dispatcher_corrects_facts_but_keeps_red_flags(client, monkeypatch):
    monkeypatch.setattr(audio_bridge, "extract_facts", fake_extract)
    r = client.post("/predict/text", json={**M6_NIGHT, "transcript": "...", "red_flags": ["fire"],
                                           "caller_facts": {"has_motorcycle": "no"}}).json()
    assert r["features"]["has_motorcycle"] == "no" and r["features"]["n_vehicles"] == "2"
    assert r["red_flags"] == ["fire", "not_moving"]


def test_empty_transcript_is_422(client):
    assert client.post("/predict/text", json={**M6_NIGHT, "transcript": ""}).status_code == 422


def test_audio_goes_through_transcript_to_prediction(client, monkeypatch):
    monkeypatch.setattr(audio_bridge, "transcribe", lambda path: "A motorbike hit a car")
    monkeypatch.setattr(audio_bridge, "extract_facts", fake_extract)
    r = client.post("/predict/audio", data={**M6_NIGHT, "red_flags": ["fire", "trapped"]}, files=AUDIO)
    assert r.status_code == 200
    assert r.json()["transcript"] == "A motorbike hit a car"
    assert r.json()["red_flags"] == ["fire", "not_moving", "trapped"]


def test_audio_errors(client, monkeypatch):
    def not_ready(path):
        raise audio_bridge.AudioNotReady("not connected")

    def broken(path):
        raise RuntimeError("cannot decode")

    monkeypatch.setattr(audio_bridge, "transcribe", not_ready)
    assert client.post("/predict/audio", data=M6_NIGHT, files=AUDIO).status_code == 503
    monkeypatch.setattr(audio_bridge, "transcribe", broken)
    assert client.post("/predict/audio", data=M6_NIGHT, files=AUDIO).status_code == 422
    monkeypatch.setattr(audio_bridge, "transcribe", lambda path: "  ")
    assert client.post("/predict/audio", data=M6_NIGHT, files=AUDIO).status_code == 422
    assert client.post("/predict/audio", data=M6_NIGHT, files={"audio": ("a.wav", b"")}).status_code == 422
    outside = {**M6_NIGHT, "latitude": 10}
    assert client.post("/predict/audio", data=outside, files=AUDIO).status_code == 422
    bad_facts = {**M6_NIGHT, "caller_facts": '{"has_bus": "maybe"}'}
    assert client.post("/predict/audio", data=bad_facts, files=AUDIO).status_code == 422


def test_v2_optional_facts_are_accepted(client):
    facts = {"n_casualties": "3+", "left_carriageway": "yes", "hurt_in_car": "yes", "elderly_casualty": "no"}
    r = client.post("/predict", json={**M6_NIGHT, "caller_facts": facts})
    assert r.status_code == 200
    assert {k: r.json()["features"][k] for k in facts} == facts
    bad = client.post("/predict", json={**M6_NIGHT, "caller_facts": {"n_casualties": "many"}})
    assert bad.status_code == 422


def test_health_says_when_speech_to_text_is_missing(client, monkeypatch):
    monkeypatch.setattr(audio_bridge, "speech_to_text_installed", lambda: False)
    assert client.get("/health").json()["speech_to_text"] == "not_available"
    assert client.post("/predict/audio", data=M6_NIGHT, files=AUDIO).status_code == 503
