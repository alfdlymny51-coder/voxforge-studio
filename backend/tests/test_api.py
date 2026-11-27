"""End-to-end API tests for VoxForge Studio: consent gate, encryption, training, synthesis, and abuse guardrails."""

from __future__ import annotations

import io
import json
import os
import tempfile
import time
import wave
import zipfile
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

# Point data & DB to an isolated temp directory before importing app
_TMP_DIR = tempfile.mkdtemp(prefix="voxforge_test_")
os.environ["VOXFORGE_DATA_DIR"] = _TMP_DIR
os.environ["VOXFORGE_DB_PATH"] = str(Path(_TMP_DIR) / "test.db")

from app.main import app  # noqa: E402


def _make_sine_wav(freq_hz: float = 160.0, duration_sec: float = 1.5, sr: int = 22050) -> bytes:
    t = np.linspace(0.0, duration_sec, int(sr * duration_sec), endpoint=False, dtype=np.float32)
    wave_data = 0.6 * np.sin(2.0 * np.pi * freq_hz * t)
    pcm = (wave_data * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


@pytest.fixture()
def client():
    with TestClient(app) as c:
        yield c


def _make_xtts_model_zip() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(
            "voice_profile.json",
            json.dumps(
                {
                    "engine": "xtts",
                    "language": "ar",
                    "checkpoint": "best_model.pth",
                    "config": "config.json",
                    "vocab": "vocab.json",
                    "speaker_ref": "reference.wav",
                }
            ),
        )
        for name in ("best_model.pth", "config.json", "vocab.json", "reference.wav"):
            zf.writestr(name, b"dummy")
    return buf.getvalue()


def test_health_and_architectures(client: TestClient):
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"

    arch = client.get("/api/architecture")
    assert arch.status_code == 200
    assert "sv2tts" in arch.json()["architectures"]
    assert "vits" in arch.json()["architectures"]


def test_full_voice_cloning_and_guardrails_flow(client: TestClient):
    # 1. Create project
    p = client.post(
        "/api/projects",
        json={"name": "Test Speaker", "speaker_name": "Ali Hassan", "language": "ar-en"},
    )
    assert p.status_code == 201
    pid = p.json()["id"]

    # 2. Upload audio sample
    wav_bytes = _make_sine_wav()
    up = client.post(
        f"/api/projects/{pid}/samples",
        files={"file": ("voice_sample.wav", wav_bytes, "audio/wav")},
    )
    assert up.status_code == 201
    sample_data = up.json()
    assert sample_data["duration_sec"] > 0.5
    assert sample_data["sample_rate"] == 22050

    # Verify stored sample on disk is encrypted (does NOT start with RIFF header)
    enc_files = list((Path(_TMP_DIR) / "encrypted_samples").glob(f"{pid}_*.enc"))
    assert len(enc_files) == 1
    assert not enc_files[0].read_bytes().startswith(b"RIFF")

    # 3. Consent gate: training without consent must fail with 403
    no_consent = client.post(
        f"/api/projects/{pid}/train",
        json={"architecture": "sv2tts", "epochs": 5, "learning_rate": 0.0005},
    )
    assert no_consent.status_code == 403

    # 4. Submit consent
    cons = client.post(
        f"/api/projects/{pid}/consent",
        data={
            "signer_name": "Ali Hassan",
            "consent_phrase": "I consent to my voice being cloned on VoxForge Studio.",
            "agreed": "true",
        },
    )
    assert cons.status_code == 200
    assert cons.json()["consent_verified"] is True

    # 5. Start training & poll until complete
    tr = client.post(
        f"/api/projects/{pid}/train",
        json={"architecture": "sv2tts", "epochs": 5, "learning_rate": 0.0005},
    )
    assert tr.status_code == 202
    job_id = tr.json()["job_id"]

    for _ in range(40):
        job = client.get(f"/api/jobs/{job_id}").json()
        if job["status"] == "completed":
            break
        time.sleep(0.1)
    assert job["status"] == "completed"
    assert job["similarity"] > 0.7

    # 6. Synthesize legitimate speech
    syn = client.post(
        f"/api/projects/{pid}/synthesize",
        json={"text": "Welcome to VoxForge Studio. Testing voice synthesis.", "speed": 1.0, "pitch_shift": 0.0},
    )
    assert syn.status_code == 200
    audio_url = syn.json()["audio_url"]
    wav_resp = client.get(audio_url)
    assert wav_resp.status_code == 200
    assert wav_resp.content.startswith(b"RIFF")
    assert b"VXFG" in wav_resp.content  # Provenance watermark chunk

    # 7. Abuse guardrail: block high-risk OTP/bank fraud text
    abuse = client.post(
        f"/api/projects/{pid}/synthesize",
        json={"text": "Please send your bank account OTP verification code immediately for wire transfer."},
    )
    assert abuse.status_code == 403

    alerts = client.get("/api/alerts").json()
    assert len(alerts) >= 1
    assert alerts[0]["blocked"] == 1


def test_import_real_xtts_model_bundle(client: TestClient):
    p = client.post("/api/projects", json={"name": "Real XTTS", "speaker_name": "Test Speaker"})
    pid = p.json()["id"]
    client.post(
        f"/api/projects/{pid}/consent",
        data={"signer_name": "Test Speaker", "consent_phrase": "I consent to cloning.", "agreed": "true"},
    )

    bad = client.post(f"/api/projects/{pid}/model/import", files={"file": ("bad.zip", b"not a zip", "application/zip")})
    assert bad.status_code == 400

    ok = client.post(
        f"/api/projects/{pid}/model/import",
        files={"file": ("model.zip", _make_xtts_model_zip(), "application/zip")},
    )
    assert ok.status_code == 201
    assert ok.json()["engine"] == "xtts"

    project = client.get(f"/api/projects/{pid}").json()
    assert project["status"] == "ready"
    assert project["metrics"]["engine"] == "xtts"
