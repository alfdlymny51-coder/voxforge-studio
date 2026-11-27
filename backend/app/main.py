"""FastAPI entry point for VoxForge Studio: REST + WebSocket API."""

from __future__ import annotations

import asyncio
import io
import json
import shutil
import sys
import threading
import uuid
import zipfile
from pathlib import Path
from typing import Any, Dict, List

import yaml
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response

# Ensure repository root is importable for `models.pipeline`
# On Render.com, rootDir=backend so we also check parent and PYTHONPATH
REPO_ROOT = Path(__file__).resolve().parents[2]
_BACKEND_ROOT = Path(__file__).resolve().parents[1]
for _p in [str(REPO_ROOT), str(_BACKEND_ROOT)]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

# Also try sibling `models` directory when running from backend/ rootDir (Render)
_sibling_models = _BACKEND_ROOT.parent / "models"
if not _sibling_models.exists():
    _sibling_models = _BACKEND_ROOT / "models"  # fallback: bundled inside backend
if str(_sibling_models.parent) not in sys.path:
    sys.path.insert(0, str(_sibling_models.parent))

from app.config import (
    ARCHITECTURES_YAML,
    CORS_ORIGINS,
    ENCRYPTED_CONSENTS_DIR,
    ENCRYPTED_SAMPLES_DIR,
    MODELS_OUTPUT_DIR,
    SYNTH_OUTPUT_DIR,
)
from app.database import get_conn, init_db, log_abuse_alert, log_audit, row_to_dict, utc_now
from app.guardrails import dispatch_alert_webhook, evaluate_synthesis_request
from app.schemas import ProjectCreate, SynthesisResponse, SynthesizeRequest, TrainRequest
from app.security import read_encrypted_file, sha256_text, write_encrypted_file
from models.pipeline.preprocess import preprocess_audio_bytes
from models.pipeline.speaker_encoder import extract_speaker_embedding
from models.pipeline.synthesizer import synthesize_speech
from models.pipeline.trainer import run_fine_tuning
from models.pipeline.xtts_synthesizer import (
    XTTSUnavailable,
    is_available as xtts_is_available,
    read_manifest as read_xtts_manifest,
    resolve_model_paths as resolve_xtts_model_paths,
    synthesize_xtts,
)

app = FastAPI(
    title="VoxForge Studio API",
    version="1.0.0",
    description="Ethical Voice Cloning, Fine-Tuning & Speech Synthesis Platform",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def on_startup() -> None:
    init_db()


def _client_ip(request: Request) -> str:
    return request.client.host if request.client else "unknown"


def _load_architectures() -> Dict[str, Any]:
    if ARCHITECTURES_YAML.exists():
        return yaml.safe_load(ARCHITECTURES_YAML.read_text(encoding="utf-8")).get("architectures", {})
    return {}


@app.get("/api/health")
def health() -> Dict[str, Any]:
    gpu_available = False
    gpu_name = None
    try:
        import torch  # type: ignore

        gpu_available = bool(torch.cuda.is_available())
        if gpu_available:
            gpu_name = torch.cuda.get_device_name(0)
    except Exception:
        pass

    return {
        "status": "ok",
        "service": "voxforge-backend",
        "encryption": "fernet-aes128-hmac-sha256",
        "gpu_available": gpu_available,
        "gpu_name": gpu_name,
        "xtts_available": xtts_is_available()[0],
        "timestamp": utc_now(),
    }


@app.get("/api/architecture")
def get_architectures() -> Dict[str, Any]:
    return {"architectures": _load_architectures()}


@app.post("/api/projects", status_code=201)
def create_project(payload: ProjectCreate, request: Request) -> Dict[str, Any]:
    project_id = f"proj_{uuid.uuid4().hex[:10]}"
    now = utc_now()
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO projects (id, name, speaker_name, language, description, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (project_id, payload.name, payload.speaker_name, payload.language, payload.description, now),
        )
        row = conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone()
    log_audit("PROJECT_CREATED", project_id=project_id, actor_ip=_client_ip(request), details={"name": payload.name})
    return row_to_dict(row) or {}


@app.get("/api/projects")
def list_projects() -> List[Dict[str, Any]]:
    with get_conn() as conn:
        rows = conn.execute("SELECT * FROM projects ORDER BY created_at DESC").fetchall()
        result = []
        for r in rows:
            d = row_to_dict(r)
            if d:
                cnt = conn.execute("SELECT COUNT(*) FROM samples WHERE project_id = ?", (d["id"],)).fetchone()[0]
                d["sample_count"] = cnt
                d["consent_verified"] = bool(d["consent_verified"])
                result.append(d)
    return result


@app.get("/api/projects/{project_id}")
def get_project(project_id: str) -> Dict[str, Any]:
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Project not found")
        d = row_to_dict(row) or {}
        samples = conn.execute("SELECT id, filename, duration_sec, sample_rate, rms_db, snr_db, f0_hz, spectral_centroid_hz, created_at FROM samples WHERE project_id = ? ORDER BY created_at DESC", (project_id,)).fetchall()
        consent = conn.execute("SELECT id, signer_name, consent_phrase, proof_sha256, verified_at FROM consents WHERE project_id = ?", (project_id,)).fetchone()
        d["consent_verified"] = bool(d.get("consent_verified"))
        d["samples"] = [dict(s) for s in samples]
        d["consent"] = dict(consent) if consent else None
    return d


@app.delete("/api/projects/{project_id}")
def delete_project(project_id: str, request: Request) -> Dict[str, str]:
    with get_conn() as conn:
        row = conn.execute("SELECT id FROM projects WHERE id = ?", (project_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Project not found")
        conn.execute("DELETE FROM projects WHERE id = ?", (project_id,))
    log_audit("PROJECT_DELETED", project_id=project_id, actor_ip=_client_ip(request))
    return {"status": "deleted", "project_id": project_id}


@app.post("/api/projects/{project_id}/consent")
async def submit_consent(
    project_id: str,
    request: Request,
    signer_name: str = Form(...),
    consent_phrase: str = Form(...),
    agreed: bool = Form(...),
    proof_audio: UploadFile | None = File(default=None),
) -> Dict[str, Any]:
    if not agreed:
        raise HTTPException(status_code=400, detail="Speaker must explicitly agree to voice cloning terms.")

    with get_conn() as conn:
        proj = conn.execute("SELECT id FROM projects WHERE id = ?", (project_id,)).fetchone()
        if not proj:
            raise HTTPException(status_code=404, detail="Project not found")

    proof_bytes = await proof_audio.read() if proof_audio else f"{signer_name}|{consent_phrase}|{utc_now()}".encode("utf-8")
    consent_id = f"cons_{uuid.uuid4().hex[:10]}"
    enc_path = ENCRYPTED_CONSENTS_DIR / f"{project_id}_{consent_id}.enc"
    proof_sha = write_encrypted_file(enc_path, proof_bytes)
    now = utc_now()

    with get_conn() as conn:
        conn.execute("DELETE FROM consents WHERE project_id = ?", (project_id,))
        conn.execute(
            """
            INSERT INTO consents (id, project_id, signer_name, consent_phrase, proof_sha256, encrypted_proof_path, verified_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (consent_id, project_id, signer_name, consent_phrase, proof_sha, str(enc_path), now),
        )
        conn.execute("UPDATE projects SET consent_verified = 1 WHERE id = ?", (project_id,))

    log_audit(
        "CONSENT_VERIFIED",
        project_id=project_id,
        actor_ip=_client_ip(request),
        details={"signer_name": signer_name, "proof_sha256": proof_sha},
    )
    return {
        "consent_id": consent_id,
        "project_id": project_id,
        "signer_name": signer_name,
        "proof_sha256": proof_sha,
        "verified_at": now,
        "consent_verified": True,
    }


@app.post("/api/projects/{project_id}/samples", status_code=201)
async def upload_sample(
    project_id: str,
    request: Request,
    file: UploadFile = File(...),
) -> Dict[str, Any]:
    with get_conn() as conn:
        proj = conn.execute("SELECT id FROM projects WHERE id = ?", (project_id,)).fetchone()
        if not proj:
            raise HTTPException(status_code=404, detail="Project not found")

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Empty audio file")

    pre = preprocess_audio_bytes(raw_bytes, filename=file.filename or "sample.wav")
    spk = extract_speaker_embedding(pre.waveform, sample_rate=pre.sample_rate)

    sample_id = f"smp_{uuid.uuid4().hex[:10]}"
    enc_path = ENCRYPTED_SAMPLES_DIR / f"{project_id}_{sample_id}.enc"
    digest = write_encrypted_file(enc_path, raw_bytes)
    now = utc_now()

    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO samples (
                id, project_id, filename, encrypted_path, sha256,
                duration_sec, sample_rate, rms_db, snr_db,
                f0_hz, spectral_centroid_hz, embedding_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                sample_id,
                project_id,
                file.filename or "sample.wav",
                str(enc_path),
                digest,
                pre.duration_sec,
                pre.sample_rate,
                pre.rms_db,
                pre.snr_db,
                spk["f0_hz"],
                spk["spectral_centroid_hz"],
                json.dumps(spk["embedding"]),
                now,
            ),
        )

    log_audit(
        "SAMPLE_UPLOADED",
        project_id=project_id,
        actor_ip=_client_ip(request),
        details={"sample_id": sample_id, "snr_db": pre.snr_db, "duration_sec": pre.duration_sec, "encrypted": True},
    )
    return {
        "id": sample_id,
        "project_id": project_id,
        "filename": file.filename or "sample.wav",
        "sha256": digest,
        "duration_sec": pre.duration_sec,
        "sample_rate": pre.sample_rate,
        "rms_db": pre.rms_db,
        "snr_db": pre.snr_db,
        "f0_hz": spk["f0_hz"],
        "spectral_centroid_hz": spk["spectral_centroid_hz"],
        "quality_warning": "Low SNR (<15 dB)" if pre.snr_db < 15.0 else None,
        "created_at": now,
    }


def _run_training_worker(job_id: str, project_id: str, architecture: str, epochs: int, learning_rate: float) -> None:
    try:
        with get_conn() as conn:
            samples = conn.execute(
                "SELECT embedding_json, f0_hz, spectral_centroid_hz FROM samples WHERE project_id = ?",
                (project_id,),
            ).fetchall()
            conn.execute(
                "UPDATE training_jobs SET status = 'running', updated_at = ? WHERE id = ?",
                (utc_now(), job_id),
            )
            conn.execute("UPDATE projects SET status = 'training', architecture = ? WHERE id = ?", (architecture, project_id))

        embeddings = [json.loads(s["embedding_json"]) for s in samples]
        f0s = [float(s["f0_hz"]) for s in samples]
        centroids = [float(s["spectral_centroid_hz"]) for s in samples]
        model_path = MODELS_OUTPUT_DIR / f"{project_id}.voxmodel"

        def on_progress(epoch: int, total: int, loss: float, sim: float, mos: float) -> None:
            with get_conn() as conn:
                conn.execute(
                    """
                    UPDATE training_jobs
                    SET current_epoch = ?, loss = ?, similarity = ?, estimated_mos = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (epoch, loss, sim, mos, utc_now(), job_id),
                )

        bundle = run_fine_tuning(
            project_id=project_id,
            architecture=architecture,
            epochs=epochs,
            learning_rate=learning_rate,
            sample_embeddings=embeddings,
            f0_values=f0s,
            centroids=centroids,
            output_model_path=model_path,
            on_progress=on_progress,
            step_delay_sec=0.05,
        )

        with get_conn() as conn:
            conn.execute(
                "UPDATE training_jobs SET status = 'completed', updated_at = ? WHERE id = ?",
                (utc_now(), job_id),
            )
            conn.execute(
                "UPDATE projects SET status = 'ready', model_path = ?, metrics_json = ? WHERE id = ?",
                (str(model_path), json.dumps(bundle["metrics"]), project_id),
            )
        log_audit("TRAINING_COMPLETED", project_id=project_id, details=bundle["metrics"])
    except Exception as exc:
        with get_conn() as conn:
            conn.execute(
                "UPDATE training_jobs SET status = 'failed', error_message = ?, updated_at = ? WHERE id = ?",
                (str(exc), utc_now(), job_id),
            )
            conn.execute("UPDATE projects SET status = 'failed' WHERE id = ?", (project_id,))


@app.post("/api/projects/{project_id}/train", status_code=202)
def start_training(project_id: str, payload: TrainRequest, request: Request) -> Dict[str, Any]:
    with get_conn() as conn:
        proj = conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone()
        if not proj:
            raise HTTPException(status_code=404, detail="Project not found")
        if not proj["consent_verified"]:
            raise HTTPException(
                status_code=403,
                detail="Speaker consent verification is required before training a voice model.",
            )
        sample_count = conn.execute("SELECT COUNT(*) FROM samples WHERE project_id = ?", (project_id,)).fetchone()[0]
        if sample_count < 1:
            raise HTTPException(status_code=400, detail="Upload at least one audio sample before training.")

        job_id = f"job_{uuid.uuid4().hex[:10]}"
        now = utc_now()
        conn.execute(
            """
            INSERT INTO training_jobs (id, project_id, architecture, epochs, learning_rate, status, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, 'queued', ?, ?)
            """,
            (job_id, project_id, payload.architecture, payload.epochs, payload.learning_rate, now, now),
        )

    log_audit(
        "TRAINING_STARTED",
        project_id=project_id,
        actor_ip=_client_ip(request),
        details={"job_id": job_id, "architecture": payload.architecture, "epochs": payload.epochs},
    )

    thread = threading.Thread(
        target=_run_training_worker,
        args=(job_id, project_id, payload.architecture, payload.epochs, payload.learning_rate),
        daemon=True,
    )
    thread.start()

    return {"job_id": job_id, "project_id": project_id, "status": "queued", "architecture": payload.architecture}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> Dict[str, Any]:
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM training_jobs WHERE id = ?", (job_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Training job not found")
    return dict(row)


@app.websocket("/ws/jobs/{job_id}")
async def ws_job_progress(websocket: WebSocket, job_id: str) -> None:
    await websocket.accept()
    try:
        while True:
            with get_conn() as conn:
                row = conn.execute("SELECT * FROM training_jobs WHERE id = ?", (job_id,)).fetchone()
            if not row:
                await websocket.send_json({"error": "Job not found"})
                break
            data = dict(row)
            await websocket.send_json(data)
            if data["status"] in ("completed", "failed"):
                break
            await asyncio.sleep(0.25)
    except WebSocketDisconnect:
        pass


@app.post("/api/projects/{project_id}/synthesize", response_model=SynthesisResponse)
def synthesize(project_id: str, payload: SynthesizeRequest, request: Request) -> SynthesisResponse:
    actor_ip = _client_ip(request)
    with get_conn() as conn:
        proj = conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone()
        if not proj:
            raise HTTPException(status_code=404, detail="Project not found")
        if not proj["consent_verified"]:
            raise HTTPException(status_code=403, detail="Speaker consent verification required.")
        if proj["status"] != "ready" or not proj["model_path"]:
            raise HTTPException(status_code=400, detail="Model is not trained yet. Complete training first.")

    # Abuse & fraud guardrail check
    guard = evaluate_synthesis_request(payload.text, actor_ip=actor_ip, project_id=project_id)
    text_hash = sha256_text(payload.text)
    if guard.severity != "none":
        alert = log_abuse_alert(
            project_id=project_id,
            actor_ip=actor_ip,
            severity=guard.severity,
            risk_score=guard.risk_score,
            reasons=guard.reasons,
            text_sha256=text_hash,
            blocked=not guard.allowed,
        )
        dispatch_alert_webhook({"event": "ABUSE_ALERT", **alert})

    if not guard.allowed:
        log_audit(
            "SYNTHESIS_BLOCKED",
            project_id=project_id,
            actor_ip=actor_ip,
            details={"reasons": guard.reasons, "risk_score": guard.risk_score, "text_sha256": text_hash},
        )
        raise HTTPException(
            status_code=403,
            detail=f"Synthesis blocked by abuse guardrail ({', '.join(guard.reasons)}).",
        )

    model_path = Path(proj["model_path"])
    if not model_path.exists():
        raise HTTPException(status_code=404, detail="Trained model artifact missing on disk.")
    bundle = json.loads(model_path.read_text(encoding="utf-8"))
    engine = str(bundle.get("engine", "mock"))

    if engine == "xtts":
        try:
            wav_bytes = synthesize_xtts(
                text=payload.text,
                model_dir=Path(bundle["model_dir"]),
                language=bundle.get("language"),
                speed=payload.speed,
                pitch_shift=payload.pitch_shift,
                temperature=payload.temperature,
            )
        except (XTTSUnavailable, KeyError, OSError) as exc:
            raise HTTPException(
                status_code=503,
                detail=f"XTTS model cannot be used: {exc}. Install coqui-tts + torch in the backend environment.",
            ) from exc
    else:
        # Legacy educational placeholder: harmonic tone, not real speech.
        wav_bytes = synthesize_speech(
            text=payload.text,
            speaker_profile=bundle["speaker_profile"],
            speed=payload.speed,
            pitch_shift=payload.pitch_shift,
            temperature=payload.temperature,
            quality=payload.quality,
        )

    synth_id = f"syn_{uuid.uuid4().hex[:10]}"
    out_wav = SYNTH_OUTPUT_DIR / f"{synth_id}.wav"
    out_wav.write_bytes(wav_bytes)

    log_audit(
        "SYNTHESIS_GENERATED",
        project_id=project_id,
        actor_ip=actor_ip,
        details={"synthesis_id": synth_id, "text_sha256": text_hash, "chars": len(payload.text)},
    )

    return SynthesisResponse(
        synthesis_id=synth_id,
        project_id=project_id,
        audio_url=f"/api/audio/{synth_id}",
        download_url=f"/api/audio/{synth_id}?download=true",
        duration_hint_chars=len(payload.text),
        architecture=bundle.get("architecture", "sv2tts"),
        engine=engine,
        watermarked=True,
        guardrail_severity=guard.severity,
        metrics={**bundle.get("metrics", {}), "engine": engine},
    )


@app.get("/api/audio/{synthesis_id}")
def get_synthesized_audio(synthesis_id: str, download: bool = False) -> Response:
    if not synthesis_id.startswith("syn_") or "/" in synthesis_id or "\\" in synthesis_id:
        raise HTTPException(status_code=400, detail="Invalid synthesis ID")
    path = SYNTH_OUTPUT_DIR / f"{synthesis_id}.wav"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Synthesized audio not found")
    headers = {}
    if download:
        headers["Content-Disposition"] = f'attachment; filename="{synthesis_id}.wav"'
    return FileResponse(path, media_type="audio/wav", headers=headers)


@app.post("/api/projects/{project_id}/model/import", status_code=201)
async def import_xtts_model(
    project_id: str,
    request: Request,
    file: UploadFile = File(...),
) -> Dict[str, Any]:
    """Import a real XTTS-v2 model zip produced by scripts/train_xtts.py on a GPU runner."""
    with get_conn() as conn:
        proj = conn.execute("SELECT id, consent_verified FROM projects WHERE id = ?", (project_id,)).fetchone()
        if not proj:
            raise HTTPException(status_code=404, detail="Project not found")
        if not proj["consent_verified"]:
            raise HTTPException(status_code=403, detail="Speaker consent verification is required.")

    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty model archive")
    if len(raw) > 2 * 1024 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Model archive is too large (2 GB limit)")

    try:
        archive = zipfile.ZipFile(io.BytesIO(raw))
    except zipfile.BadZipFile as exc:
        raise HTTPException(status_code=400, detail=f"Invalid ZIP archive: {exc}") from exc

    names = archive.namelist()
    for name in names:
        candidate = Path(name)
        if candidate.is_absolute() or ".." in candidate.parts:
            raise HTTPException(status_code=400, detail=f"Unsafe path in archive: {name}")

    target_dir = MODELS_OUTPUT_DIR / "xtts" / f"{project_id}_{uuid.uuid4().hex[:8]}"
    target_dir.mkdir(parents=True, exist_ok=True)
    try:
        archive.extractall(target_dir)
        manifest = read_xtts_manifest(target_dir)
        resolve_xtts_model_paths(target_dir, manifest)
    except (XTTSUnavailable, OSError, zipfile.BadZipFile) as exc:
        shutil.rmtree(target_dir, ignore_errors=True)
        raise HTTPException(status_code=400, detail=f"Invalid XTTS model bundle: {exc}") from exc
    finally:
        archive.close()

    bundle = {
        "format": "voxforge-xtts-v1",
        "engine": "xtts",
        "architecture": "xtts_v2",
        "project_id": project_id,
        "model_dir": str(target_dir),
        "language": manifest.get("language", "ar"),
        "metrics": {
            "engine": "xtts",
            "epochs_trained": manifest.get("epochs_trained"),
            "source": manifest.get("source", "gpu_finetune"),
            "final_loss": manifest.get("final_loss"),
        },
    }
    bundle_path = MODELS_OUTPUT_DIR / f"{project_id}.voxmodel"
    bundle_path.write_text(json.dumps(bundle, indent=2, ensure_ascii=False), encoding="utf-8")

    with get_conn() as conn:
        conn.execute(
            "UPDATE projects SET status = 'ready', architecture = 'xtts_v2', model_path = ?, metrics_json = ? WHERE id = ?",
            (str(bundle_path), json.dumps(bundle["metrics"]), project_id),
        )
    log_audit("XTTS_MODEL_IMPORTED", project_id=project_id, actor_ip=_client_ip(request), details={"model_dir": str(target_dir)})
    return {
        "project_id": project_id,
        "status": "ready",
        "engine": "xtts",
        "language": bundle["language"],
        "model_dir": str(target_dir),
    }


@app.get("/api/projects/{project_id}/model/download")
def download_model(project_id: str, request: Request) -> Response:
    with get_conn() as conn:
        proj = conn.execute("SELECT model_path, name FROM projects WHERE id = ?", (project_id,)).fetchone()
        if not proj or not proj["model_path"]:
            raise HTTPException(status_code=404, detail="Trained model not found")
    path = Path(proj["model_path"])
    if not path.exists():
        raise HTTPException(status_code=404, detail="Model file missing")
    log_audit("MODEL_DOWNLOADED", project_id=project_id, actor_ip=_client_ip(request))

    bundle = json.loads(path.read_text(encoding="utf-8"))
    if bundle.get("engine") == "xtts":
        model_dir = Path(bundle["model_dir"])
        if not model_dir.is_dir():
            raise HTTPException(status_code=404, detail="XTTS model directory missing")
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
            for item in sorted(model_dir.rglob("*")):
                if item.is_file():
                    zf.write(item, item.relative_to(model_dir))
        return Response(
            content=buf.getvalue(),
            media_type="application/zip",
            headers={"Content-Disposition": f'attachment; filename="{project_id}_xtts.zip"'},
        )

    return FileResponse(path, media_type="application/json", filename=f"{project_id}.voxmodel")


@app.get("/api/audit")
def list_audit_logs(limit: int = 50) -> List[Dict[str, Any]]:
    with get_conn() as conn:
        rows = conn.execute("SELECT * FROM audit_logs ORDER BY id DESC LIMIT ?", (min(limit, 200),)).fetchall()
    return [row_to_dict(r) or {} for r in rows]


@app.get("/api/alerts")
def list_abuse_alerts(limit: int = 50) -> List[Dict[str, Any]]:
    with get_conn() as conn:
        rows = conn.execute("SELECT * FROM abuse_alerts ORDER BY id DESC LIMIT ?", (min(limit, 200),)).fetchall()
    return [row_to_dict(r) or {} for r in rows]
