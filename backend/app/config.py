"""Application configuration and storage paths."""

from __future__ import annotations

import os
from pathlib import Path

from cryptography.fernet import Fernet


REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.getenv("VOXFORGE_DATA_DIR", str(REPO_ROOT / "backend" / "data")))
ENCRYPTED_SAMPLES_DIR = DATA_DIR / "encrypted_samples"
ENCRYPTED_CONSENTS_DIR = DATA_DIR / "encrypted_consents"
MODELS_OUTPUT_DIR = DATA_DIR / "trained_models"
SYNTH_OUTPUT_DIR = DATA_DIR / "synthesized_audio"
DB_PATH = Path(os.getenv("VOXFORGE_DB_PATH", str(DATA_DIR / "voxforge.db")))
ARCHITECTURES_YAML = REPO_ROOT / "models" / "configs" / "architectures.yaml"

# Encryption key: read from env or persist a local dev key inside DATA_DIR (never in git)
_KEY_FILE = DATA_DIR / ".fernet.key"


def get_encryption_key() -> bytes:
    env_key = os.getenv("VOXFORGE_ENCRYPTION_KEY")
    if env_key:
        return env_key.encode("utf-8")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if _KEY_FILE.exists():
        return _KEY_FILE.read_bytes().strip()
    key = Fernet.generate_key()
    _KEY_FILE.write_bytes(key)
    return key


ALERT_WEBHOOK_URL = os.getenv("VOXFORGE_ALERT_WEBHOOK_URL", "")
CORS_ORIGINS = [
    origin.strip()
    for origin in os.getenv("VOXFORGE_CORS_ORIGINS", "*").split(",")
    if origin.strip()
]

for _d in (DATA_DIR, ENCRYPTED_SAMPLES_DIR, ENCRYPTED_CONSENTS_DIR, MODELS_OUTPUT_DIR, SYNTH_OUTPUT_DIR):
    _d.mkdir(parents=True, exist_ok=True)
