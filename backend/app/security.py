"""Encryption-at-rest (Fernet AES-128-CBC + HMAC-SHA256) and cryptographic hashing."""

from __future__ import annotations

import hashlib
from pathlib import Path

from cryptography.fernet import Fernet

from app.config import get_encryption_key


def _fernet() -> Fernet:
    return Fernet(get_encryption_key())


def encrypt_bytes(data: bytes) -> bytes:
    return _fernet().encrypt(data)


def decrypt_bytes(token: bytes) -> bytes:
    return _fernet().decrypt(token)


def write_encrypted_file(path: Path, data: bytes) -> str:
    """Encrypt bytes and write to disk; returns SHA-256 hex digest of plaintext."""
    path.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(data).hexdigest()
    path.write_bytes(encrypt_bytes(data))
    return digest


def read_encrypted_file(path: Path) -> bytes:
    return decrypt_bytes(path.read_bytes())


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
