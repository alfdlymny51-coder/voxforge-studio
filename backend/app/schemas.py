"""Pydantic v2 request and response schemas."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class ProjectCreate(BaseModel):
    name: str = Field(..., min_length=2, max_length=100)
    speaker_name: str = Field(..., min_length=2, max_length=100)
    language: str = Field(default="ar-en", max_length=20)
    description: str = Field(default="", max_length=500)


class ConsentSubmit(BaseModel):
    signer_name: str = Field(..., min_length=2, max_length=100)
    consent_phrase: str = Field(..., min_length=10, max_length=500)
    agreed: bool = Field(...)


class TrainRequest(BaseModel):
    architecture: str = Field(default="sv2tts", pattern="^(sv2tts|glow_tts|vits)$")
    epochs: int = Field(default=20, ge=1, le=200)
    learning_rate: float = Field(default=0.0005, gt=0.0, le=0.05)


class SynthesizeRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=2000)
    speed: float = Field(default=1.0, ge=0.5, le=2.0)
    pitch_shift: float = Field(default=0.0, ge=-12.0, le=12.0)
    temperature: float = Field(default=0.65, ge=0.1, le=1.0)
    quality: str = Field(default="high", pattern="^(standard|high)$")


class SynthesisResponse(BaseModel):
    synthesis_id: str
    project_id: str
    audio_url: str
    download_url: str
    duration_hint_chars: int
    architecture: str
    engine: str = Field(default="mock", description="mock = educational tone, xtts = real neural speech")
    watermarked: bool
    guardrail_severity: str
    metrics: Dict[str, Any]
