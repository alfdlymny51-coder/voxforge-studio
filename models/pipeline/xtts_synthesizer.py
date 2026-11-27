"""Real XTTS-v2 inference for models fine-tuned in a GPU environment.

The original ``synthesizer.py`` is an educational placeholder that adds sine
harmonics (it cannot pronounce text).  This module loads a real Coqui XTTS-v2
checkpoint exported by ``scripts/train_xtts.py`` and produces intelligible
speech with the cloned speaker timbre.

Coqui TTS is an *optional* dependency so the lightweight CPU demo keeps working:

    pip install "coqui-tts>=0.27" torch torchaudio

Python 3.10-3.14 is supported by coqui-tts.  CPU inference works but is much
slower than real time; a CUDA GPU is recommended.
"""

from __future__ import annotations

import io
import json
import threading
import wave
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

_MANIFEST_NAME = "voice_profile.json"
_CACHE: Dict[str, Any] = {}
_CACHE_LOCK = threading.Lock()


class XTTSUnavailable(RuntimeError):
    """Raised when the XTTS runtime/checkpoint cannot be used."""


def read_manifest(model_dir: Path) -> Dict[str, Any]:
    manifest_path = Path(model_dir) / _MANIFEST_NAME
    if not manifest_path.exists():
        raise XTTSUnavailable(f"Model manifest missing: {manifest_path}")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise XTTSUnavailable(f"Invalid model manifest: {exc}") from exc
    if manifest.get("engine") != "xtts":
        raise XTTSUnavailable("Model is not an XTTS model (engine != 'xtts').")
    return manifest


def resolve_model_paths(model_dir: Path, manifest: Dict[str, Any]) -> Dict[str, Path]:
    root = Path(model_dir).resolve()
    paths: Dict[str, Path] = {}
    for key in ("checkpoint", "config", "vocab", "speaker_ref"):
        raw = str(manifest.get(key, ""))
        candidate = (root / raw).resolve()
        # Prevent a tampered manifest from reading files outside the model dir.
        if not candidate.is_relative_to(root) or not candidate.is_file():
            raise XTTSUnavailable(f"Model file missing or outside model directory: {key}")
        paths[key] = candidate
    return paths


def is_available() -> Tuple[bool, str]:
    try:
        import torch  # noqa: F401
        from TTS.tts.configs.xtts_config import XttsConfig  # noqa: F401
        from TTS.tts.models.xtts import Xtts  # noqa: F401
    except Exception as exc:  # pragma: no cover - depends on optional deps
        return False, f"XTTS runtime not installed ({exc}). Install: pip install coqui-tts torch torchaudio"
    return True, "ok"


def _load_model(model_dir: Path) -> Tuple[Any, Dict[str, Any], Dict[str, Path]]:
    key = str(Path(model_dir).resolve())
    with _CACHE_LOCK:
        if key in _CACHE:
            return _CACHE[key]

        ok, reason = is_available()
        if not ok:
            raise XTTSUnavailable(reason)

        try:
            import torch
            from TTS.tts.configs.xtts_config import XttsConfig
            from TTS.tts.models.xtts import Xtts
        except Exception as exc:  # pragma: no cover
            raise XTTSUnavailable(f"Could not import XTTS runtime: {exc}") from exc

        manifest = read_manifest(Path(model_dir))
        paths = resolve_model_paths(Path(model_dir), manifest)

        config = XttsConfig()
        config.load_json(str(paths["config"]))
        model = Xtts.init_from_config(config)
        model.load_checkpoint(
            config,
            checkpoint_path=str(paths["checkpoint"]),
            vocab_path=str(paths["vocab"]),
            use_deepspeed=False,
        )
        if torch.cuda.is_available():
            model.cuda()
        else:
            model.cpu()
        model.eval()

        value = (model, manifest, paths)
        _CACHE[key] = value
        return value


def _resample(signal: np.ndarray, factor: float) -> np.ndarray:
    if abs(factor - 1.0) < 1e-6 or len(signal) < 2:
        return signal
    target = max(1, int(round(len(signal) / factor)))
    source_idx = np.arange(len(signal), dtype=np.float32)
    target_idx = np.linspace(0.0, len(signal) - 1.0, num=target, dtype=np.float32)
    return np.interp(target_idx, source_idx, signal).astype(np.float32)


def _pcm_wav(signal: np.ndarray, sample_rate: int) -> bytes:
    peak = float(np.max(np.abs(signal))) + 1e-8
    pcm = np.clip(signal / peak * 0.85, -1.0, 1.0)
    pcm = (pcm * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def synthesize_xtts(
    text: str,
    model_dir: Path,
    language: Optional[str] = None,
    speed: float = 1.0,
    pitch_shift: float = 0.0,
    temperature: float = 0.65,
) -> bytes:
    """Synthesize real speech with a fine-tuned XTTS model; return WAV bytes."""
    model, manifest, paths = _load_model(Path(model_dir))
    lang = (language or manifest.get("language") or "ar").strip()
    if lang == "ar-en":
        lang = "ar"

    gpt_cond_latent, speaker_embedding = model.get_conditioning_latents(
        audio_path=[str(paths["speaker_ref"])],
        gpt_cond_len=model.config.gpt_cond_len,
        max_ref_length=model.config.max_ref_len,
        sound_norm_refs=model.config.sound_norm_refs,
    )
    result = model.inference(
        text=text,
        language=lang,
        gpt_cond_latent=gpt_cond_latent,
        speaker_embedding=speaker_embedding,
        temperature=max(0.05, min(1.0, float(temperature))),
        length_penalty=1.0,
        repetition_penalty=2.0,
        top_k=50,
        top_p=0.85,
    )
    wav = np.asarray(result["wav"], dtype=np.float32)
    sample_rate = int(result.get("sample_rate", 24000))

    # Approximate controls: XTTS itself has no speed/pitch knobs in inference().
    if speed != 1.0:
        wav = _resample(wav, max(0.5, min(2.0, float(speed))))
    if pitch_shift:
        wav = _resample(wav, 2.0 ** (float(pitch_shift) / 12.0))

    return _pcm_wav(wav, sample_rate)
