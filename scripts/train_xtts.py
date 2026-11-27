#!/usr/bin/env python3
"""Fine-tune a real XTTS-v2 voice model from a folder of audio samples.

Intended for a CUDA GPU runner (Google Colab / Kaggle / RunPod).  The script:

1. Transcribes and chunks the audio with faster-whisper + Coqui's formatter.
2. Fine-tunes the XTTS GPT encoder on those (audio, text) pairs.
3. Writes a portable ``voice_profile.json`` manifest and a ZIP ready to be
   imported through ``POST /api/projects/{id}/model/import`` in VoxForge Studio.

Example (Colab)::

    !pip install -q "coqui-tts>=0.27" faster-whisper
    !python train_xtts.py --audio_dir /content/voice_samples --out_dir /content/xtts_out --language ar --epochs 10

Requirements: at least 2 minutes of clean, consented speech; 8+ GB VRAM.
CPU-only training is not practical.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import zipfile
from glob import glob
from pathlib import Path

os.environ.setdefault("COQUI_TOS_AGREED", "1")

AUDIO_EXTS = ("*.wav", "*.mp3", "*.flac", "*.m4a", "*.ogg")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune XTTS-v2 for VoxForge Studio")
    parser.add_argument("--audio_dir", required=True, help="Folder containing the speaker's audio samples")
    parser.add_argument("--out_dir", default="/content/xtts_out", help="Output folder")
    parser.add_argument("--language", default="ar", help="Dataset language code (ar, en, ...)")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--grad_acumm", type=int, default=2)
    parser.add_argument("--max_audio_length", type=int, default=11, help="Max chunk length in seconds")
    return parser.parse_args()


def _require_cuda() -> None:
    try:
        import torch
    except ImportError as exc:
        raise SystemExit("PyTorch is not installed. pip install torch torchaudio") from exc
    if not torch.cuda.is_available():
        print("WARNING: no CUDA GPU detected. XTTS fine-tuning on CPU can take many hours.")
    else:
        print("CUDA device:", torch.cuda.get_device_name(0))


def _audio_files(audio_dir: Path) -> list[str]:
    files: list[str] = []
    for ext in AUDIO_EXTS:
        files.extend(str(p) for p in audio_dir.rglob(ext))
    if not files:
        raise SystemExit(f"No audio files found in {audio_dir}")
    return sorted(files)


def _locate_checkpoint(exp_path: Path) -> Path:
    preferred = exp_path / "best_model.pth"
    if preferred.is_file():
        return preferred
    candidates = [Path(p) for p in exp_path.glob("*.pth")]
    if not candidates:
        raise SystemExit(f"No checkpoint found in {exp_path}")
    return max(candidates, key=lambda p: p.stat().st_mtime)


def main() -> None:
    args = _parse_args()
    _require_cuda()

    try:
        from TTS.demos.xtts_ft_demo.utils.formatter import format_audio_list
        from TTS.demos.xtts_ft_demo.utils.gpt_train import train_gpt
    except ImportError as exc:
        raise SystemExit(
            "Coqui TTS demo utilities are missing. Install: pip install 'coqui-tts>=0.27' faster-whisper"
        ) from exc

    out_dir = Path(args.out_dir).resolve()
    dataset_dir = out_dir / "dataset"
    dataset_dir.mkdir(parents=True, exist_ok=True)

    audio_files = _audio_files(Path(args.audio_dir).resolve())
    print(f"Found {len(audio_files)} audio file(s). Transcribing with faster-whisper...")
    train_csv, eval_csv, total_seconds = format_audio_list(
        audio_files,
        target_language=args.language,
        out_path=str(dataset_dir),
    )
    if total_seconds < 120:
        raise SystemExit(
            f"Only {total_seconds:.1f}s of audio. At least 120s of clean speech is required for fine-tuning."
        )
    print(f"Dataset ready: {total_seconds:.1f}s total ({train_csv}, {eval_csv})")

    config_path, _original_checkpoint, vocab_path, exp_path, speaker_ref = train_gpt(
        args.language,
        args.epochs,
        args.batch_size,
        args.grad_acumm,
        train_csv,
        eval_csv,
        output_path=str(out_dir),
        max_audio_length=int(args.max_audio_length * 22050),
    )
    exp_path = Path(exp_path)
    checkpoint = _locate_checkpoint(exp_path)
    reference = Path(speaker_ref)
    if not reference.is_absolute():
        reference = dataset_dir / reference

    # Package everything with paths relative to the archive root.
    shutil.copy2(config_path, exp_path / "config.json")
    shutil.copy2(vocab_path, exp_path / "vocab.json")
    shutil.copy2(checkpoint, exp_path / "best_model.pth")
    shutil.copy2(reference, exp_path / "reference.wav")

    manifest = {
        "format": "voxforge-xtts-v1",
        "engine": "xtts",
        "source": "gpu_finetune",
        "language": args.language,
        "epochs_trained": args.epochs,
        "checkpoint": "best_model.pth",
        "config": "config.json",
        "vocab": "vocab.json",
        "speaker_ref": "reference.wav",
    }
    (exp_path / "voice_profile.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    zip_path = out_dir / f"voxforge_xtts_{args.language}.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for name in ("voice_profile.json", "best_model.pth", "config.json", "vocab.json", "reference.wav"):
            zf.write(exp_path / name, name)

    print("\n=== TRAINING COMPLETE ===")
    print("Model folder:", exp_path)
    print("Import ZIP:", zip_path)
    print("Upload this ZIP in the Training tab (or POST /api/projects/<id>/model/import).")


if __name__ == "__main__":
    main()
