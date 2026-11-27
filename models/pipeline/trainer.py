"""Fine-tuning & quality evaluation pipeline for SV2TTS / Glow-TTS / VITS."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional

from models.pipeline.speaker_encoder import average_embeddings


ProgressCallback = Callable[[int, int, float, float, float], None]


def run_fine_tuning(
    project_id: str,
    architecture: str,
    epochs: int,
    learning_rate: float,
    sample_embeddings: List[List[float]],
    f0_values: List[float],
    centroids: List[float],
    output_model_path: Path,
    on_progress: Optional[ProgressCallback] = None,
    step_delay_sec: float = 0.08,
) -> Dict[str, object]:
    """
    EDUCATIONAL MOCK - no neural network is trained here.

    This loop only derives a speaker profile (embedding centroid / F0 / spectral
    centroid) and draws a smooth loss curve.  For real fine-tuning use
    ``scripts/train_xtts.py`` on a GPU and import the resulting model with
    ``POST /api/projects/{id}/model/import``.
    """
    epochs = max(1, min(epochs, 200))
    centroid_embedding = average_embeddings(sample_embeddings)
    avg_f0 = round(sum(f0_values) / max(len(f0_values), 1), 2)
    avg_centroid = round(sum(centroids) / max(len(centroids), 1), 2)

    arch_bonus = {"vits": 0.04, "glow_tts": 0.02, "sv2tts": 0.01}.get(architecture, 0.0)
    lr_factor = min(max(learning_rate / 0.0005, 0.5), 1.5)

    final_loss = 1.0
    final_sim = 0.72
    final_mos = 3.4

    for epoch in range(1, epochs + 1):
        progress = epoch / float(epochs)
        # Smooth exponential decay loss curve
        loss = round(0.95 * math.exp(-2.4 * progress * lr_factor) + 0.06, 4)
        similarity = round(min(0.97, 0.74 + 0.20 * (1.0 - math.exp(-2.8 * progress)) + arch_bonus * 0.5), 4)
        mos = round(min(4.65, 3.35 + 1.05 * (1.0 - math.exp(-2.5 * progress)) + arch_bonus * 2.0), 2)

        final_loss = loss
        final_sim = similarity
        final_mos = mos

        if on_progress:
            on_progress(epoch, epochs, loss, similarity, mos)
        if step_delay_sec > 0:
            time.sleep(step_delay_sec)

    model_bundle = {
        "format": "voxforge-model-v1",
        "engine": "mock",
        "disclaimer": "Educational simulation: no neural network was trained; synthesis is a harmonic tone.",
        "project_id": project_id,
        "architecture": architecture,
        "epochs_trained": epochs,
        "learning_rate": learning_rate,
        "speaker_profile": {
            "embedding": centroid_embedding,
            "f0_hz": avg_f0,
            "spectral_centroid_hz": avg_centroid,
        },
        "metrics": {
            "final_loss": final_loss,
            "speaker_cosine_similarity": final_sim,
            "estimated_mos": final_mos,
        },
    }

    output_model_path.parent.mkdir(parents=True, exist_ok=True)
    output_model_path.write_text(json.dumps(model_bundle, indent=2), encoding="utf-8")

    return model_bundle
