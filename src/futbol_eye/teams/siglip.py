"""SigLIP crop embedder. Imports ``torch`` and ``transformers`` (``ml`` extra)."""

from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np
import torch
from numpy.typing import NDArray
from transformers import AutoImageProcessor, SiglipVisionModel

from futbol_eye.domain.types import FloatArray
from futbol_eye.teams.protocols import Embedder


class SiglipEmbedder(Embedder):
    """Embeds BGR crops with SigLIP's vision tower, on CPU.

    The embedding is the mean of `last_hidden_state` over the token axis (as in the
    Roboflow sports team classifier), not SigLIP's attention-pool `pooler_output`.
    Only the image processor is loaded: crops need no tokenizer.
    """

    def __init__(self, repo: str, revision: str | None, cache_dir: Path, batch_size: int) -> None:
        if batch_size < 1:
            msg = f"batch_size must be >= 1, got {batch_size}"
            raise ValueError(msg)
        self._batch_size = batch_size
        self._model = SiglipVisionModel.from_pretrained(
            repo, revision=revision, cache_dir=str(cache_dir)
        )
        self._model.eval()
        self._processor = AutoImageProcessor.from_pretrained(
            repo, revision=revision, cache_dir=str(cache_dir)
        )
        self._dim = int(self._model.config.hidden_size)

    def embed(self, crops: Sequence[NDArray[np.uint8]]) -> FloatArray:
        if len(crops) == 0:
            return np.zeros((0, self._dim), dtype=np.float64)
        batches: list[FloatArray] = []
        for start in range(0, len(crops), self._batch_size):
            batch = [
                cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                for crop in crops[start : start + self._batch_size]
            ]
            # Crops are (H, W, 3). Without the explicit format, transformers infers the
            # channel axis and reads a 1- or 3-px-tall crop as channels-first.
            inputs = self._processor(
                images=batch, return_tensors="pt", input_data_format="channels_last"
            )
            with torch.inference_mode():
                hidden = self._model(**inputs).last_hidden_state
            batches.append(hidden.mean(dim=1).cpu().numpy().astype(np.float64))
        return np.concatenate(batches, axis=0)
