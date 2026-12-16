"""Run the real ASGI app with a deterministic embedding model for E2E."""

from collections.abc import Iterable
from unittest.mock import patch

import numpy as np

from api.main import app as app


class CatalogEmbeddings:
    def encode(self, texts: Iterable[str], **_kwargs: object) -> np.ndarray:
        rows = list(texts)
        embeddings = np.zeros((len(rows), 384), dtype=np.float32)
        for row, text in enumerate(rows):
            embeddings[row, 1 if "garden" in text.lower() else 0] = 1.0
        return embeddings


patch("api.core.embeddings.get_model", return_value=CatalogEmbeddings()).start()
