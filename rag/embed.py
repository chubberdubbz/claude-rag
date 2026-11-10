"""Optional local embeddings (fastembed). Never blocks a search: loads in the background,
and if it can't load, search simply stays keyword-only."""
from __future__ import annotations

import threading


class Embedder:
    def __init__(self, mode="auto", model="BAAI/bge-small-en-v1.5", cache_dir=None):
        self.model = model
        self.cache_dir = cache_dir
        self.enabled = str(mode).strip().lower() not in ("off", "false", "no", "0", "none")
        self.error = None
        self._m = None
        self._load_lock = threading.Lock()
        self._run_lock = threading.Lock()
        self._warming = False

    @property
    def ready(self) -> bool:
        return self._m is not None

    def load(self) -> bool:
        """Load the model (blocking). Returns False if embeddings are off or unavailable."""
        if not self.enabled:
            return False
        with self._load_lock:
            if self._m is not None:
                return True
            try:
                import numpy  # noqa: F401
                from fastembed import TextEmbedding

                kwargs = {"cache_dir": str(self.cache_dir)} if self.cache_dir else {}
                self._m = TextEmbedding(self.model, **kwargs)
                return True
            except Exception as e:  # not installed, offline, bad model name...
                self.error = f"{type(e).__name__}: {e}"[:300]
                self.enabled = False
                return False

    def warm(self) -> None:
        """Start loading in a background thread (safe to call repeatedly)."""
        if self.enabled and not self.ready and not self._warming:
            self._warming = True
            threading.Thread(target=self.load, daemon=True).start()

    def embed(self, texts):
        """-> float32 array (n, dim), rows normalised to length 1."""
        import numpy as np

        with self._run_lock:
            v = np.asarray(list(self._m.embed(list(texts))), dtype=np.float32)
        norm = np.linalg.norm(v, axis=1, keepdims=True)
        norm[norm == 0] = 1
        return v / norm
