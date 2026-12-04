"""One process-wide lock around local model loading and inference.

The API serves requests on a thread pool, and the dashboard often sends two at once
(an answer plus the automatic critic run). PyTorch on Apple MPS is not safe to use
from two threads at the same time: concurrent FinBERT calls produced corrupted
indices ("index ... is out of bounds") and crashed the server. Requests now queue
for the model instead. Remote calls (the Hugging Face market endpoint) are not locked.
"""

from __future__ import annotations

import functools
import threading

MODEL_LOCK = threading.RLock()


def locked(fn):
    """Run ``fn`` while holding MODEL_LOCK (re-entrant, so nested calls are fine)."""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        with MODEL_LOCK:
            return fn(*args, **kwargs)

    return wrapper
