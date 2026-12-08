"""The vector index: FAISS, with a NumPy stand-in for machines where FAISS cannot load.

FAISS `IndexFlatIP` is an exact search: it takes the inner product of the query with every stored vector and
returns the best ones. The NumPy class below does the same sum, so the results match. It exists because
Windows Application Control sometimes blocks the FAISS DLL, and a blocked DLL should not stop the app.
"""
import logging

import numpy as np

log = logging.getLogger(__name__)

try:
    import faiss
except ImportError as error:
    faiss = None
    log.warning("FAISS could not be loaded (%s); using exact NumPy search instead", error)


class NumpyIndex:
    """Exact inner-product search with the same `add` and `search` calls as `faiss.IndexFlatIP`."""

    def __init__(self, dim: int):
        self.vectors = np.empty((0, dim), dtype="float32")

    def add(self, vectors: np.ndarray) -> None:
        self.vectors = np.vstack([self.vectors, np.asarray(vectors, dtype="float32")])

    def search(self, queries: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        scores = np.asarray(queries, dtype="float32") @ self.vectors.T
        ids = np.argsort(-scores, axis=1, kind="stable")[:, :k]
        return np.take_along_axis(scores, ids, axis=1), ids


def make_index(dim: int):
    return faiss.IndexFlatIP(dim) if faiss is not None else NumpyIndex(dim)


def backend() -> str:
    return "faiss" if faiss is not None else "numpy"
