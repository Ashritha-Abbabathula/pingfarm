import numpy as np
import pytest

from pingfarm.rag import vector_index
from pingfarm.rag.vector_index import NumpyIndex


def unit_vectors(n, dim, seed):
    v = np.random.default_rng(seed).normal(size=(n, dim)).astype("float32")
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def test_numpy_index_returns_best_first():
    index = NumpyIndex(2)
    index.add(np.array([[1, 0], [0, 1], [0.6, 0.8]], dtype="float32"))
    scores, ids = index.search(np.array([[0, 1]], dtype="float32"), 2)
    assert ids[0].tolist() == [1, 2]
    assert scores[0][0] == pytest.approx(1.0)


@pytest.mark.skipif(vector_index.faiss is None, reason="FAISS cannot be loaded on this machine")
def test_numpy_index_matches_faiss():
    passages, queries = unit_vectors(200, 32, 0), unit_vectors(10, 32, 1)
    exact, fallback = vector_index.faiss.IndexFlatIP(32), NumpyIndex(32)
    exact.add(passages)
    fallback.add(passages)
    faiss_scores, faiss_ids = exact.search(queries, 5)
    numpy_scores, numpy_ids = fallback.search(queries, 5)
    assert (faiss_ids == numpy_ids).all()
    assert np.allclose(faiss_scores, numpy_scores, atol=1e-5)
