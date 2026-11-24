"""Member B. Dense bi-encoder retrieval (bge-small by default), embeddings cached on disk."""
import hashlib
import numpy as np
from .. import config


class _TfidfEncoder:
    """Offline stand-in (TS_ENCODER=tfidf) so tests/CI run without model downloads."""
    def __init__(self, corpus):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.v = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit(corpus)

    def encode(self, texts, **_):
        X = self.v.transform(texts).toarray().astype(np.float32)
        return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-9)


class Dense:
    def __init__(self, texts: list[str], model_name: str = config.ENCODER, cache_dir=config.ART):
        self.is_tfidf = model_name == "tfidf"
        if self.is_tfidf:
            self.model = _TfidfEncoder(texts)
            self.emb = self.model.encode(texts)
            return
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name)
        key = hashlib.md5(("\n".join(texts) + model_name).encode()).hexdigest()[:12]
        path = cache_dir / f"emb_{key}.npy"
        if path.exists():
            self.emb = np.load(path)
        else:
            self.emb = self.model.encode(texts, batch_size=64, normalize_embeddings=True,
                                         show_progress_bar=True).astype(np.float32)
            np.save(path, self.emb)

    def scores(self, query: str) -> np.ndarray:
        q = query if self.is_tfidf else config.QUERY_PREFIX + query
        qv = self.model.encode([q], normalize_embeddings=True)[0]
        return self.emb @ qv          # cosine similarity (vectors are normalized)
