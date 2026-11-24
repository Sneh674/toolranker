"""Member B. Cross-encoder reranker (reads task + tool text together)."""
import sys
from .. import config


class CrossEncoderReranker:
    def __init__(self, model_name: str = config.RERANKER):
        from sentence_transformers import CrossEncoder
        self.model = CrossEncoder(model_name, max_length=256)

    def scores(self, query: str, texts: list[str]) -> list[float]:
        return self.model.predict([(query, t) for t in texts], batch_size=32).tolist()


def load_reranker():
    if config.RERANKER == "none":
        return None
    try:
        return CrossEncoderReranker()
    except Exception as e:  # no internet / no torch: pipeline keeps working without stage 2
        print(f"[rerank] disabled: {e}", file=sys.stderr)
        return None
