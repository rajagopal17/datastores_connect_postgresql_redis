"""Reranking stage: reorders pgvector matches by cross-encoder relevance.

REQUIRES:   flashrank (only for FlashrankReranker; ONNX, CPU, no torch)
PROVIDES:   FlashrankReranker, NullReranker
DELETE IF:  reranking is not wanted -- pass reranker=NullReranker() to
            RAGPipeline, or delete this file and inline a passthrough.

pgvector's cosine distance is a coarse first pass over the whole table. A
cross-encoder scores the (question, passage) pair directly and is far more
accurate at the top of the list, but too slow to run over an entire table --
hence two stages: broad recall in Postgres (`RAGConfig.retrieval_k`), precise
reordering here over only those candidates, truncated to `RAGConfig.rerank_k`.

Both classes share one call signature so `RAGPipeline` never has to know which
one it holds -- the same seam shape as `datastores` and `llm`.
"""

from __future__ import annotations

from typing import Sequence

from datastores import Match


class NullReranker:
    """Passes matches through unchanged, in pgvector distance order."""

    def __call__(self, question: str, matches: Sequence[Match]) -> list[Match]:
        return list(matches)


class FlashrankReranker:
    """Cross-encoder reranker backed by flashrank.

    Raises ImportError at construction, not at first call, if flashrank is not
    installed -- a misconfigured pipeline should fail at startup, not on the
    first question asked.
    """

    def __init__(self, model_name: str = "ms-marco-TinyBERT-L-2-v2") -> None:
        try:
            from flashrank import Ranker
        except ImportError as exc:
            raise ImportError(
                "FlashrankReranker requires flashrank. Install with:\n"
                "    pip install flashrank\n"
                "Or use NullReranker to skip reranking."
            ) from exc
        self._ranker = Ranker(model_name=model_name)

    def __call__(self, question: str, matches: Sequence[Match]) -> list[Match]:
        from flashrank import RerankRequest

        if not matches:
            return []
        passages = [{"id": i, "text": m.content} for i, m in enumerate(matches)]
        ranked = self._ranker.rerank(RerankRequest(query=question, passages=passages))
        by_id = dict(enumerate(matches))
        return [by_id[entry["id"]] for entry in ranked]
