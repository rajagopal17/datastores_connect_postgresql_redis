"""Environment parsing for the RAG pipeline: which table, which columns, how much.

REQUIRES:   nothing beyond os.environ
PROVIDES:   RAGConfig
DELETE IF:  never. Table/column names and retrieval sizes live here, not
            scattered as literals through pipeline.py.

Read once, at `RAGConfig.from_env()`, same discipline as `datastores.config`
and `llm.config`: one place touches the environment, everything else takes a
dataclass.
"""

from __future__ import annotations

import os
from dataclasses import dataclass


def _int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    return int(raw) if raw else default


@dataclass(frozen=True)
class RAGConfig:
    """Retrieval and cache tuning.

    `retrieval_k` is the coarse pgvector recall size; `rerank_k` is how many of
    those survive reranking and get sent to the LLM as context. `retrieval_k`
    should be well above `rerank_k` -- reranking a list of 5 pulled from a
    coarse top-5 cannot recover a true match the first pass missed.
    """

    table: str
    vector_column: str = "embedding"
    id_column: str = "id"
    content_column: str = "content"
    metadata_column: str | None = "metadata"
    retrieval_k: int = 20
    rerank_k: int = 5
    cache_max_size: int = 10

    @classmethod
    def from_env(cls) -> "RAGConfig":
        """Raises ValueError if no table is configured.

        Falls back through RAG_TABLE -> PG_TABLE -> TABLE_NAME so this project's
        existing `.env` (which already names its table) does not need a new
        variable duplicating the same fact under a different name.
        """
        table = (
            os.environ.get("RAG_TABLE")
            or os.environ.get("PG_TABLE")
            or os.environ.get("TABLE_NAME")
        )
        if not table:
            raise ValueError(
                "No table configured for retrieval. Set RAG_TABLE (or PG_TABLE / "
                "TABLE_NAME) to the pgvector table to search."
            )
        metadata_column = os.environ.get("RAG_METADATA_COLUMN", "metadata")
        return cls(
            table=table,
            vector_column=os.environ.get("RAG_VECTOR_COLUMN", "embedding"),
            id_column=os.environ.get("RAG_ID_COLUMN", "id"),
            content_column=os.environ.get("RAG_CONTENT_COLUMN", "content"),
            metadata_column=metadata_column or None,
            retrieval_k=_int("RAG_RETRIEVAL_K", 20),
            rerank_k=_int("RAG_RERANK_K", 5),
            cache_max_size=_int("RAG_CACHE_MAX_SIZE", 10),
        )
