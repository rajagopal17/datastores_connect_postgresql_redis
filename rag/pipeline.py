"""The query flow: embed -> pgvector retrieval -> rerank -> generate -> cache.

REQUIRES:   datastores.Datastores (postgres, read-only; redis), llm.LLM
PROVIDES:   RAGPipeline, Answer
DELETE IF:  never -- this is the module the rest of the project calls.

This pipeline never writes to Postgres. It calls exactly one PostgresStore
method, `search()`, which is SELECT-only by construction (see
datastores/postgres.py). Ingesting documents into the table is a separate,
deliberately absent concern -- this project only asks questions of data that
already exists there.

FLOW, per question:
    1. Redis cache lookup by exact normalised question text (rag/cache.py).
       Hit -> return immediately, no embedding call, no Postgres query.
    2. Embed the question (llm.LLM.embed).
    3. pgvector nearest-neighbour search over RAGConfig.retrieval_k candidates.
    4. Rerank down to RAGConfig.rerank_k (rag/reranker.py).
    5. Generate an answer grounded in only those passages (llm.LLM.chat).
    6. Cache the (question, answer) pair, capped at RAGConfig.cache_max_size.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

from datastores import Datastores, Distance, Match
from llm import LLM, Message

from .cache import QACache
from .config import RAGConfig

_SYSTEM_PROMPT = (
    "You answer questions using ONLY the numbered context passages provided. "
    "Cite the passages you rely on like [1] or [2]. "
    "If the context does not contain enough information to answer, say so "
    "plainly instead of guessing."
)

Reranker = Callable[[str, Sequence[Match]], list[Match]]


@dataclass(frozen=True)
class Answer:
    """The result of `RAGPipeline.ask`.

    `sources` is empty on a cache hit: the cached answer was already grounded
    when it was first generated, and re-fetching the same passages to display
    them again would defeat the point of skipping the retrieval call.
    """

    question: str
    answer: str
    sources: list[Match] = field(default_factory=list)
    from_cache: bool = False


class RAGPipeline:
    """Construct with already-open `Datastores` and `LLM` instances.

    The pipeline does not own their lifetime -- open and close them at the
    call site (a `with` block or a CLI's try/finally), same as any other
    consumer of those two facades. This keeps `RAGPipeline` trivial to test:
    swap in `InMemoryPostgres`/`InMemoryRedis` and a `FakeProvider` and no
    network or database is touched.
    """

    def __init__(
        self,
        stores: Datastores,
        model: LLM,
        config: RAGConfig,
        *,
        cache: QACache | None = None,
        reranker: Reranker | None = None,
    ) -> None:
        self._stores = stores
        self._model = model
        self._config = config
        self._cache = cache if cache is not None else QACache(stores.redis, max_size=config.cache_max_size)
        self._reranker = reranker

    def ask(self, question: str) -> Answer:
        """Answer one question. Raises ValueError on an empty question.

        Errors from `datastores` (ConnectionFailed, SchemaMismatch, QueryFailed)
        and `llm` (LLMExhausted, BudgetExceeded, CircuitOpen, ...) propagate
        unchanged -- this method adds no error handling of its own, so a
        caller who already knows those hierarchies does not have to learn a
        third one for the pipeline itself.
        """
        question = question.strip()
        if not question:
            raise ValueError("question must not be empty")

        cached = self._cache.get(question)
        if cached is not None:
            return Answer(question=question, answer=cached, from_cache=True)

        matches = self._retrieve(question)
        answer_text = self._generate(question, matches)
        self._cache.put(question, answer_text)
        return Answer(question=question, answer=answer_text, sources=matches)

    def _retrieve(self, question: str) -> list[Match]:
        [vector] = self._model.embed([question])
        matches = self._stores.postgres.search(
            self._config.table,
            vector,
            k=self._config.retrieval_k,
            metric=Distance.COSINE,
            vector_column=self._config.vector_column,
            id_column=self._config.id_column,
            content_column=self._config.content_column,
            metadata_column=self._config.metadata_column,
        )
        if self._reranker is not None:
            matches = self._reranker(question, matches)
        return matches[: self._config.rerank_k]

    def _generate(self, question: str, matches: Sequence[Match]) -> str:
        if not matches:
            context = "(no matching passages were found)"
        else:
            context = "\n\n".join(f"[{i}] {m.content}" for i, m in enumerate(matches, start=1))
        messages = [
            Message(role="system", content=_SYSTEM_PROMPT),
            Message(role="user", content=f"Context:\n{context}\n\nQuestion: {question}"),
        ]
        completion = self._model.chat(messages)
        return completion.text
