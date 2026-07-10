"""Tests for rag.pipeline.RAGPipeline.

Run with:   python -m pytest tests/test_rag_pipeline.py

No network, no database, no API key. Uses the same "second adapter" seam
`datastores` and `llm` ship for exactly this purpose: InMemoryPostgres and
InMemoryRedis stand in for the real stores, FakeProvider stands in for OpenAI.
A pipeline that behaves correctly against these behaves correctly against the
real adapters, because both sides of each seam honour the same interface.
"""

from __future__ import annotations

import pytest

from datastores import Datastores
from datastores.config import DatastoreConfig
from datastores.memory import InMemoryPostgres, InMemoryRedis
from llm import LLM
from llm.config import LLMConfig
from llm.fake import FakeProvider, _deterministic_vector

from rag.config import RAGConfig
from rag.pipeline import RAGPipeline
from rag.reranker import NullReranker

TABLE = "docs"
DIMENSIONS = 8


def _stores() -> Datastores:
    """A Datastores facade backed entirely by in-memory adapters."""
    stores = Datastores(DatastoreConfig())
    stores._postgres = InMemoryPostgres()
    stores._redis = InMemoryRedis(key_prefix="test")
    return stores


def _model(script: list) -> tuple[LLM, FakeProvider]:
    config = LLMConfig(provider="fake", model="fake-model", embed_model="fake-embed")
    provider = FakeProvider(script=script, embedding_dimensions=DIMENSIONS)
    return LLM(config, provider=provider), provider


def _seed_one_passage(stores: Datastores, question: str, content: str) -> None:
    """Seed a passage whose embedding equals the question's, so it is always
    the nearest neighbour regardless of what else is in the table."""
    stores.postgres.seed(
        TABLE,
        [{"id": 1, "content": content, "embedding": _deterministic_vector(question, DIMENSIONS)}],
    )


def test_ask_retrieves_and_generates_a_grounded_answer():
    stores = _stores()
    question = "What is the depreciation policy?"
    _seed_one_passage(stores, question, "Straight-line over 5 years.")
    model, provider = _model(["Straight-line over 5 years, per [1]."])
    pipeline = RAGPipeline(stores, model, RAGConfig(table=TABLE, rerank_k=2), reranker=NullReranker())

    result = pipeline.ask(question)

    assert result.from_cache is False
    assert result.answer == "Straight-line over 5 years, per [1]."
    assert [m.id for m in result.sources] == [1]
    assert len(provider.embed_calls) == 1
    assert provider.call_count == 1


def test_repeat_question_hits_cache_and_skips_retrieval_and_generation():
    stores = _stores()
    _seed_one_passage(stores, "same question?", "context")
    model, provider = _model(["first answer"])
    pipeline = RAGPipeline(stores, model, RAGConfig(table=TABLE), reranker=NullReranker())

    first = pipeline.ask("Same question?")
    second = pipeline.ask("  same question?  ")

    assert first.from_cache is False
    assert second.from_cache is True
    assert second.answer == first.answer
    assert second.sources == []
    assert provider.call_count == 1
    assert len(provider.embed_calls) == 1


def test_cache_history_caps_at_configured_size():
    stores = _stores()
    for i in range(12):
        _seed_one_passage(stores, f"question {i}", "context")
    model, _ = _model([f"answer {i}" for i in range(12)])
    pipeline = RAGPipeline(stores, model, RAGConfig(table=TABLE, cache_max_size=3), reranker=NullReranker())

    for i in range(12):
        pipeline.ask(f"question {i}")

    history = stores.redis.read_list("qa_history")
    assert [entry["question"] for entry in history] == ["question 9", "question 10", "question 11"]


def test_empty_question_raises_value_error():
    stores = _stores()
    model, _ = _model([])
    pipeline = RAGPipeline(stores, model, RAGConfig(table=TABLE))

    with pytest.raises(ValueError):
        pipeline.ask("   ")


def test_reranker_can_reorder_before_generation():
    stores = _stores()
    question = "find the right passage"
    stores.postgres.seed(
        TABLE,
        [
            {"id": 1, "content": "decoy", "embedding": _deterministic_vector(question, DIMENSIONS)},
            {"id": 2, "content": "target", "embedding": _deterministic_vector("unrelated", DIMENSIONS)},
        ],
    )
    model, _ = _model(["answer"])

    def reverse_reranker(_question, matches):
        return list(reversed(matches))

    pipeline = RAGPipeline(
        stores, model, RAGConfig(table=TABLE, retrieval_k=2, rerank_k=2), reranker=reverse_reranker
    )

    result = pipeline.ask(question)

    assert [m.id for m in result.sources] == [2, 1]
