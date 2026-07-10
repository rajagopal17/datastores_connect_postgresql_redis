"""Command-line entrypoint for the RAG pipeline.

REQUIRES:   datastores/, llm/, rag/pipeline.py, a reachable Postgres + Redis
PROVIDES:   main()
DELETE IF:  the pipeline is only ever driven from another Python process --
            import RAGPipeline directly there instead.

Usage:
    python -m rag.cli "What is the depreciation policy for SAP TRM?"
    python -m rag.cli                       # interactive loop, blank line to exit
"""

from __future__ import annotations

import sys

# Windows consoles default to cp1252, which cannot encode most of the
# Unicode retrieved passages can legitimately contain (smart quotes, bullets,
# non-Latin text). Reconfigure rather than crash mid-answer on a print().
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")

from datastores import Datastores
from llm import LLM

from .config import RAGConfig
from .pipeline import Answer, RAGPipeline
from .reranker import FlashrankReranker, NullReranker


def _build_reranker():
    try:
        return FlashrankReranker()
    except ImportError:
        print("flashrank not installed; skipping the rerank stage.", file=sys.stderr)
        return NullReranker()


def _print_answer(result: Answer) -> None:
    tag = "[cache]" if result.from_cache else "[live]"
    print(f"\n{tag} {result.answer}\n")
    if result.sources:
        print("Sources:")
        for i, match in enumerate(result.sources, start=1):
            snippet = match.content[:120].replace("\n", " ")
            print(f"  [{i}] score={match.score:.3f}  {snippet!r}")


def main() -> None:
    config = RAGConfig.from_env()
    with Datastores.from_env() as stores, LLM.from_env() as model:
        pipeline = RAGPipeline(stores, model, config, reranker=_build_reranker())

        if len(sys.argv) > 1:
            _print_answer(pipeline.ask(" ".join(sys.argv[1:])))
            return

        print("RAG query CLI. Blank line or Ctrl+C to exit.")
        while True:
            try:
                question = input("> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not question:
                break
            _print_answer(pipeline.ask(question))


if __name__ == "__main__":
    main()
