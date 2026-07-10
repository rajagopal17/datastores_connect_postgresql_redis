"""Value types crossing the Datastores interface.

REQUIRES:   nothing (stdlib only)
PROVIDES:   Row, Match, Health, Distance
DELETE IF:  never. Every adapter returns these.

These are the vocabulary of the interface. An adapter may hold whatever it
likes internally, but what crosses the seam is one of these four types. Keeping
that set small is what lets a caller learn the interface once and use it against
Postgres, Supabase, or the in-memory fake without relearning anything.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

# A single result row. Deliberately a plain dict rather than a dataclass:
# callers select arbitrary columns, and we refuse to make them declare a type
# for every ad-hoc query.
Row = dict[str, Any]


class Distance(str, Enum):
    """How similarity is measured in a pgvector search.

    Callers name the *metric*. They never write the operator. This exists
    because the operator and the score formula must agree, and a caller who
    picks `<->` (L2) against an index built with `vector_cosine_ops` gets
    rankings that are wrong but plausible -- the query succeeds, the numbers
    look reasonable, and the retrieved chunks are subtly worse. Choosing by
    name makes that mismatch unwritable at the call site.

    Must match the operator class the index was built with:

        Distance.COSINE  <-> CREATE INDEX ... USING hnsw (v vector_cosine_ops)
        Distance.L2      <-> CREATE INDEX ... USING hnsw (v vector_l2_ops)
        Distance.INNER   <-> CREATE INDEX ... USING hnsw (v vector_ip_ops)

    If the metric and the index disagree, Postgres will not use the index --
    the query degrades to a sequential scan and stays *correct*. It just gets
    slow. Silent slowness is the failure mode; watch for it.
    """

    COSINE = "cosine"
    L2 = "l2"
    INNER = "inner"

    @property
    def operator(self) -> str:
        """The pgvector operator for this metric. Implementation detail."""
        return _OPERATOR[self]

    def score_from_distance(self, distance: float) -> float:
        """Convert a raw operator result into a similarity score.

        Higher is always more similar, whatever the metric. The operators do
        not agree on this among themselves -- cosine returns a distance in
        [0, 2], inner product returns a *negated* dot product -- so the
        conversion lives here rather than in each caller.
        """
        if self is Distance.COSINE:
            return 1.0 - distance
        if self is Distance.L2:
            # Unbounded below; no natural [0,1] mapping exists. Negating keeps
            # "higher is better" true without inventing a scale.
            return -distance
        # INNER: pgvector returns the negative inner product so that ascending
        # sort means most-similar-first. Undo the negation.
        return -distance


_OPERATOR: dict[Distance, str] = {
    Distance.COSINE: "<=>",
    Distance.L2: "<->",
    Distance.INNER: "<#>",
}


@dataclass(frozen=True)
class Match:
    """One result from a similarity search.

    `score` is always "higher is more similar". `distance` is the raw operator
    output, kept so callers can threshold in the metric's native units without
    reversing the score formula themselves.
    """

    id: Any
    content: str
    metadata: Row = field(default_factory=dict)
    score: float = 0.0
    distance: float = 0.0


@dataclass(frozen=True)
class Health:
    """Result of a liveness probe against one adapter.

    `ok=False` never raises -- health checks report, they don't throw. A
    caller wiring this to a /health endpoint wants a status code, not a
    traceback.
    """

    store: str
    ok: bool
    latency_ms: float
    detail: str = ""
