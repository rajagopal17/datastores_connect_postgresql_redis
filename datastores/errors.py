"""The exception hierarchy raised across the Datastores interface.

REQUIRES:   nothing (stdlib only)
PROVIDES:   DatastoreError and its subclasses
DELETE IF:  never.

Error modes are part of an interface. A caller who must read the implementation
to learn what can be raised is using an interface that hasn't been finished.

Every exception raised *out of* an adapter is one of these. Driver exceptions
(psycopg.OperationalError, redis.ConnectionError, ...) are caught at the seam
and re-raised as the matching type below, with the original attached via
`raise ... from exc`. That means a caller can swap Postgres for the in-memory
adapter without rewriting its `except` clauses -- which is the whole point of
the seam.
"""

from __future__ import annotations


class DatastoreError(Exception):
    """Base for everything this package raises. Catch this to catch it all."""


class ConfigError(DatastoreError):
    """Environment is missing or malformed.

    Raised only from `Datastores.from_env()`, never from a query. Carries
    *every* problem found, not just the first -- a developer fixing their .env
    should need one round trip, not five.
    """

    def __init__(self, problems: list[str]) -> None:
        self.problems = problems
        joined = "\n  - ".join(problems)
        super().__init__(f"datastore configuration is invalid:\n  - {joined}")


class ConnectionFailed(DatastoreError):
    """The store could not be reached, or the credentials were rejected.

    Retryable in principle. The adapters do not retry for you: a connection
    failure during a write is not safely retryable without knowing whether the
    write landed, and this module cannot know that. Retry at the call site,
    where the idempotency of the operation is known.
    """


class QueryFailed(DatastoreError):
    """The store rejected the statement, or it violated a constraint.

    Not retryable. The statement is wrong, or the data is. Fix one of them.
    """


class SchemaMismatch(DatastoreError):
    """The table does not have the shape the call assumed.

    Raised when a vector search names a column that doesn't exist, or when the
    stored vector dimension disagrees with the query embedding. This is its own
    type because it is almost always a configuration mistake -- pointing a
    retrieval module at last week's table -- rather than a bug in the SQL.
    """
