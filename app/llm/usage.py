from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Iterator

# Group id for the LLM call currently executing in this task.  The router
# reads it to attribute usage without changing the chat() signature every
# test double and provider implements.
_GROUP_ID: ContextVar[int | None] = ContextVar("llm_usage_group_id", default=None)


@contextmanager
def group_llm_scope(group_id: int | None) -> Iterator[None]:
    """Attribute LLM calls made in this block (and awaited in this task) to
    one group.  Nested scopes restore the outer group on exit."""
    if not group_id:
        yield
        return
    token = _GROUP_ID.set(int(group_id))
    try:
        yield
    finally:
        _GROUP_ID.reset(token)


def current_llm_group() -> int | None:
    return _GROUP_ID.get()
