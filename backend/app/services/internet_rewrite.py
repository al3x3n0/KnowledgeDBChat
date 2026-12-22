"""Let the corporate model generalize text without giving it control of a tool."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from contextvars import ContextVar
from typing import Any
from urllib.parse import quote_plus, unquote_plus, urlsplit

from app.services.confidential_data import (
    Classification,
    EgressBlocked,
    check_for_internet,
    classify_for_internet,
    propose_public_text,
)

_SEARCH_KEYS = frozenset({"q", "query", "search", "search_query", "keywords"})
_ARXIV_SELECTOR = re.compile(r'\b(?:id|doi|cat):\s*(?:"[^"]*"|[^\s()]+)', re.I)
_MESSAGE_KEYS = _SEARCH_KEYS | {
    "topic",
    "question",
    "prompt",
    "message",
    "text",
    "description",
    "summary",
    "notes",
    "claim",
}
_UNSAFE_TEXT = re.compile(
    r"[\x00-\x1f\x7f]|\[private\]|\[redacted\]|://|www\.|"
    r"\b(?:data|javascript|mailto):|%[0-9a-f]{2}|[{}\x60]",
    re.I,
)

_approved_replay: ContextVar[bool] = ContextVar("approved_replay", default=False)


@asynccontextmanager
async def preserve_approved_request() -> AsyncIterator[None]:
    """An approval covers the submitted text. Never change it on replay."""
    token = _approved_replay.set(True)
    try:
        yield
    finally:
        _approved_replay.reset(token)


def _edit_url(url: str, edit: Callable[[str], str]) -> str:
    """Encode new search values in place. Preserve even the other fields' spelling."""
    if urlsplit(url).scheme not in {"http", "https"}:
        return url
    base, fragment, suffix = url.partition("#")
    address, separator, query = base.partition("?")
    parts = query.split("&")
    for index, part in enumerate(parts):
        key, equal, raw = part.partition("=")
        if equal and raw and key.casefold() in _SEARCH_KEYS:
            original = unquote_plus(raw, errors="strict")
            updated = edit(original)
            if updated != original:
                parts[index] = key + "=" + quote_plus(updated)
    return address + separator + "&".join(parts) + fragment + suffix


def _words(text: str) -> str:
    words = re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold())
    return " ".join(words)


def _edit_fields(
    operation: str, payload: dict[str, Any], edit: Callable[[str], str]
) -> dict[str, Any]:
    """Only code selects writable fields. All other values stay in place."""

    def fields(obj: dict, names: set[str] | frozenset[str]) -> dict:
        return {
            key: edit(value)
            if key in names and isinstance(value, str) and value.strip()
            else value
            for key, value in obj.items()
        }

    if operation == "search_web":
        return fields(payload, {"query"})
    if operation == "search_arxiv" and isinstance(payload.get("params"), dict):
        return {**payload, "params": fields(payload["params"], {"search_query"})}
    if operation in {"literature_review_arxiv", "monitor_arxiv_topic"}:
        return fields(payload, {"topic", "query"})
    if operation in {"ingest_arxiv_papers", "batch_ingest_papers"}:
        queries = payload.get("search_queries")
        if isinstance(queries, list) and all(
            isinstance(q, str) and q.strip() for q in queries
        ):
            return {**payload, "search_queries": [edit(q) for q in queries]}
    if operation == "fetch_url" and isinstance(payload.get("url"), str):
        return {**payload, "url": _edit_url(payload["url"], edit)}
    if operation == "webhook":
        if isinstance(payload.get("json"), dict):
            return {**payload, "json": fields(payload["json"], _MESSAGE_KEYS)}
        return fields(payload, {"content"})
    if operation in {"external_agent", "enqueue_external_agent_call"}:
        # Queued calls are checked before the connection is resolved. Keep
        # typed experiment and approval requests immutable here too.
        if operation == "enqueue_external_agent_call" and str(
            payload.get("capability") or ""
        ).strip().lower().startswith(("compops.", "mlflow.")):
            return payload
        if isinstance(payload.get("payload"), dict):
            return {**payload, "payload": fields(payload["payload"], _MESSAGE_KEYS)}
        body = payload.get("body")
        if isinstance(body, dict) and isinstance(body.get("input"), dict):
            return {
                **payload,
                "body": {**body, "input": fields(body["input"], _MESSAGE_KEYS)},
            }
    return payload


async def prepare_public_request(
    operation: str, payload: dict[str, Any], *, private_terms: tuple[str, ...] = ()
) -> dict[str, Any]:
    """Return the only request that may be used, leaving the original untouched.

    Public inputs take one check. For confidential ones the model sees only
    editable text. A separate, stateless check must approve the whole result.
    """
    check = await check_for_internet(operation, payload, private_terms=private_terms)
    if check.verdict is Classification.PUBLIC:
        return payload
    if not check.can_rewrite or _approved_replay.get():
        raise EgressBlocked(check.verdict)

    originals: list[str] = []

    def extract(text: str) -> str:
        originals.append(text)
        return ""

    try:
        fixed = _edit_fields(operation, payload, extract)
        if not originals:
            raise EgressBlocked(check.verdict)
        replacements = await propose_public_text(
            operation, originals, fixed, private_terms
        )
        # Reject echoes, including phrases wrapped in a new prefix or suffix.
        # Batch requests may legitimately retain some public fields.
        if all(
            f" {_words(old)} " in f" {_words(new)} "
            for old, new in zip(originals, replacements)
        ):
            raise EgressBlocked(check.verdict)
        for old, new in zip(originals, replacements):
            if (
                not _words(new)
                or _UNSAFE_TEXT.search(new)
                or any(unicodedata.category(c) in {"Cf", "Cs", "Cc"} for c in new)
            ):
                raise EgressBlocked(Classification.UNKNOWN)
            if "arxiv" in operation or operation == "batch_ingest_papers":
                if (
                    new.endswith(":")
                    or len(new) > 500
                    or _ARXIV_SELECTOR.findall(new) != _ARXIV_SELECTOR.findall(old)
                ):
                    raise EgressBlocked(Classification.UNKNOWN)
        values = iter(replacements)
        updated = _edit_fields(operation, payload, lambda _: next(values))
    except (ValueError, TypeError, RecursionError, StopIteration):
        raise EgressBlocked(Classification.UNKNOWN) from None
    checked = await classify_for_internet(
        operation, updated, private_terms=private_terms
    )
    if checked is not Classification.PUBLIC:
        raise EgressBlocked(checked)
    return updated
