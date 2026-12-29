"""Regression test for concurrent PyLD use from the PyLD thread executor.

PyLD keeps module-level and per-ResolvedContext ``cachetools.LRUCache`` instances
that are not thread-safe. Without ``apply_pyld_monkeypatch``, these tests
reliably fail with ``KeyError``, ``RuntimeError: OrderedDict mutated during
iteration``, or ``JsonLdError`` raised from corrupted cache state.
"""

import asyncio
import collections
import sys

import pyld.resolved_context as resolved_context_mod
import pytest
from pyld import jsonld

from ....utils.threadsafelrucache import ThreadSafeLRUCache, apply_pyld_monkeypatch
from ..document_downloader import StaticCacheJsonLdDownloader
from ..pyld_util import _PYLD_EXECUTOR, run_sync

# Enough distinct contexts to keep all three caches evicting entries
NUM_CONTEXTS = 4 * max(
    jsonld.RESOLVED_CONTEXT_CACHE_MAX_SIZE, jsonld.INVERSE_CONTEXT_CACHE_MAX_SIZE
)
NUM_OPERATIONS = 2000
NUM_CHAINED_CONTEXTS = 4 * resolved_context_mod.MAX_ACTIVE_CONTEXTS
NUM_CHAINED_OPERATIONS = 240

_STATIC_CACHE = StaticCacheJsonLdDownloader().cache


def _context_url(index: int) -> str:
    return f"http://ctx.example/{index}"


def _local_loader(url: str, options: dict) -> dict:
    if url in _STATIC_CACHE:
        return _STATIC_CACHE[url]
    index = url.rsplit("/", 1)[1]
    return {
        "contentType": "application/ld+json",
        "contextUrl": None,
        "documentUrl": url,
        "document": {
            "@context": {
                f"p{index}": f"http://example.org/p{index}",
                "name": "http://schema.org/name",
            }
        },
    }


def _expand_and_compact(index: int) -> None:
    context = _context_url(index)
    doc = {"@context": context, f"p{index}": "x", "name": "n"}
    options = {"documentLoader": _local_loader}
    expanded = jsonld.expand(doc, options)
    compacted = jsonld.compact(expanded, context, options)
    assert compacted.get(f"p{index}") == "x", compacted


def _expand_and_compact_chained(index: int) -> None:
    context = [
        "https://www.w3.org/2018/credentials/v1",
        _context_url(index),
        "https://w3id.org/security/bbs/v1",
    ]
    doc = {
        "@context": context,
        "type": ["VerifiableCredential"],
        "issuer": "did:example:123",
        "issuanceDate": "2026-01-01T00:00:00Z",
        "credentialSubject": {"id": "did:example:456", f"p{index}": "x"},
    }
    options = {"documentLoader": _local_loader}
    expanded = jsonld.expand(doc, options)
    compacted = jsonld.compact(expanded, context, options)
    assert compacted["credentialSubject"].get(f"p{index}") == "x", compacted


@pytest.fixture
def patched_pyld_caches(monkeypatch):
    # Registering the current caches makes monkeypatch restore them afterwards
    monkeypatch.setattr(jsonld, "_resolved_context_cache", jsonld._resolved_context_cache)
    monkeypatch.setattr(jsonld, "_inverse_context_cache", jsonld._inverse_context_cache)
    monkeypatch.setattr(
        resolved_context_mod.ResolvedContext,
        "__init__",
        resolved_context_mod.ResolvedContext.__init__,
    )
    apply_pyld_monkeypatch()
    yield


@pytest.fixture
def fast_thread_switching():
    # Switch threads very often so cache races show up within a short run
    original = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    yield
    sys.setswitchinterval(original)


def test_monkeypatch_wraps_caches_once(patched_pyld_caches):
    resolved = jsonld._resolved_context_cache
    inverse = jsonld._inverse_context_cache
    init_fn = resolved_context_mod.ResolvedContext.__init__
    assert isinstance(resolved, ThreadSafeLRUCache)
    assert isinstance(inverse, ThreadSafeLRUCache)
    assert isinstance(resolved_context_mod.ResolvedContext({}).cache, ThreadSafeLRUCache)

    apply_pyld_monkeypatch()

    assert jsonld._resolved_context_cache is resolved
    assert jsonld._inverse_context_cache is inverse
    assert resolved_context_mod.ResolvedContext.__init__ is init_fn


async def test_concurrent_pyld_operations(patched_pyld_caches, fast_thread_switching):
    assert _PYLD_EXECUTOR._max_workers > 1, "test requires a multi-threaded executor"

    results = await asyncio.gather(
        *(run_sync(_expand_and_compact, i % NUM_CONTEXTS) for i in range(NUM_OPERATIONS)),
        return_exceptions=True,
    )

    errors = collections.Counter(
        f"{type(r).__name__}: {r}"[:120] for r in results if isinstance(r, Exception)
    )
    assert not errors, (
        f"{sum(errors.values())} of {NUM_OPERATIONS} concurrent PyLD operations "
        f"failed: {errors.most_common(3)}"
    )


async def test_concurrent_chained_context_pyld_operations(
    patched_pyld_caches, fast_thread_switching
):
    assert _PYLD_EXECUTOR._max_workers > 1, "test requires a multi-threaded executor"

    results = await asyncio.gather(
        *(
            run_sync(_expand_and_compact_chained, i % NUM_CHAINED_CONTEXTS)
            for i in range(NUM_CHAINED_OPERATIONS)
        ),
        return_exceptions=True,
    )

    errors = collections.Counter(
        f"{type(r).__name__}: {r}"[:120] for r in results if isinstance(r, Exception)
    )
    assert not errors, (
        f"{sum(errors.values())} of {NUM_CHAINED_OPERATIONS} concurrent chained PyLD "
        f"operations failed: {errors.most_common(3)}"
    )
