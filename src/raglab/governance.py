"""S18: knowledge-base governance.

* versioned documents: sha256 content hash + integer version + last_modified in chunk metadata
* stale-content check: hash-diff against the manifest, re-ingest ONLY changed documents
* query-time access control: tenant namespace + clearance + group ACL applied as a metadata
  pre-filter (restricted chunks are masked out before ranking, never post-filtered)
* multi-tenant namespaces: one store per tenant; a user can only address their own namespace
* retrieval audit log (JSONL) and quality report (freshness, precision, coverage)
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from .chunking import Chunk, chunk_docs
from .corpus import Doc
from .embedders import Embedder
from .retrieval import tokenize

LEVELS = {"public": 0, "internal": 1, "restricted": 2}


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


@dataclass
class User:
    user_id: str
    tenant: str
    clearance: str = "public"
    groups: frozenset = frozenset()


@dataclass
class SourceDoc:
    """A document as seen by the source system (what the hash-diff compares against)."""
    doc: Doc
    tenant: str
    access_level: str = "public"
    acl_groups: tuple = ()
    last_modified: str = field(default_factory=now_iso)


class TenantStore:
    """One namespace: chunks + embeddings + manifest. Embeddings are kept per chunk so unchanged
    documents are never re-embedded."""

    def __init__(self, tenant: str, embedder: Embedder):
        self.tenant = tenant
        self.embedder = embedder
        self.chunks: dict[str, Chunk] = {}
        self.vecs: dict[str, np.ndarray] = {}
        self.manifest: dict[str, dict] = {}  # doc_id -> {hash, version, last_modified}
        self.embedded_total = 0
        self._bm25 = None
        self._order: list[str] = []

    # -- ingestion ---------------------------------------------------------
    def _drop(self, doc_id: str) -> None:
        for cid in [c for c, ch in self.chunks.items() if ch.doc_id == doc_id]:
            del self.chunks[cid], self.vecs[cid]

    def ingest(self, sources: list[SourceDoc]) -> dict:
        """Hash-diff ingest. Returns counts; only new/changed docs are chunked and embedded."""
        report = {"added": [], "updated": [], "unchanged": [], "deleted": [], "embedded_chunks": 0}
        seen = set()
        for s in sources:
            d = s.doc
            seen.add(d.doc_id)
            h = sha256(d.text)
            old = self.manifest.get(d.doc_id)
            if old and old["hash"] == h:
                report["unchanged"].append(d.doc_id)
                continue
            self._drop(d.doc_id)
            version = (old["version"] + 1) if old else 1
            meta = {"doc_id": d.doc_id, "tenant": s.tenant, "access_level": s.access_level,
                    "acl_groups": list(s.acl_groups), "content_hash": h, "version": version,
                    "last_modified": s.last_modified, "department": d.meta.get("department", "")}
            new = chunk_docs([Doc(d.doc_id, d.text, meta)])
            vecs = self.embedder.encode([c.text for c in new])
            for c, v in zip(new, vecs):
                self.chunks[c.chunk_id], self.vecs[c.chunk_id] = c, v
            report["embedded_chunks"] += len(new)
            self.embedded_total += len(new)
            self.manifest[d.doc_id] = {"hash": h, "version": version,
                                       "last_modified": s.last_modified}
            report["updated" if old else "added"].append(d.doc_id)
        for gone in [k for k in self.manifest if k not in seen]:
            self._drop(gone)
            del self.manifest[gone]
            report["deleted"].append(gone)
        self._order = list(self.chunks)
        self._bm25 = BM25Okapi([tokenize(self.chunks[c].text) for c in self._order]) \
            if self._order else None
        return report

    # -- staleness ---------------------------------------------------------
    def stale_docs(self, sources: list[SourceDoc]) -> list[str]:
        """Doc ids whose source hash differs from the indexed hash (or are missing/extra)."""
        src = {s.doc.doc_id: sha256(s.doc.text) for s in sources}
        stale = [k for k, h in src.items() if self.manifest.get(k, {}).get("hash") != h]
        return sorted(set(stale) | (set(self.manifest) - set(src)))

    # -- search with access control ---------------------------------------
    def allowed_mask(self, user: User) -> np.ndarray:
        def ok(c: Chunk) -> bool:
            if c.meta["tenant"] != user.tenant:
                return False
            if LEVELS[c.meta["access_level"]] > LEVELS[user.clearance]:
                return False
            acl = c.meta["acl_groups"]
            return not acl or bool(set(acl) & set(user.groups))

        return np.array([ok(self.chunks[c]) for c in self._order], dtype=bool)

    def search(self, query: str, user: User, k: int = 5, alpha: float = 0.5):
        if not self._order:
            return []
        mask = self.allowed_mask(user)  # pre-filter: masked chunks can never rank
        if not mask.any():
            return []
        d = np.stack([self.vecs[c] for c in self._order]) @ self.embedder.encode([query])[0]
        b = np.asarray(self._bm25.get_scores(tokenize(query)), dtype="float64")

        def mm(x):
            v = x[mask]
            return (x - v.min()) / (v.max() - v.min()) if v.max() > v.min() else np.zeros_like(x)

        s = np.where(mask, alpha * mm(d) + (1 - alpha) * mm(b), -np.inf)
        top = np.argsort(-s, kind="stable")[:min(k, int(mask.sum()))]
        return [(self.chunks[self._order[i]], float(s[i])) for i in top]


class GovernedKB:
    """Multi-tenant façade: namespaces are separate stores, every retrieval is audited."""

    def __init__(self, embedder: Embedder, audit_path: Path | None = None):
        self.embedder = embedder
        self.stores: dict[str, TenantStore] = {}
        self.audit_path = audit_path

    def ingest(self, sources: list[SourceDoc]) -> dict[str, dict]:
        by_tenant: dict[str, list[SourceDoc]] = {}
        for s in sources:
            by_tenant.setdefault(s.tenant, []).append(s)
        out = {}
        for t in set(by_tenant) | set(self.stores):
            store = self.stores.setdefault(t, TenantStore(t, self.embedder))
            out[t] = store.ingest(by_tenant.get(t, []))
        return out

    def search(self, query: str, user: User, k: int = 5):
        store = self.stores.get(user.tenant)
        hits = store.search(query, user, k) if store else []
        self._audit(query, user, hits)
        return hits

    def _audit(self, query, user, hits) -> None:
        if not self.audit_path:
            return
        rec = {"timestamp": now_iso(), "user": user.user_id, "tenant": user.tenant,
               "query": query, "chunk_ids": [c.chunk_id for c, _ in hits],
               "scores": [round(s, 4) for _, s in hits]}
        self.audit_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.audit_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")


def freshness_rate(kb: GovernedKB, sources: list[SourceDoc], max_age_days: float = 365.0,
                   now: datetime | None = None) -> float:
    """Share of source docs whose indexed copy matches the source hash AND is younger than
    ``max_age_days`` (by last_modified)."""
    now = now or datetime.now(UTC)
    fresh = 0
    for s in sources:
        m = kb.stores.get(s.tenant, TenantStore(s.tenant, kb.embedder)).manifest.get(s.doc.doc_id)
        if not m or m["hash"] != sha256(s.doc.text):
            continue
        age = (now - datetime.fromisoformat(m["last_modified"])).total_seconds() / 86400
        fresh += age <= max_age_days
    return fresh / len(sources) if sources else 1.0
