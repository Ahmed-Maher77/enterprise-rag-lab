"""S18: knowledge-base governance.

* versioned documents: sha256 content hash + canonical metadata fingerprint + integer version +
  last_modified in chunk metadata
* stale-content check: content + metadata fingerprint diff against the manifest; text changes
  re-embed, metadata-only changes update chunk metadata in place without re-embedding
* query-time access control: tenant namespace + clearance + group ACL applied as a metadata
  pre-filter (restricted chunks are masked out before ranking, never post-filtered)
* multi-tenant namespaces: one store per tenant; a user can only address their own namespace
* retrieval audit log (JSONL: clearance, groups, filtered_out) and quality report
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


def meta_hash(source: SourceDoc) -> str:
    """Canonical fingerprint over governance and routing metadata."""
    payload = {
        "tenant": source.tenant,
        "access_level": source.access_level,
        "acl_groups": sorted(set(source.acl_groups)),
        "department": source.doc.meta.get("department", ""),
    }
    return sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")))


def _validate_source(source: SourceDoc) -> None:
    if not isinstance(source.tenant, str):
        raise TypeError(f"Invalid tenant {source.tenant!r}: expected a string")
    if not source.tenant.strip():
        raise ValueError(f"Invalid tenant {source.tenant!r}: expected a non-empty string")
    if source.access_level not in LEVELS:
        allowed = ", ".join(sorted(LEVELS))
        raise ValueError(
            f"Unknown access_level {source.access_level!r} for doc {source.doc.doc_id!r}; "
            f"expected one of: {allowed}"
        )
    if isinstance(source.acl_groups, (str, bytes)) or not isinstance(
        source.acl_groups, (tuple, list, set, frozenset)
    ):
        raise TypeError(
            f"Invalid acl_groups {source.acl_groups!r} for doc {source.doc.doc_id!r}: "
            "expected a collection of group strings"
        )
    for g in source.acl_groups:
        if not isinstance(g, str):
            raise TypeError(
                f"Invalid ACL group {g!r} for doc {source.doc.doc_id!r}: "
                "expected strings"
            )
        if not g.strip():
            raise ValueError(
                f"Invalid ACL group {g!r} for doc {source.doc.doc_id!r}: "
                "expected non-empty strings"
            )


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
        self.manifest: dict[str, dict] = {}  # doc_id -> {hash, meta_hash, version, last_modified}
        self.embedded_total = 0
        self._bm25 = None
        self._order: list[str] = []

    # -- ingestion ---------------------------------------------------------
    def _drop(self, doc_id: str) -> None:
        for cid in [c for c, ch in self.chunks.items() if ch.doc_id == doc_id]:
            del self.chunks[cid], self.vecs[cid]

    def ingest(self, sources: list[SourceDoc]) -> dict:
        """Content + metadata diff ingest. Only new/text-changed docs are chunked and embedded;
        metadata-only changes update chunk metadata in place without re-embedding."""
        for s in sources:
            _validate_source(s)
            if s.tenant != self.tenant:
                raise ValueError(
                    f"Source doc {s.doc.doc_id!r} belongs to tenant {s.tenant!r}, "
                    f"expected {self.tenant!r}"
                )

        report = {"added": [], "updated": [], "unchanged": [], "deleted": [], "embedded_chunks": 0}
        seen = set()
        text_or_membership_changed = False
        for s in sources:
            d = s.doc
            seen.add(d.doc_id)
            h = sha256(d.text)
            mh = meta_hash(s)
            groups = sorted(set(s.acl_groups))
            old = self.manifest.get(d.doc_id)
            if old and old["hash"] == h and old.get("meta_hash") == mh:
                report["unchanged"].append(d.doc_id)
                continue
            if old and old["hash"] == h:
                version = old["version"] + 1
                dept = d.meta.get("department", "")
                for ch in self.chunks.values():
                    if ch.doc_id == d.doc_id:
                        ch.meta.update(
                            {
                                "tenant": s.tenant,
                                "access_level": s.access_level,
                                "acl_groups": list(groups),
                                "version": version,
                                "last_modified": s.last_modified,
                                "department": dept,
                            }
                        )
                self.manifest[d.doc_id] = {
                    "hash": h,
                    "meta_hash": mh,
                    "version": version,
                    "last_modified": s.last_modified,
                }
                report["updated"].append(d.doc_id)
                continue

            text_or_membership_changed = True
            self._drop(d.doc_id)
            version = (old["version"] + 1) if old else 1
            meta = {"doc_id": d.doc_id, "tenant": s.tenant, "access_level": s.access_level,
                    "acl_groups": groups, "content_hash": h, "version": version,
                    "last_modified": s.last_modified, "department": d.meta.get("department", "")}
            new = chunk_docs([Doc(d.doc_id, d.text, meta)])
            vecs = self.embedder.encode([c.text for c in new])
            for c, v in zip(new, vecs):
                self.chunks[c.chunk_id], self.vecs[c.chunk_id] = c, v
            report["embedded_chunks"] += len(new)
            self.embedded_total += len(new)
            self.manifest[d.doc_id] = {"hash": h, "meta_hash": mh, "version": version,
                                       "last_modified": s.last_modified}
            report["updated" if old else "added"].append(d.doc_id)
        for gone in [k for k in self.manifest if k not in seen]:
            text_or_membership_changed = True
            self._drop(gone)
            del self.manifest[gone]
            report["deleted"].append(gone)
        if text_or_membership_changed or self._bm25 is None:
            self._order = list(self.chunks)
            self._bm25 = BM25Okapi([tokenize(self.chunks[c].text) for c in self._order]) \
                if self._order else None
        return report

    # -- staleness ---------------------------------------------------------
    def stale_docs(self, sources: list[SourceDoc]) -> list[str]:
        """Doc ids whose content hash or metadata fingerprint differs from the manifest
        (or that are missing/extra)."""
        src = {s.doc.doc_id: (sha256(s.doc.text), meta_hash(s)) for s in sources}
        stale = [
            k for k, (h, mh) in src.items()
            if (self.manifest.get(k, {}).get("hash"), self.manifest.get(k, {}).get("meta_hash"))
            != (h, mh)
        ]
        return sorted(set(stale) | (set(self.manifest) - set(src)))

    # -- search with access control ---------------------------------------
    def allowed_mask(self, user: User) -> np.ndarray:
        if user.clearance not in LEVELS:
            allowed = ", ".join(sorted(LEVELS))
            raise ValueError(
                f"Unknown user clearance {user.clearance!r}; expected one of: {allowed}"
            )

        def ok(c: Chunk) -> bool:
            if c.meta["tenant"] != user.tenant:
                return False
            if LEVELS[c.meta["access_level"]] > LEVELS[user.clearance]:
                return False
            acl = c.meta["acl_groups"]
            return not acl or bool(set(acl) & set(user.groups))

        return np.array([ok(self.chunks[c]) for c in self._order], dtype=bool)

    def search_with_stats(self, query: str, user: User, k: int = 5, alpha: float = 0.5
                          ) -> tuple[list[tuple[Chunk, float]], int]:
        """Return ``(hits, filtered_out)`` where ``filtered_out`` is the candidate count masked."""
        if not self._order:
            return [], 0
        mask = self.allowed_mask(user)  # pre-filter: masked chunks can never rank
        filtered_out = len(self._order) - int(mask.sum())
        if not mask.any():
            return [], filtered_out
        d = np.stack([self.vecs[c] for c in self._order]) @ self.embedder.encode([query])[0]
        b = np.asarray(self._bm25.get_scores(tokenize(query)), dtype="float64")

        def mm(x):
            v = x[mask]
            return (x - v.min()) / (v.max() - v.min()) if v.max() > v.min() else np.zeros_like(x)

        s = np.where(mask, alpha * mm(d) + (1 - alpha) * mm(b), -np.inf)
        top = np.argsort(-s, kind="stable")[:min(k, int(mask.sum()))]
        return [(self.chunks[self._order[i]], float(s[i])) for i in top], filtered_out

    def search(self, query: str, user: User, k: int = 5, alpha: float = 0.5):
        return self.search_with_stats(query, user, k, alpha)[0]


class GovernedKB:
    """Multi-tenant façade: namespaces are separate stores, every retrieval is audited."""

    def __init__(self, embedder: Embedder, audit_path: Path | None = None):
        self.embedder = embedder
        self.stores: dict[str, TenantStore] = {}
        self.audit_path = audit_path

    def ingest(self, sources: list[SourceDoc]) -> dict[str, dict]:
        for s in sources:
            _validate_source(s)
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
        if store:
            hits, filtered_out = store.search_with_stats(query, user, k)
        else:
            hits, filtered_out = [], 0
        self._audit(query, user, hits, filtered_out)
        return hits

    def _audit(self, query, user, hits, filtered_out: int = 0) -> None:
        if not self.audit_path:
            return
        rec = {"timestamp": now_iso(), "user": user.user_id, "tenant": user.tenant,
               "clearance": user.clearance, "groups": sorted(user.groups),
               "filtered_out": filtered_out, "query": query,
               "chunk_ids": [c.chunk_id for c, _ in hits],
               "scores": [round(s, 4) for _, s in hits]}
        self.audit_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.audit_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")


def freshness_breakdown(kb: GovernedKB, sources: list[SourceDoc], max_age_days: float = 365.0,
                        now: datetime | None = None) -> dict:
    """Separate content/metadata staleness from age staleness (> ``max_age_days``)."""
    now = now or datetime.now(UTC)
    if not sources:
        return {
            "freshness_rate": 1.0,
            "hash_stale_rate": 0.0,
            "age_stale_rate": 0.0,
            "hash_stale_count": 0,
            "age_stale_count": 0,
        }
    fresh = hash_stale = age_stale = 0
    for s in sources:
        store = kb.stores.get(s.tenant)
        m = store.manifest.get(s.doc.doc_id) if store else None
        is_hash_stale = (
            not m
            or m["hash"] != sha256(s.doc.text)
            or m.get("meta_hash") != meta_hash(s)
        )
        last_mod = m["last_modified"] if m else s.last_modified
        age_days = (now - datetime.fromisoformat(last_mod)).total_seconds() / 86400
        is_age_stale = age_days > max_age_days
        hash_stale += int(is_hash_stale)
        age_stale += int(is_age_stale)
        fresh += int(not is_hash_stale and not is_age_stale)
    n = len(sources)
    return {
        "freshness_rate": fresh / n,
        "hash_stale_rate": hash_stale / n,
        "age_stale_rate": age_stale / n,
        "hash_stale_count": hash_stale,
        "age_stale_count": age_stale,
    }


def freshness_rate(kb: GovernedKB, sources: list[SourceDoc], max_age_days: float = 365.0,
                   now: datetime | None = None) -> float:
    """Share of source docs whose indexed content & metadata match the source AND are younger
    than ``max_age_days`` (by last_modified)."""
    return freshness_breakdown(kb, sources, max_age_days, now)["freshness_rate"]
