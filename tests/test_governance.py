import json

import pytest

from raglab.chunking import chunk_docs
from raglab.corpus import Doc, load_corpus
from raglab.embedders import get_embedder
from raglab.exp_governance import RESTRICTED_DOCS, USERS, make_sources
from raglab.governance import GovernedKB, SourceDoc, freshness_rate, sha256


@pytest.fixture(scope="module")
def docs():
    return load_corpus()


def fresh_kb(docs, audit=None):
    emb = get_embedder("tfidf")
    emb.fit([c.text for c in chunk_docs(docs)])
    kb = GovernedKB(emb, audit)
    kb.ingest(make_sources(docs))
    return kb


def test_restricted_chunks_cannot_be_retrieved_by_unauthorised_users(docs):
    kb = fresh_kb(docs)
    restricted = [d for d in docs if d.doc_id in RESTRICTED_DOCS]
    carol = USERS["carol"]  # same tenant as restricted docs, public clearance, no groups
    for d in restricted:
        # adversarial query = verbatim text of the restricted document
        for q in (d.text[:200], d.text[300:500], f"{d.doc_id} {d.meta['title']}"):
            hits = kb.search(q, carol, k=50)
            assert hits, "carol should still see her permitted docs"
            assert all(c.meta["access_level"] != "restricted" for c, _ in hits)
            assert all(c.doc_id not in RESTRICTED_DOCS for c, _ in hits)
    # the authorised user can retrieve them
    bob = USERS["bob"]
    hits = kb.search(restricted[0].text[:200], bob, k=5)
    assert any(c.doc_id == restricted[0].doc_id for c, _ in hits)


def test_group_acl_blocks_even_with_sufficient_clearance(docs):
    kb = fresh_kb(docs)
    from raglab.governance import User
    no_group = User("dave", "tenant-b", "restricted", frozenset({"eng"}))
    hits = kb.search(next(d for d in docs if d.doc_id == "debugger").text[:200], no_group, k=50)
    assert all(c.doc_id not in RESTRICTED_DOCS for c, _ in hits)


def test_tenant_isolation(docs):
    kb = fresh_kb(docs)
    tenants = {u.tenant for u in USERS.values()}
    assert tenants == {"tenant-a", "tenant-b"} and set(kb.stores) == tenants
    alice = USERS["alice"]
    for d in docs[:40]:
        for c, _ in kb.search(d.text[:150], alice, k=20):
            assert c.meta["tenant"] == "tenant-a"
    assert all(c.meta["tenant"] == "tenant-a" for c in kb.stores["tenant-a"].chunks.values())


def test_hash_diff_reingests_only_changed(docs):
    kb = fresh_kb(docs)
    src = make_sources(docs)
    again = kb.ingest(src)
    assert all(r["embedded_chunks"] == 0 and not r["updated"] for r in again.values())

    d = src[5].doc
    tenant = src[5].tenant
    src[5] = SourceDoc(Doc(d.doc_id, d.text + " Amended.", d.meta), tenant, src[5].access_level,
                       src[5].acl_groups)
    stale = kb.stores[tenant].stale_docs([s for s in src if s.tenant == tenant])
    assert stale == [d.doc_id]
    assert freshness_rate(kb, src) < 1.0
    res = kb.ingest(src)
    assert res[tenant]["updated"] == [d.doc_id]
    expected = len(chunk_docs([Doc(d.doc_id, d.text + " Amended.", d.meta)]))
    assert sum(r["embedded_chunks"] for r in res.values()) == expected
    m = kb.stores[tenant].manifest[d.doc_id]
    assert m["version"] == 2 and m["hash"] == sha256(d.text + " Amended.")
    assert freshness_rate(kb, src) == 1.0
    chunk = next(c for c in kb.stores[tenant].chunks.values() if c.doc_id == d.doc_id)
    assert {"content_hash", "version", "last_modified"} <= set(chunk.meta)


def test_deleted_source_removed_from_index(docs):
    kb = fresh_kb(docs)
    src = make_sources(docs)
    gone = src.pop(0)
    res = kb.ingest(src)
    assert res[gone.tenant]["deleted"] == [gone.doc.doc_id]
    assert all(c.doc_id != gone.doc.doc_id for c in kb.stores[gone.tenant].chunks.values())


def test_audit_log_records_every_retrieval(docs, tmp_path):
    log = tmp_path / "audit.jsonl"
    kb = fresh_kb(docs, log)
    hits = kb.search("what does the pass statement do", USERS["alice"], k=3)
    kb.search("another query", USERS["carol"], k=3)
    lines = [json.loads(ln) for ln in log.read_text().splitlines()]
    assert len(lines) == 2
    rec = lines[0]
    assert set(rec) >= {"query", "user", "chunk_ids", "scores", "timestamp"}
    assert rec["user"] == "alice" and rec["chunk_ids"] == [c.chunk_id for c, _ in hits]
