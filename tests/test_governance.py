import json

import pytest

from raglab.chunking import chunk_docs
from raglab.corpus import Doc, load_corpus
from raglab.embedders import get_embedder
from raglab.exp_governance import RESTRICTED_DOCS, USERS, make_sources
from raglab.governance import (
    GovernedKB,
    SourceDoc,
    User,
    freshness_breakdown,
    freshness_rate,
    sha256,
)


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
    kb.search("debugger pdb", USERS["carol"], k=3)
    kb.search("debugger pdb", USERS["bob"], k=3)
    lines = [json.loads(ln) for ln in log.read_text().splitlines()]
    assert len(lines) == 3
    rec = lines[0]
    assert set(rec) >= {
        "query",
        "user",
        "tenant",
        "clearance",
        "groups",
        "filtered_out",
        "chunk_ids",
        "scores",
        "timestamp",
    }
    assert rec["user"] == "alice"
    assert rec["clearance"] == "internal"
    assert rec["groups"] == ["eng"]
    assert rec["filtered_out"] == 0
    assert rec["chunk_ids"] == [c.chunk_id for c, _ in hits]
    # carol (public, no groups) has restricted chunks in tenant-b filtered out; bob does not
    assert lines[1]["clearance"] == "public" and lines[1]["groups"] == []
    assert lines[1]["filtered_out"] > 0
    assert lines[2]["clearance"] == "restricted" and lines[2]["groups"] == ["security"]
    assert lines[2]["filtered_out"] == 0


def test_reclassify_public_to_restricted_without_text_change(docs):
    kb = fresh_kb(docs)
    src = make_sources(docs)
    idx = next(i for i, s in enumerate(src) if s.tenant == "tenant-b" and s.access_level == "public")
    target = src[idx]
    did = target.doc.doc_id
    before_embedded = kb.stores["tenant-b"].embedded_total

    # Public user carol can retrieve the doc initially
    assert any(c.doc_id == did for c, _ in kb.search(target.doc.text[:200], USERS["carol"], k=20))

    # Reclassify to restricted + security group with identical text
    src[idx] = SourceDoc(
        Doc(did, target.doc.text, target.doc.meta),
        target.tenant,
        access_level="restricted",
        acl_groups=("security",),
    )
    assert kb.stores["tenant-b"].stale_docs([s for s in src if s.tenant == "tenant-b"]) == [did]
    fb = freshness_breakdown(kb, src)
    assert fb["hash_stale_count"] == 1
    assert freshness_rate(kb, src) < 1.0

    res = kb.ingest(src)
    assert res["tenant-b"]["updated"] == [did]
    assert res["tenant-b"]["embedded_chunks"] == 0
    assert kb.stores["tenant-b"].embedded_total == before_embedded
    assert kb.stores["tenant-b"].manifest[did]["version"] == 2
    assert freshness_rate(kb, src) == 1.0

    # Chunk metadata updated in place and public user can no longer retrieve it
    chunks = [c for c in kb.stores["tenant-b"].chunks.values() if c.doc_id == did]
    assert chunks and all(
        c.meta["access_level"] == "restricted" and c.meta["acl_groups"] == ["security"]
        for c in chunks
    )
    assert all(c.doc_id != did for c, _ in kb.search(target.doc.text[:200], USERS["carol"], k=50))
    assert any(c.doc_id == did for c, _ in kb.search(target.doc.text[:200], USERS["bob"], k=10))

    # Department metadata-only change also updates in place without re-embedding
    src[idx] = SourceDoc(
        Doc(did, target.doc.text, {**target.doc.meta, "department": "tools"}),
        target.tenant,
        access_level="restricted",
        acl_groups=("security",),
    )
    res2 = kb.ingest(src)
    assert res2["tenant-b"]["updated"] == [did]
    assert res2["tenant-b"]["embedded_chunks"] == 0
    assert kb.stores["tenant-b"].manifest[did]["version"] == 3


def test_invalid_access_level_and_acl_rejected_at_ingest(docs):
    kb = fresh_kb(docs)
    base_src = make_sources(docs[:3])
    bad_level = SourceDoc(Doc("bad-1", "text", {"department": "lexical"}), "tenant-a", "top-secret")
    with pytest.raises(ValueError, match="access_level"):
        kb.ingest([*base_src, bad_level])
    assert "bad-1" not in kb.stores["tenant-a"].manifest

    bad_acl_type = SourceDoc(
        Doc("bad-2", "text", {"department": "lexical"}), "tenant-a", "public", "security"
    )
    with pytest.raises(TypeError, match="acl_groups"):
        kb.ingest([bad_acl_type])

    bad_acl_elem = SourceDoc(
        Doc("bad-3", "text", {"department": "lexical"}), "tenant-a", "public", ("",)
    )
    with pytest.raises(ValueError, match="ACL group"):
        kb.ingest([bad_acl_elem])

    bad_tenant = SourceDoc(Doc("bad-4", "text", {"department": "lexical"}), "  ", "public")
    with pytest.raises(ValueError, match="tenant"):
        kb.ingest([bad_tenant])


def test_renamed_doc_replaces_old_id(docs):
    kb = fresh_kb(docs)
    src = make_sources(docs)
    old = src[0]
    old_id = old.doc.doc_id
    src[0] = SourceDoc(
        Doc(f"{old_id}-renamed", old.doc.text, old.doc.meta),
        old.tenant,
        old.access_level,
        old.acl_groups,
    )
    res = kb.ingest(src)
    assert res[old.tenant]["deleted"] == [old_id]
    assert res[old.tenant]["added"] == [f"{old_id}-renamed"]
    assert old_id not in kb.stores[old.tenant].manifest
    assert f"{old_id}-renamed" in kb.stores[old.tenant].manifest
    assert all(c.doc_id != old_id for c in kb.stores[old.tenant].chunks.values())


def test_doc_moved_between_tenants(docs):
    kb = fresh_kb(docs)
    src = make_sources(docs)
    idx = next(i for i, s in enumerate(src) if s.tenant == "tenant-a")
    moved = src[idx]
    did = moved.doc.doc_id
    src[idx] = SourceDoc(
        Doc(did, moved.doc.text, moved.doc.meta),
        "tenant-b",
        moved.access_level,
        moved.acl_groups,
    )
    res = kb.ingest(src)
    assert res["tenant-a"]["deleted"] == [did]
    assert res["tenant-b"]["added"] == [did]
    assert all(c.doc_id != did for c, _ in kb.search(moved.doc.text[:200], USERS["alice"], k=50))
    assert any(c.doc_id == did for c, _ in kb.search(moved.doc.text[:200], USERS["bob"], k=20))


def test_unknown_tenant_search_returns_empty_and_audits(docs, tmp_path):
    log = tmp_path / "audit.jsonl"
    kb = fresh_kb(docs, log)
    stranger = User("eve", "tenant-unknown", "restricted", frozenset({"security"}))
    hits = kb.search("anything", stranger, k=5)
    assert hits == []
    lines = [json.loads(ln) for ln in log.read_text().splitlines()]
    assert len(lines) == 1
    assert lines[0]["tenant"] == "tenant-unknown"
    assert lines[0]["filtered_out"] == 0
    assert lines[0]["chunk_ids"] == []
