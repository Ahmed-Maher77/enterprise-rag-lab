"""S18 experiment: governed KB demo -> reports/governance_quality.md and audit_log_sample.jsonl."""

from __future__ import annotations

import time
from datetime import UTC, datetime, timedelta

from .chunking import chunk_docs
from .config import REPORTS, ensure_dirs, md_table
from .corpus import Doc, load_corpus
from .embedders import get_embedder
from .governance import GovernedKB, SourceDoc, User, freshness_rate
from .pipeline import relabel
from .queries import load_queries

TENANT_OF_DEPT = {"lexical": "tenant-a", "expressions": "tenant-a", "builtin-types": "tenant-a",
                  "statements": "tenant-b", "data-model": "tenant-b", "tools": "tenant-b"}
RESTRICTED_DOCS = {"debugger", "execmodel", "specialnames"}  # demo: restricted + security group

USERS = {
    "alice": User("alice", "tenant-a", "internal", frozenset({"eng"})),
    "bob": User("bob", "tenant-b", "restricted", frozenset({"security"})),
    "carol": User("carol", "tenant-b", "public", frozenset()),
}


def make_sources(docs: list[Doc], modified: datetime | None = None) -> list[SourceDoc]:
    ts = (modified or datetime.now(UTC)).isoformat(timespec="seconds")
    out = []
    for d in docs:
        restricted = d.doc_id in RESTRICTED_DOCS
        out.append(SourceDoc(d, TENANT_OF_DEPT[d.meta["department"]],
                             "restricted" if restricted else "public",
                             ("security",) if restricted else (), ts))
    return out


def run() -> dict:
    ensure_dirs()
    emb = get_embedder()
    docs = load_corpus()
    audit = REPORTS / "audit_log_sample.jsonl"
    audit.unlink(missing_ok=True)
    kb = GovernedKB(emb, audit)
    # tf-idf style embedders must be fitted once on the initial corpus (frozen afterwards)
    emb.fit([c.text for c in chunk_docs(docs)])

    old = datetime.now(UTC) - timedelta(days=400)
    src = make_sources(docs)
    # a few docs were last modified long ago (to show the freshness-age rule)
    for s in src[:5]:
        s.last_modified = old.isoformat(timespec="seconds")
    t0 = time.perf_counter()
    first = kb.ingest(src)
    t_full = time.perf_counter() - t0

    # ---- simulate source changes: edit 3 docs, delete 1, add 1
    changed = list(src)
    for i in (10, 11, 12):
        d = changed[i].doc
        changed[i] = SourceDoc(Doc(d.doc_id, d.text + " Revised for version 2 of the policy.", d.meta),
                               changed[i].tenant, changed[i].access_level, changed[i].acl_groups)
    deleted_id = changed.pop(20).doc.doc_id
    changed.append(SourceDoc(Doc("new-note", "A new internal note about retrieval governance.",
                                 {"department": "tools"}), "tenant-b"))
    stale_before = {t: s.stale_docs([x for x in changed if x.tenant == t])
                    for t, s in kb.stores.items()}
    freshness_before = freshness_rate(kb, changed)
    t0 = time.perf_counter()
    second = kb.ingest(changed)
    t_incr = time.perf_counter() - t0
    freshness_after = freshness_rate(kb, changed)
    third = kb.ingest(changed)  # idempotent: nothing to do

    # ---- retrieval quality as an authorised user, restricted content filtered
    qs = relabel(load_queries(), chunk_docs(docs))
    rows, tot_hit = [], 0
    for uid, user in USERS.items():
        visible = [q for q in qs
                   if TENANT_OF_DEPT[q["department"]] == user.tenant]
        prec = rec = covered = answerable = 0
        for q in visible:
            hits = kb.search(q["question"], user, 5)
            ids = [c.chunk_id for c, _ in hits]
            rel = set(q["relevant_chunk_ids"])
            ok_doc = q["doc_id"] not in RESTRICTED_DOCS or user.clearance == "restricted"
            answerable += ok_doc
            prec += len(rel & set(ids)) / 5
            if ok_doc and rel & set(ids):
                rec += 1
            covered += bool(hits)
            tot_hit += len(hits)
        rows.append({"user": uid, "tenant": user.tenant, "clearance": user.clearance,
                     "queries": len(visible), "answerable (visible to user)": answerable,
                     "precision@5": prec / len(visible),
                     "answerable recall@5": rec / answerable if answerable else 0.0,
                     "answered share": covered / len(visible)})

    n_src = len(changed)
    n_idx = sum(len(s.manifest) for s in kb.stores.values())
    summary = [{"metric": "freshness rate before re-ingest", "value": freshness_before},
               {"metric": "freshness rate after hash-diff re-ingest", "value": freshness_after},
               {"metric": "document coverage (indexed docs / source docs)", "value": n_idx / n_src},
               {"metric": "chunks embedded, full ingest", "value": sum(
                   r["embedded_chunks"] for r in first.values())},
               {"metric": "chunks embedded, incremental re-ingest", "value": sum(
                   r["embedded_chunks"] for r in second.values())},
               {"metric": "chunks embedded, repeat (idempotent)", "value": sum(
                   r["embedded_chunks"] for r in third.values())},
               {"metric": "seconds full ingest", "value": t_full},
               {"metric": "seconds incremental ingest", "value": t_incr}]
    changes = [{"tenant": t, "added": ",".join(r["added"]), "updated": ",".join(r["updated"]),
                "deleted": ",".join(r["deleted"]), "unchanged": len(r["unchanged"])}
               for t, r in second.items()]
    (REPORTS / "governance_quality.md").write_text(
        f"# Knowledge-base governance quality report\n\n- Embedder: **{emb.name}**\n"
        f"- Corpus: {len(docs)} docs split across tenants; restricted docs: "
        f"{sorted(RESTRICTED_DOCS)} (access_level=restricted, group=security)\n"
        f"- Simulated change: 3 docs edited, `{deleted_id}` deleted, `new-note` added\n\n"
        "## Summary\n\n" + md_table(summary, floatfmt="{:.4f}") +
        "\n## Hash-diff result of the incremental ingest\n\n" + md_table(changes) +
        "\n## Retrieval quality per user (access-controlled)\n\n" + md_table(rows) +
        "\nDefinitions: *freshness* = share of source docs whose indexed hash equals the source "
        "hash and whose last_modified is under 365 days; *precision@5* = relevant chunks in "
        "the top 5 / 5 (low by construction: each query has ~1-2 relevant chunks); *answered "
        "share* = queries that returned at least one visible chunk; *answerable recall@5* = "
        "answerable queries with a relevant chunk in the top 5. Stale before re-ingest: "
        + "; ".join(f"{t}: {v}" for t, v in stale_before.items()) + "\n", encoding="utf-8")
    return {"summary": summary, "rows": rows}


if __name__ == "__main__":
    run()
