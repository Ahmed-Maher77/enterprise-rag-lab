"""S18 experiment: governed KB demo -> reports/governance_quality.md and audit_log_sample.jsonl."""

from __future__ import annotations

import time
from datetime import UTC, datetime, timedelta

from .chunking import Chunk, chunk_docs
from .config import REPORTS, ensure_dirs, md_table
from .corpus import Doc, load_corpus
from .embedders import get_embedder
from .governance import LEVELS, GovernedKB, SourceDoc, User, freshness_breakdown
from .pipeline import relabel
from .queries import load_queries, locate, relevant_chunks

TENANT_OF_DEPT = {"lexical": "tenant-a", "expressions": "tenant-a", "builtin-types": "tenant-a",
                  "statements": "tenant-b", "data-model": "tenant-b", "tools": "tenant-b"}
RESTRICTED_DOCS = {"debugger", "execmodel", "specialnames"}  # demo: restricted + security group

USERS = {
    "alice": User("alice", "tenant-a", "internal", frozenset({"eng"})),
    "bob": User("bob", "tenant-b", "restricted", frozenset({"security"})),
    "carol": User("carol", "tenant-b", "public", frozenset()),
}

RESTRICTED_QUERY_SPECS: list[tuple[str, str, str]] = [
    ("Which standard library module provides an interactive source-code debugger?",
     "debugger", "defines an interactive source code debugger for Python programs"),
    ("Does the pdb debugger support post-mortem debugging?",
     "debugger", "supports post-mortem debugging and can be called under program control"),
    ("What units of program text is a Python program built from?",
     "execmodel", "A Python program is constructed from code blocks."),
    ("Where is a Python code block executed?",
     "execmodel", "A code block is executed in an *execution frame*."),
    ("How does Python support operator overloading on user-defined classes?",
     "specialnames", "allowing classes to define their own behavior with respect to language operators"),
    ("What does setting a special method to None on a class signify?",
     "specialnames", "indicates that the corresponding operation is not available"),
]


def build_restricted_queries(docs: list[Doc], chunks: list[Chunk]) -> list[dict]:
    """Build labeled evaluation queries targeting the restricted documents."""
    dmap = {d.doc_id: d for d in docs}
    out = []
    for i, (q, doc_id, ev) in enumerate(RESTRICTED_QUERY_SPECS):
        span = locate(dmap[doc_id], ev)
        rel = relevant_chunks(chunks, doc_id, span)
        assert rel, f"no relevant chunk for restricted query {q}"
        out.append({
            "qid": f"r{i:03d}",
            "question": q,
            "doc_id": doc_id,
            "evidence": ev,
            "span": list(span),
            "department": dmap[doc_id].meta["department"],
            "relevant_chunk_ids": rel,
        })
    return out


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
    chunks = chunk_docs(docs)
    emb.fit([c.text for c in chunks])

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
    fb_before = freshness_breakdown(kb, changed)
    t0 = time.perf_counter()
    second = kb.ingest(changed)
    t_incr = time.perf_counter() - t0
    fb_after = freshness_breakdown(kb, changed)
    third = kb.ingest(changed)  # idempotent: nothing to do

    # ---- retrieval quality per user (includes restricted-doc queries in tenant-b)
    qs = relabel(load_queries(), chunks) + build_restricted_queries(docs, chunks)
    rows = []
    for uid, user in USERS.items():
        visible = [q for q in qs if TENANT_OF_DEPT[q["department"]] == user.tenant]
        prec = rec = answerable = restricted_n = restricted_rec = leaked_hits = 0
        can_see_restricted = (
            LEVELS["restricted"] <= LEVELS[user.clearance] and "security" in user.groups
        )
        for q in visible:
            hits = kb.search(q["question"], user, 5)
            ids = [c.chunk_id for c, _ in hits]
            rel = set(q["relevant_chunk_ids"])
            for c, _ in hits:
                acl = c.meta["acl_groups"]
                is_leak = (
                    c.meta["tenant"] != user.tenant
                    or LEVELS[c.meta["access_level"]] > LEVELS[user.clearance]
                    or (bool(acl) and not (set(acl) & set(user.groups)))
                )
                leaked_hits += int(is_leak)
            is_restricted = q["doc_id"] in RESTRICTED_DOCS
            ok_doc = (not is_restricted) or can_see_restricted
            answerable += int(ok_doc)
            prec += len(rel & set(ids)) / 5
            if ok_doc and (rel & set(ids)):
                rec += 1
            if is_restricted:
                restricted_n += 1
                if rel & set(ids):
                    restricted_rec += 1
        assert leaked_hits == 0, f"ACL leakage detected for user {uid}: {leaked_hits} chunks"
        rows.append({
            "user": uid,
            "tenant": user.tenant,
            "clearance": user.clearance,
            "queries": len(visible),
            "answerable (visible to user)": answerable,
            "restricted queries": restricted_n,
            "restricted recall@5": (
                f"{restricted_rec / restricted_n:.4f}" if restricted_n else "n/a"
            ),
            "answerable recall@5": rec / answerable if answerable else 0.0,
            "precision@5": prec / len(visible),
            "leakage count": leaked_hits,
        })

    summary = [
        {"metric": "freshness rate before re-ingest", "value": fb_before["freshness_rate"]},
        {"metric": "hash/metadata-stale rate before re-ingest",
         "value": fb_before["hash_stale_rate"]},
        {"metric": "age-stale rate (>365d) before re-ingest",
         "value": fb_before["age_stale_rate"]},
        {"metric": "freshness rate after hash-diff re-ingest",
         "value": fb_after["freshness_rate"]},
        {"metric": "hash/metadata-stale rate after re-ingest",
         "value": fb_after["hash_stale_rate"]},
        {"metric": "age-stale rate (>365d) after re-ingest",
         "value": fb_after["age_stale_rate"]},
        {"metric": "chunks embedded, full ingest", "value": sum(
            r["embedded_chunks"] for r in first.values())},
        {"metric": "chunks embedded, incremental re-ingest", "value": sum(
            r["embedded_chunks"] for r in second.values())},
        {"metric": "chunks embedded, repeat (idempotent)", "value": sum(
            r["embedded_chunks"] for r in third.values())},
        {"metric": "seconds full ingest", "value": t_full},
        {"metric": "seconds incremental ingest", "value": t_incr},
    ]
    changes = [{"tenant": t, "added": ",".join(r["added"]), "updated": ",".join(r["updated"]),
                "deleted": ",".join(r["deleted"]), "unchanged": len(r["unchanged"])}
               for t, r in second.items()]
    (REPORTS / "governance_quality.md").write_text(
        f"# Knowledge-base governance quality report\n\n- Embedder: **{emb.name}**\n"
        f"- Corpus: {len(docs)} docs split across tenants; restricted docs: "
        f"{sorted(RESTRICTED_DOCS)} (access_level=restricted, group=security)\n"
        f"- Queries: {len(qs)} ({len(qs) - len(RESTRICTED_QUERY_SPECS)} general + "
        f"{len(RESTRICTED_QUERY_SPECS)} targeting restricted docs)\n"
        f"- Simulated change: 3 docs edited, `{deleted_id}` deleted, `new-note` added\n\n"
        "## Summary\n\n" + md_table(summary, floatfmt="{:.4f}") +
        "\n## Hash-diff result of the incremental ingest\n\n" + md_table(changes) +
        "\n## Retrieval quality per user (access-controlled)\n\n" + md_table(rows) +
        "\nDefinitions: *freshness* = share of source docs that are neither hash/metadata-stale "
        "(content or ACL/tenant/department mismatch vs manifest) nor age-stale (`last_modified` > "
        "365 days); *restricted recall@5* = recall@5 on queries targeting restricted docs (`carol` "
        "with public clearance gets `0.0000`, while `bob` with restricted+security clearance "
        "retrieves them); *answerable recall@5* = recall@5 on queries permitted for the user; "
        "*precision@5* = relevant chunks in top 5 / 5; *leakage count* = returned chunks violating "
        "tenant, clearance, or group ACL (must be `0`). Stale before re-ingest: "
        + "; ".join(f"{t}: {v}" for t, v in stale_before.items()) + "\n", encoding="utf-8")
    return {"summary": summary, "rows": rows}


if __name__ == "__main__":
    run()
