# Knowledge-base governance runbook

Implementation: `src/raglab/governance.py`; demo and numbers: `reports/governance_quality.md`;
proof: `tests/test_governance.py`.

## 1. Document metadata contract
Every chunk carries: `doc_id`, `tenant`, `access_level` (public | internal | restricted),
`acl_groups`, `content_hash` (sha256 of the document text), `version` (starts at 1, +1 per
content or metadata change), `last_modified` (ISO-8601 UTC, supplied by the source system),
and `department`. Each store's manifest records both `content_hash` and a canonical metadata
fingerprint (`meta_hash` over `tenant`, `access_level`, `acl_groups`, `department`).
Invalid `access_level` values, malformed `acl_groups`, or blank `tenant` names are rejected at
ingest (`ValueError`) before mutating the store.

## 2. Routine operations
| Task | How | Frequency |
|---|---|---|
| Detect stale content | `TenantStore.stale_docs(sources)` (content + metadata fingerprint diff against manifest) | before every ingest; nightly report |
| Refresh | `GovernedKB.ingest(sources)` — only new/changed docs are embedded; metadata-only updates patch chunks in place; deleted sources are removed | on source change / nightly |
| Freshness KPI | `freshness_rate(kb, sources, max_age_days)` / `freshness_breakdown(...)` | daily; alert below the agreed target |
| Quality report | `python -m raglab.exp_governance` -> `reports/governance_quality.md` | weekly and after every embedder/chunking change |
| Retrieval regression | `pytest tests/test_regression_recall.py` | every PR |

## 3. Access control
- Authorisation is a **pre-filter**: tenant, clearance and group ACL are turned into a mask
  *before* ranking, so a restricted chunk can never be returned, even for a query that quotes it.
- A user addresses exactly one tenant namespace (`GovernedKB.search` picks the store from
  `user.tenant`). There is no cross-tenant query path.
- Grant/revoke: change `clearance`/`groups` in the identity provider; nothing in the index needs
  re-embedding.
- Document reclassification / metadata change: changing `access_level`, `acl_groups`, `tenant`, or
  `department` changes the canonical metadata fingerprint (`meta_hash`). Re-ingesting updates chunk
  metadata in place and bumps `version` **without re-embedding** when the document text is
  unchanged. Moving a document between tenants removes it from the old tenant store and ingests it
  into the new tenant store on the next `GovernedKB.ingest(sources)` call.
- Review `tests/test_governance.py` whenever the ACL logic changes; it must stay green.

## 4. Audit log
Every search appends one JSON line: `timestamp`, `user`, `tenant`, `clearance`, `groups`,
`filtered_out` (candidates removed by ACL/clearance pre-filters), `query`, `chunk_ids`, `scores`.
Ship the file to append-only storage; retain per policy (e.g. 13 months); restrict read access
(queries may contain sensitive text). Sample: `reports/audit_log_sample.jsonl`.

## 5. Incident playbooks
- **Restricted content exposed:** disable the affected tenant's search endpoint; query the audit
  log for the chunk ids to list affected users/time range; fix the metadata; re-ingest the
  document; add a regression test reproducing the leak; notify the data owner.
- **Stale answers reported:** run the stale-docs check; if the document is stale, re-ingest;
  if hash matches but content is wrong, the problem is the source, not the index.
- **Recall drops in CI:** compare against `data/baselines.json`; inspect which change (chunking,
  embedder, fusion) caused it; only update the baseline deliberately
  (`python -m raglab.exp_rag --baseline-only`) with reviewer sign-off.

## 6. Embedder / index migration
Vectors from different embedders are not comparable. Build a new versioned index offline, run
the labeled query set and the regression test, switch an alias, keep the old index for rollback
(see `reports/faiss_tuning.md` notes).

## 7. Limitations of this reference implementation
In-memory stores, no persistence, no real identity provider, hash-diff is per whole document
(no partial re-chunk), BM25 index is rebuilt on each ingest. Production systems need a
database-backed vector store with native metadata filtering.
