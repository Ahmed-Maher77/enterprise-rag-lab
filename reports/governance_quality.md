# Knowledge-base governance quality report

- Embedder: **all-MiniLM-L6-v2**
- Corpus: 78 docs split across tenants; restricted docs: ['debugger', 'execmodel', 'specialnames'] (access_level=restricted, group=security)
- Queries: 69 (63 general + 6 targeting restricted docs)
- Simulated change: 3 docs edited, `comparisons` deleted, `new-note` added

## Summary

| metric | value |
|---|---|
| freshness rate before re-ingest | 0.8846 |
| hash/metadata-stale rate before re-ingest | 0.0513 |
| age-stale rate (>365d) before re-ingest | 0.0641 |
| freshness rate after hash-diff re-ingest | 0.9359 |
| hash/metadata-stale rate after re-ingest | 0.0000 |
| age-stale rate (>365d) after re-ingest | 0.0641 |
| chunks embedded, full ingest | 710 |
| chunks embedded, incremental re-ingest | 5 |
| chunks embedded, repeat (idempotent) | 0 |
| seconds full ingest | 37.5791 |
| seconds incremental ingest | 0.4076 |

## Hash-diff result of the incremental ingest

| tenant | added | updated | deleted | unchanged |
|---|---|---|---|---|
| tenant-b | new-note |  |  | 38 |
| tenant-a |  | bitwise,bltin-code-objects,bltin-ellipsis-object | comparisons | 36 |

## Retrieval quality per user (access-controlled)

| user | tenant | clearance | queries | answerable (visible to user) | restricted queries | restricted recall@5 | answerable recall@5 | precision@5 | leakage count |
|---|---|---|---|---|---|---|---|---|---|
| alice | tenant-a | internal | 34 | 34 | 0 | n/a | 0.9706 | 0.1941 | 0 |
| bob | tenant-b | restricted | 35 | 35 | 6 | 1.0000 | 0.9429 | 0.1886 | 0 |
| carol | tenant-b | public | 35 | 29 | 6 | 0.0000 | 0.9310 | 0.1543 | 0 |

Definitions: *freshness* = share of source docs that are neither hash/metadata-stale (content or ACL/tenant/department mismatch vs manifest) nor age-stale (`last_modified` > 365 days); *restricted recall@5* = recall@5 on queries targeting restricted docs (`carol` with public clearance gets `0.0000`, while `bob` with restricted+security clearance retrieves them); *answerable recall@5* = recall@5 on queries permitted for the user; *precision@5* = relevant chunks in top 5 / 5; *leakage count* = returned chunks violating tenant, clearance, or group ACL (must be `0`). Stale before re-ingest: tenant-b: ['new-note']; tenant-a: ['bitwise', 'bltin-code-objects', 'bltin-ellipsis-object', 'comparisons']
