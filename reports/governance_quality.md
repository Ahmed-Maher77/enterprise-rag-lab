# Knowledge-base governance quality report

- Embedder: **all-MiniLM-L6-v2**
- Corpus: 78 docs split across tenants; restricted docs: ['debugger', 'execmodel', 'specialnames'] (access_level=restricted, group=security)
- Simulated change: 3 docs edited, `comparisons` deleted, `new-note` added

## Summary

| metric | value |
|---|---|
| freshness rate before re-ingest | 0.8846 |
| freshness rate after hash-diff re-ingest | 0.9359 |
| document coverage (indexed docs / source docs) | 1.0000 |
| chunks embedded, full ingest | 710 |
| chunks embedded, incremental re-ingest | 5 |
| chunks embedded, repeat (idempotent) | 0 |
| seconds full ingest | 93.5341 |
| seconds incremental ingest | 0.7665 |

## Hash-diff result of the incremental ingest

| tenant | added | updated | deleted | unchanged |
|---|---|---|---|---|
| tenant-a |  | bitwise,bltin-code-objects,bltin-ellipsis-object | comparisons | 36 |
| tenant-b | new-note |  |  | 38 |

## Retrieval quality per user (access-controlled)

| user | tenant | clearance | queries | answerable (visible to user) | precision@5 | answerable recall@5 | answered share |
|---|---|---|---|---|---|---|---|
| alice | tenant-a | internal | 34 | 34 | 0.1941 | 0.9706 | 1.0000 |
| bob | tenant-b | restricted | 29 | 29 | 0.1862 | 0.9310 | 1.0000 |
| carol | tenant-b | public | 29 | 29 | 0.1862 | 0.9310 | 1.0000 |

Definitions: *freshness* = share of source docs whose indexed hash equals the source hash and whose last_modified is under 365 days; *precision@5* = relevant chunks in the top 5 / 5 (low by construction: each query has ~1-2 relevant chunks); *answered share* = queries that returned at least one visible chunk; *answerable recall@5* = answerable queries with a relevant chunk in the top 5. Stale before re-ingest: tenant-a: ['bitwise', 'bltin-code-objects', 'bltin-ellipsis-object', 'comparisons']; tenant-b: ['new-note']
