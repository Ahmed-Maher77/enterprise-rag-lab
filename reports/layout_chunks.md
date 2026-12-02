# Layout-aware chunks (best parser per document)

Element types and table structure are preserved; tables are never split mid-row.

| file | parser | element_type | section | chars | preview |
|---|---|---|---|---|---|
| multicolumn.pdf | pymupdf | text | Quarterly Platform Reliability Review | 362 | The ingestion service processed forty million events during the quarte |
| multicolumn.pdf | pymupdf | text | Quarterly Platform Reliability Review | 360 | A second region will be added next quarter to satisfy the residency re |
| tables.pdf | pymupdf | text | Service Uptime Report | 80 | The table below lists the owner and measured uptime for each productio |
| tables.pdf | pymupdf | table | Service Uptime Report | 133 | | Service | Owner | Uptime | / |---|---|---| / | ingest | Platform | 9 |
| tables.pdf | pymupdf | table | Service Uptime Report | 87 | | Region | Nodes | Cost | / |---|---|---| / | eu-west | 12 | 4100 | /  |
| tables.pdf | pymupdf | text | Service Uptime Report | 70 | Regional capacity and monthly cost are summarised in the second table. |
| scanned.pdf | ocr-rapidocr | text |  | 231 | Scannedmemo:thearchivemigrationfinishedonscheduleand allboxeswere Veri |
| memo.docx | unstructured | text | Invoice Approval Policy | 72 | Invoices are approved by the department head before payment is release |
| memo.docx | unstructured | table | Invoice Approval Policy | 111 | | Step | Role | Days | / |---|---|---| / | Submit | Requester | 1 | /  |
| memo.docx | unstructured | text | Invoice Approval Policy | 64 | Late approvals are escalated to finance after five working days. |
| notes.html | unstructured | text | Release Notes | 77 | Release notes summarise changes shipped to the retrieval platform this |
| notes.html | unstructured | table | Release Notes | 111 | | Version | Date | Change | / |---|---|---| / | 1.2 | 2026-01-10 | Hyb |
| notes.html | unstructured | text | Release Notes | 65 | Breaking changes are announced two weeks before they take effect. |
