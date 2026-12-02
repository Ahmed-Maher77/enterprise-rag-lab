# Layout-aware chunks (best parser per document)

Element types and table structure are preserved; tables are never split mid-row.

| file | parser | element_type | section | chars | preview |
|---|---|---|---|---|---|
| multicolumn.pdf | pymupdf | text | Quarterly Platform Reliability Review | 362 | The ingestion service processed forty million events during the quarte |
| multicolumn.pdf | pymupdf | text | Quarterly Platform Reliability Review | 360 | A second region will be added next quarter to satisfy the residency re |
| tables.pdf | pdfplumber | table |  | 133 | | Service | Owner | Uptime | / |---|---|---| / | ingest | Platform | 9 |
| tables.pdf | pdfplumber | table |  | 87 | | Region | Nodes | Cost | / |---|---|---| / | eu-west | 12 | 4100 | /  |
| tables.pdf | pdfplumber | text |  | 311 | Service Uptime Report The table below lists the owner and measured upt |
| scanned.pdf | ocr-rapidocr | text |  | 231 | Scannedmemo:thearchivemigrationfinishedonscheduleand allboxeswere Veri |
| memo.docx | python-docx (native) | text | Invoice Approval Policy | 72 | Invoices are approved by the department head before payment is release |
| memo.docx | python-docx (native) | table | Invoice Approval Policy | 111 | | Step | Role | Days | / |---|---|---| / | Submit | Requester | 1 | /  |
| memo.docx | python-docx (native) | text | Invoice Approval Policy | 64 | Late approvals are escalated to finance after five working days. |
| notes.html | bs4 (native html) | text | Release Notes | 77 | Release notes summarise changes shipped to the retrieval platform this |
| notes.html | bs4 (native html) | table | Release Notes | 111 | | Version | Date | Change | / |---|---|---| / | 1.2 | 2026-01-10 | Hyb |
| notes.html | bs4 (native html) | text | Release Notes | 65 | Breaking changes are announced two weeks before they take effect. |
