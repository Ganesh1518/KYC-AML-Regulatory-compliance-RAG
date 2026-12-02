---
doc_id: SYN-SAN-GUI-005
title: Sanctions Screening Guidance - Governance, Testing and Assurance
doc_type: guidance
regulation_family: SANCTIONS
jurisdiction: Synthetica
doc_version: 2026.1
synthetic: true
---

# SYN-SAN-GUI-005 - Sanctions Screening Guidance - Governance, Testing and Assurance

> SYNTHETIC DOCUMENT. Generated for a training exercise. This is not real regulation and contains no real customer or confidential data.

1 Model Governance

1.1 Screening System Validation
The screening system must be independently validated before deployment and at least every 24 months thereafter, covering list ingestion completeness, matching effectiveness and coverage of data fields.

1.2 List Ingestion Monitoring
Automated controls must confirm successful ingestion of each list update, and any ingestion failure must be escalated within 1 hour.

2 Assurance Testing

2.1 Synthetic Match Testing
Synthetic test records reflecting known designations must be injected at least quarterly to confirm the screening engine detects them end to end.

2.2 Coverage Reconciliation
The population screened must be reconciled to the customer master at least monthly, and any unscreened population must be remediated within 5 business days.
