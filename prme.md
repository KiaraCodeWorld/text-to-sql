# REC Vendor – Call Recording Architecture Review

## 1. Objective

Capture outstanding architecture questions, technical concerns, dependencies, and decisions required for the REC Vendor Call Recording and AI Analytics solution.

### Project Phases

| Phase | Scope | Tentative Timeline |
|---|---|---|
| Phase 1 | Existing on-premises ingestion, audio retention and metadata processing | December 2026 |
| Phase 2A | AWS ingestion, S3 storage, Snowflake transcription, diarization and analytics | January 2027 |
| Phase 2B | Medallion architecture, semantic views, MCP and Enterprise Chat integration | TBD |

> Timelines are tentative and subject to architecture, security and platform approvals.

---

## 2. Critical Architecture Decisions

| ID | Decision Required | Priority | Suggested Owner | Status |
|---|---|---|---|---|
| ADR-01 | AWS-centric vs. Snowflake-centric vs. hybrid architecture | P0 | Enterprise Architecture | Open |
| ADR-02 | AWS Transfer Family deployment and ownership | P0 | AWS Platform | Open |
| ADR-03 | REC Vendor connectivity and authentication | P0 | Vendor Integration | Open |
| ADR-04 | Snowflake application hosting and AI processing approval | P0 | Snowflake Platform | Open |
| ADR-05 | Application-level cost attribution and observability | P0 | FinOps | Open |
| ADR-06 | Security, PHI/PII and AI governance | P0 | Security / AI Governance | Open |
| ADR-07 | Pipeline orchestration strategy | P1 | Enterprise Scheduling | Open |
| ADR-08 | Historical data migration | P1 | Data Engineering | Open |
| ADR-09 | Long-term audio storage and retention | P1 | Cloud Architecture | Open |
| ADR-10 | Streamlit vs. AWS-hosted application | P1 | Application Architecture | Open |
| ADR-11 | MCP hosting and Enterprise Chat integration | P2 | Enterprise AI Architecture | Open |

---

## 3. AWS vs. Snowflake – Strategic Architecture

**Priority:** P0

**Suggested Owner:** Enterprise Architecture / Snowflake Platform

- [ ] ARC-01: Why are we using both AWS and Snowflake instead of consolidating the solution on one platform?
- [ ] ARC-02: Why can't the original audio recordings be stored directly in Snowflake internal stages?
- [ ] ARC-03: What functionality is being performed in AWS that cannot be performed in Snowflake?
- [ ] ARC-04: Is hosting business logic and processing pipelines within Snowflake an approved enterprise pattern?
- [ ] ARC-05: Does existing Snowflake approval extend beyond data warehousing to AI processing and application hosting?
- [ ] ARC-06: Can Snowflake AI capabilities be consumed through APIs or SQL endpoints while retaining application orchestration in AWS?
- [ ] ARC-07: Would an AWS-centric application architecture be easier to approve, operate and support?
- [ ] ARC-08: Has the proposed architecture been reviewed with the internal Snowflake platform team?
- [ ] ARC-09: Are other enterprise teams implementing similar transcription solutions that can be reused?
- [ ] ARC-10: What additional architecture governance approvals are required?

### Architecture Alternatives

| Capability | Hybrid – Proposed | AWS-centric | Snowflake-centric |
|---|---|---|---|
| Vendor ingestion | AWS | AWS | TBD |
| Raw audio storage | S3 | S3 | Snowflake internal stage |
| File processing | Lambda | AWS compute | Snowflake, subject to feasibility |
| Orchestration | Snowflake Tasks / Control-M | AWS / Control-M | Snowflake Tasks |
| Transcription | Snowflake Cortex AI | Snowflake AI invoked externally | Snowflake Cortex AI |
| Analytics | Snowflake | Snowflake | Snowflake |
| Application hosting | Streamlit | AWS-hosted application | Streamlit |
| Operational ownership | Shared | AWS-led | Snowflake-led |

**Decision required:** Compare alternatives based on cost, security, performance, supportability, scalability and enterprise strategic alignment.

---

## 4. AWS Transfer Family

**Priority:** P0

**Suggested Owner:** AWS Cloud Platform

- [ ] AWS-01: Is AWS Transfer Family currently available and approved within the enterprise?
- [ ] AWS-02: Can Transfer Family be deployed within an application workload landing zone?
- [ ] AWS-03: Should Transfer Family be deployed in a shared services account or dedicated workload account?
- [ ] AWS-04: If deployed as a shared service, which team will own, deploy, maintain and support it?
- [ ] AWS-05: Are there existing Transfer Family implementations that can be reused?
- [ ] AWS-06: How will application-level cost attribution be managed?
- [ ] AWS-07: How will shared service quotas and resource contention be managed?
- [ ] AWS-08: Does the solution require an always-running SFTP server endpoint, or can an outbound SFTP connector satisfy the requirement?
- [ ] AWS-09: Can Transfer Family implementation be deferred while leveraging existing enterprise SFTP infrastructure?
- [ ] AWS-10: Is Transfer Family necessary if REC Vendor supports direct S3 integration?

### Technical Clarification

AWS Transfer Family SFTP servers and outbound SFTP connectors are different capabilities.

The proposed requirement is to retrieve files from REC Vendor's SFTP server. Evaluate the outbound SFTP connector specifically before deciding on endpoint requirements, deployment ownership and cost.

---

## 5. Questions for REC Vendor

**Priority:** P0

**Suggested Owner:** Vendor Integration Team

- [ ] VEN-01: Where is REC Vendor's SFTP infrastructure hosted — AWS, Azure, another cloud or on-premises?
- [ ] VEN-02: Can REC Vendor deliver files directly to an enterprise-owned S3 bucket?
- [ ] VEN-03: Does REC Vendor support cloud-to-cloud integration as an alternative to SFTP?
- [ ] VEN-04: Can REC Vendor support pull-based SFTP integration?
- [ ] VEN-05: What authentication mechanisms are supported?
- [ ] VEN-06: Will connectivity require public endpoints or private network connectivity?
- [ ] VEN-07: Does REC Vendor require source IP allowlisting?
- [ ] VEN-08: If HTTPS integration is supported, can REC Vendor support mutual TLS or certificate-based authentication?
- [ ] VEN-09: Can REC Vendor comply with enterprise encryption and authentication standards?
- [ ] VEN-10: Can direct vendor-to-cloud connectivity eliminate the existing on-premises SFTP and Hadoop edge-node dependency?

---

## 6. S3 Storage and File Processing

**Priority:** P1

**Suggested Owner:** AWS Architecture / Data Engineering

- [ ] STO-01: Why is S3 preferred over Snowflake internal storage for WAV recordings?
- [ ] STO-02: Has a comparative storage cost analysis been performed for the 11-year retention requirement?
- [ ] STO-03: Which AWS account will own the transient and permanent landing buckets?
- [ ] STO-04: Should the S3 landing location be classified as Bronze or as a raw audio archive?
- [ ] STO-05: Does the S3 landing location require enterprise data platform certification?
- [ ] STO-06: Is Lambda the appropriate service for ZIP extraction, sorting and date-based file placement?
- [ ] STO-07: How will authorized business users retrieve and listen to original audio recordings?
- [ ] STO-08: When and how will transient files be deleted following successful processing?

### Proposed Direction

- Store original WAV recordings in S3.
- Retain recordings for the required 11-year period.
- Extract and organize recordings into date-based folder structures.
- Load structured metadata into Snowflake.
- Use Snowflake external stages to access audio files.
- Remove transient files following successful processing and validation.

---

## 7. AWS–Snowflake Connectivity and Security

**Priority:** P0

**Suggested Owner:** Security / Snowflake Platform / AWS Platform

- [ ] SEC-01: How will Snowflake connect to the AWS S3 landing bucket?
- [ ] SEC-02: Can the existing approved Snowflake storage integration pattern be reused?
- [ ] SEC-03: What endpoints and network connectivity are required between AWS and Snowflake?
- [ ] SEC-04: Will connectivity use public endpoints or approved private connectivity?
- [ ] SEC-05: If AWS invokes Snowflake SQL or APIs, what authentication mechanism will be used?
- [ ] SEC-06: What additional security approvals are required for executing application code within Snowflake?
- [ ] SEC-07: Does existing PHI/PII approval extend to Cortex AI and application hosting?
- [ ] SEC-08: How will workload isolation be achieved within the shared Snowflake environment?
- [ ] SEC-09: Has the proposed AI model been formally approved through the AI risk management process?

---

## 8. Snowflake Compute, AI and Orchestration

**Priority:** P1

**Suggested Owner:** Snowflake Platform / Data Engineering

- [ ] SF-01: Does the solution require a continuously running Snowflake warehouse?
- [ ] SF-02: Can transcription and metadata processing execute using serverless tasks?
- [ ] SF-03: Are serverless Snowflake tasks approved for this workload?
- [ ] SF-04: Can AWS Lambda, ECS or another AWS compute service invoke Snowflake AI_TRANSCRIBE through SQL or APIs?
- [ ] SF-05: Should orchestration reside in Snowflake Tasks, AWS or enterprise Control-M?
- [ ] SF-06: What is the status of the existing Control-M and Snowflake integration POC?
- [ ] SF-07: Should transcription execute per file or in scheduled batches?
- [ ] SF-08: Can existing enterprise transcription POCs be reused?
- [ ] SF-09: Has Snowflake transcription quality been compared with Whisper and other models evaluated internally?
- [ ] SF-10: How will diarization reliably distinguish between the member and agent?

### Proposed POC

Validate the following integration pattern:

1. Audio files are stored in AWS S3.
2. Snowflake accesses audio through an external stage.
3. AWS or Control-M invokes Snowflake SQL execution.
4. AI_TRANSCRIBE processes the recordings.
5. Transcription and diarization results are persisted in Snowflake.
6. Execution status, failures and consumption metrics are captured.

**POC success criteria:**

- [ ] Approved authentication mechanism.
- [ ] Successful transcription and diarization.
- [ ] Batch execution capability.
- [ ] Measurable processing latency.
- [ ] Application-level cost visibility.
- [ ] Failure recovery and retry capability.

---

## 9. FinOps, Cost Attribution and Observability

**Priority:** P0

**Suggested Owner:** FinOps / Snowflake Platform

- [ ] FIN-01: What is the estimated transcription cost per call?
- [ ] FIN-02: What is the estimated monthly cost based on recording volume and duration?
- [ ] FIN-03: How will application-specific consumption be isolated from other Snowflake workloads?
- [ ] FIN-04: How will application-level costs be attributed within the overall Snowflake bill?
- [ ] FIN-05: How will warehouse, serverless task, storage and AI inference costs be tracked separately?
- [ ] FIN-06: Can AI consumption be attributed to users, roles or application workloads?
- [ ] FIN-07: What observability capabilities are available for application execution inside Snowflake?
- [ ] FIN-08: Does the Snowflake AI/application environment fall under existing enterprise financial and operational governance?
- [ ] FIN-09: Will the solution use a dedicated Snowflake environment or a shared multi-tenant environment?
- [ ] FIN-10: What is the total cost difference between AWS-centric, hybrid and Snowflake-centric architectures?

### Cost Components

| Component | Cost Driver | Attribution Mechanism |
|---|---|---|
| AWS Transfer Family | File transfer and applicable service charges | TBD |
| S3 | Storage, requests and retrieval | TBD |
| Lambda / AWS Compute | Execution duration and resources | TBD |
| Snowflake Warehouse | Compute credits | TBD |
| Snowflake Serverless Tasks | Serverless consumption | TBD |
| Cortex AI Transcription | Model-specific consumption | TBD |
| Cortex AI Analytics | Model-specific consumption | TBD |
| Streamlit | Compute consumption | TBD |
| Network | Applicable data transfer charges | TBD |
| Historical Migration | One-time migration cost | TBD |

---

## 10. Streamlit Application Hosting

**Priority:** P1

**Suggested Owner:** Application Architecture

- [ ] APP-01: Is Streamlit in Snowflake an approved enterprise application hosting pattern?
- [ ] APP-02: Is the proposed application an analytical dashboard or an operational business application?
- [ ] APP-03: How many concurrent business users are expected?
- [ ] APP-04: Is Streamlit suitable if transactional capabilities are introduced later?
- [ ] APP-05: Should a React-based application hosted in AWS be considered instead?
- [ ] APP-06: Who will own application deployment, security, monitoring and production support?
- [ ] APP-07: Will Streamlit initially consume Bronze data and transition to Gold datasets later?

---

## 11. Medallion Architecture and Data Ownership

**Priority:** P1

**Suggested Owner:** Enterprise Data Architecture

- [ ] DAT-01: Where does the Bronze layer begin — AWS S3 or Snowflake?
- [ ] DAT-02: Can the external raw audio archive be classified as part of the medallion architecture?
- [ ] DAT-03: Which account and platform team will own the raw audio archive?
- [ ] DAT-04: Which metadata, transcription, diarization and analytics datasets will reside in Bronze?
- [ ] DAT-05: What enrichment and additional dimensions will be introduced in Silver?
- [ ] DAT-06: Which Gold datasets will be exposed to business applications and semantic views?
- [ ] DAT-07: What enterprise certification requirements apply to Bronze, Silver and Gold datasets?

### Proposed Data Layers

| Layer | Data |
|---|---|
| Raw Audio Archive – S3 | Original WAV files and source metadata |
| Snowflake Bronze | Raw metadata, transcription and diarization results |
| Snowflake Silver | Validated, standardized and enriched call data |
| Snowflake Gold | Business-ready analytics, metrics and reporting datasets |
| Semantic Layer | Business terminology, relationships, measures and dimensions |

---

## 12. Semantic Views, MCP and Enterprise Chat

**Priority:** P2

**Phase:** 2B

**Suggested Owner:** Enterprise AI Architecture

- [ ] MCP-01: Is Snowflake the appropriate platform to host the MCP server?
- [ ] MCP-02: Should MCP instead be hosted within an enterprise-managed application environment?
- [ ] MCP-03: Is Enterprise Chat intended for operational business applications or enterprise information retrieval?
- [ ] MCP-04: Is exposing member-level call analytics and transcripts through Enterprise Chat an approved use case?
- [ ] MCP-05: How will user identity and role-based authorization be enforced across Enterprise Chat, MCP and Snowflake?
- [ ] MCP-06: Is role-based MCP access currently available in production or still on the roadmap?
- [ ] MCP-07: How will users be restricted from accessing unauthorized member recordings and transcripts?
- [ ] MCP-08: Will Enterprise Chat provide information and recommendations only, or initiate subsequent business actions?
- [ ] MCP-09: If business actions are automated, should they execute within Enterprise Chat or a separate application?
- [ ] MCP-10: Does Phase 2B require a separate architecture review and approval?

---

## 13. Historical Data Migration

**Priority:** P1

**Suggested Owner:** Data Engineering / Cloud Migration

- [ ] MIG-01: How will existing historical call recordings be migrated from the data center to AWS?
- [ ] MIG-02: Update the architecture diagram to include historical data migration.
- [ ] MIG-03: Can historical recordings be routed through existing enterprise SFTP infrastructure?
- [ ] MIG-04: What approved data center-to-cloud file transfer mechanism is available?
- [ ] MIG-05: Can historical migration reuse the same ingestion pipeline as new REC Vendor recordings?
- [ ] MIG-06: Can future vendor-to-cloud integration eliminate on-premises dependencies entirely?

---

## 14. Implementation Timeline and Approvals

**Suggested Owner:** Project Management / Solution Architecture

- [ ] PLN-01: Confirm Phase 1 production deployment date.
- [ ] PLN-02: Confirm Phase 2A production deployment target.
- [ ] PLN-03: Establish Phase 2B implementation timeline.
- [ ] PLN-04: Determine whether required approvals can be completed before the January target.
- [ ] PLN-05: Determine whether AWS storage and non-production Snowflake transcription setup can proceed in parallel with approvals.
- [ ] PLN-06: Identify components that can leverage existing approved patterns versus components requiring new approvals.
- [ ] PLN-07: Share the architecture presentation with reviewers.

---

## 15. Additional Architecture Recommendations

The following questions are recommended for production readiness. They were not necessarily explicitly raised during the meeting.

### Scalability and Performance

- [ ] NFR-01: Confirm weekly recording count, total data volume, average call duration and annual growth.
- [ ] NFR-02: Confirm maximum ZIP file size and uncompressed file size.
- [ ] NFR-03: Validate Lambda execution, memory and temporary storage limitations.
- [ ] NFR-04: Evaluate ECS Fargate or AWS Batch if Lambda is unsuitable.
- [ ] NFR-05: Define transcription processing SLA and maximum acceptable backlog.

### Data Quality and Recovery

- [ ] NFR-06: Reconcile WAV files against vendor metadata.
- [ ] NFR-07: Identify missing, corrupt and duplicate recordings.
- [ ] NFR-08: Handle vendor resubmissions and corrected metadata.
- [ ] NFR-09: Establish idempotent processing and retry mechanisms.
- [ ] NFR-10: Support partial batch recovery without retranscribing successful recordings.
- [ ] NFR-11: Define RPO and RTO requirements.

### Security and Compliance

- [ ] NFR-12: Evaluate S3 lifecycle policies and archival storage classes.
- [ ] NFR-13: Determine whether immutable storage, Object Lock or legal holds are required.
- [ ] NFR-14: Confirm KMS key ownership and encryption policies.
- [ ] NFR-15: Define PHI/PII masking and redaction requirements.
- [ ] NFR-16: Establish secure audio playback and retrieval mechanisms.
- [ ] NFR-17: Validate retention and deletion requirements for original audio and derived datasets.

### AI Quality and Governance

- [ ] NFR-18: Establish acceptable transcription word error rate.
- [ ] NFR-19: Establish acceptable speaker diarization accuracy.
- [ ] NFR-20: Validate sentiment analysis and summarization accuracy.
- [ ] NFR-21: Establish human validation requirements for next-best-action recommendations.
- [ ] NFR-22: Define AI model versioning and regression testing strategy.

### Monitoring and Operations

- [ ] NFR-23: Establish ingestion failure alerts.
- [ ] NFR-24: Establish missing file and reconciliation alerts.
- [ ] NFR-25: Establish transcription failure and backlog alerts.
- [ ] NFR-26: Establish unexpected consumption and cost alerts.
- [ ] NFR-27: Define production support ownership and escalation procedures.

---

## 16. Immediate Action Items

| ID | Action | Priority | Suggested Owner | Due Date | Status |
|---|---|---|---|---|---|
| ACT-01 | Confirm Snowflake AI and application hosting approval | P0 | Enterprise Architecture | TBD | Open |
| ACT-02 | Confirm Transfer Family availability and ownership | P0 | AWS Platform | TBD | Open |
| ACT-03 | Send connectivity questionnaire to REC Vendor | P0 | Vendor Integration | TBD | Open |
| ACT-04 | Compare architecture alternatives | P0 | Solution Architecture | TBD | Open |
| ACT-05 | Confirm PHI/PII and AI governance approvals | P0 | Security | TBD | Open |
| ACT-06 | Establish application-level cost attribution | P0 | FinOps | TBD | Open |
| ACT-07 | Perform AWS-to-Snowflake AI invocation POC | P1 | Engineering | TBD | Open |
| ACT-08 | Finalize orchestration strategy | P1 | Enterprise Scheduling | TBD | Open |
| ACT-09 | Update historical migration architecture | P1 | Data Engineering | TBD | Open |
| ACT-10 | Validate 11-year retention economics | P1 | Cloud Architecture | TBD | Open |
| ACT-11 | Finalize Streamlit vs. AWS application hosting | P1 | Application Architecture | TBD | Open |
| ACT-12 | Schedule separate MCP architecture review | P2 | Enterprise AI Architecture | TBD | Open |

---

## 17. Architecture Decision Log

| Decision ID | Decision | Alternatives Considered | Rationale | Approved By | Date |
|---|---|---|---|---|---|
| ADR-01 | TBD | AWS-centric / Hybrid / Snowflake-centric | TBD | TBD | TBD |
| ADR-02 | TBD | Shared services / Workload account | TBD | TBD | TBD |
| ADR-03 | TBD | SFTP / Direct S3 / Existing infrastructure | TBD | TBD | TBD |
| ADR-04 | TBD | Snowflake-hosted / AWS-hosted processing | TBD | TBD | TBD |
| ADR-05 | TBD | Dedicated / Shared compute and cost attribution | TBD | TBD | TBD |
| ADR-06 | TBD | Security and connectivity patterns | TBD | TBD | TBD |
| ADR-07 | TBD | Control-M / Snowflake Tasks / AWS orchestration | TBD | TBD | TBD |
| ADR-08 | TBD | Historical migration alternatives | TBD | TBD | TBD |
| ADR-09 | TBD | S3 / Snowflake internal storage | TBD | TBD | TBD |
| ADR-10 | TBD | Streamlit / AWS-hosted application | TBD | TBD | TBD |
| ADR-11 | TBD | Snowflake MCP / Enterprise-hosted MCP | TBD | TBD | TBD |

---

## 18. Key Approval Blockers

- [ ] Snowflake application hosting and AI processing approval.
- [ ] AWS Transfer Family deployment and service ownership.
- [ ] REC Vendor connectivity and authentication.
- [ ] Application-level cost attribution and operational observability.
- [ ] PHI/PII and AI governance approvals.
- [ ] MCP and Enterprise Chat authorization model.

## 19. Recommended Next Steps

Separate Phase 2A and Phase 2B architecture approvals where governance permits.

Phase 2A should focus on vendor ingestion, long-term audio retention, transcription, diarization and foundational analytics.

Phase 2B should address semantic views, MCP hosting, conversational AI, role-based access and subsequent business action automation.

This separation may reduce the risk of delaying transcription delivery due to broader enterprise AI architecture decisions.

---

## Status Legend

| Status | Definition |
|---|---|
| Open | Decision or answer outstanding |
| In Progress | Investigation or implementation underway |
| Pending Approval | Proposed solution awaiting formal approval |
| Blocked | Dependent on another decision or team |
| Resolved | Answer documented and validated |
| Closed | No further action required |

| Priority | Definition |
|---|---|
| P0 | Critical architecture or approval dependency |
| P1 | Required for implementation or production readiness |
| P2 | Future phase or enhancement |

---
