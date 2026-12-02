"""Synthetic KYC / AML corpus definitions.

Synthetic-Data Rule: every document, name, threshold and identifier below is
INVENTED for this exercise. "Synthetica" is a fictional jurisdiction. Nothing
here is real regulation, real customer data, or confidential material of any
organisation. Numbers are chosen to be memorable and internally consistent so
that the golden evaluation set has unambiguous ground truth.

Structure: DOCUMENTS -> sections -> clauses. Clause ids ("4.3.1") are the
citation keys used end-to-end by the pipeline.
"""

from __future__ import annotations

from typing import Any, Dict, List

# --------------------------------------------------------------------------- #
# 1. AML REGULATIONS (synthetic analogues)
# --------------------------------------------------------------------------- #
AML_REGULATIONS: List[Dict[str, Any]] = [
    {
        "doc_id": "SYN-AML-REG-001",
        "title": "Synthetica Money Laundering Prevention Regulation - Suspicious Transaction Reporting",
        "doc_type": "regulation",
        "regulation_family": "AML",
        "doc_version": "2026.1",
        "sections": [
            {
                "id": "1",
                "heading": "Purpose and Scope",
                "clauses": [
                    ("1.1", "Purpose", "This Regulation establishes the obligations of reporting entities in Synthetica with respect to the detection, escalation and reporting of suspicious transactions. It applies to all licensed banks, payment institutions and electronic money institutions supervised by the Synthetica Financial Supervisory Authority."),
                    ("1.2", "Definitions", "For the purposes of this Regulation, a suspicious transaction means any transaction, attempted transaction, or pattern of transactions which gives rise to a reasonable suspicion that funds are the proceeds of criminal conduct or are intended for the financing of terrorism, irrespective of the amount involved."),
                    ("1.3", "Application to Attempted Transactions", "The reporting obligation applies equally to attempted transactions that were declined, abandoned, or otherwise not completed. A reporting entity must not treat non-completion as a reason to withhold a report."),
                ],
            },
            {
                "id": "2",
                "heading": "Detection Obligations",
                "clauses": [
                    ("2.1", "Transaction Monitoring", "A reporting entity must operate an automated transaction monitoring system capable of detecting anomalous activity across all customer accounts. Monitoring rules must be reviewed at least every twelve months and after any material change to the entity's product set."),
                    ("2.2", "Alert Triage", "Every monitoring alert must be triaged by a trained analyst. The analyst must record a documented rationale for closure or escalation. Alerts must not be closed in bulk without individual review."),
                    ("2.3", "Manual Referrals", "Front-line staff must be able to raise a manual suspicion referral to the compliance function at any time. Manual referrals carry the same status as system-generated alerts and must be triaged within the same service levels."),
                ],
            },
            {
                "id": "3",
                "heading": "Internal Escalation",
                "clauses": [
                    ("3.1", "Escalation to the MLRO", "Where an analyst concludes that a reasonable suspicion exists, the matter must be escalated to the Money Laundering Reporting Officer without delay and in any event within 2 business days of that conclusion being reached."),
                    ("3.2", "MLRO Determination", "The Money Laundering Reporting Officer must determine whether to file an external report within 3 business days of receiving an internal escalation. The determination and its reasoning must be recorded in the case file."),
                    ("3.3", "Records of Non-Filing", "Where the Money Laundering Reporting Officer decides not to file an external report, the decision and its supporting rationale must be retained for the same period as filed reports."),
                ],
            },
            {
                "id": "4",
                "heading": "External Reporting Obligations",
                "clauses": [
                    ("4.1", "Duty to Report", "A reporting entity must submit a Suspicious Transaction Report to the Synthetica Financial Intelligence Unit whenever it knows, suspects, or has reasonable grounds to suspect money laundering or terrorist financing."),
                    ("4.2", "Form of Report", "Suspicious Transaction Reports must be submitted electronically through the FIU secure portal using the prescribed STR template. Paper submissions are accepted only during a certified portal outage."),
                    ("4.3", "Reporting Timeline", "A Suspicious Transaction Report must be filed with the Synthetica Financial Intelligence Unit within 7 calendar days of the date on which the suspicion was first established. Where the suspicion involves terrorist financing, the report must be filed within 24 hours."),
                    ("4.4", "Continuing Activity Reports", "Where suspicious activity continues after an initial report, a continuing activity report must be filed every 90 calendar days for as long as the activity persists and the relationship remains open."),
                ],
            },
            {
                "id": "5",
                "heading": "Confidentiality",
                "clauses": [
                    ("5.1", "Prohibition on Tipping Off", "No person may disclose to a customer or to any third party that a Suspicious Transaction Report has been filed, is being prepared, or is under consideration, where that disclosure is likely to prejudice an investigation."),
                    ("5.2", "Permitted Disclosures", "Disclosure within the reporting entity's compliance function, to its supervisory authority, or to its legal advisers for the purpose of obtaining advice, does not constitute tipping off."),
                ],
            },
            {
                "id": "6",
                "heading": "Record Keeping",
                "clauses": [
                    ("6.1", "Retention of Reports", "Copies of all Suspicious Transaction Reports, together with the supporting analysis and the underlying transaction data, must be retained for 7 years from the date of filing."),
                    ("6.2", "Availability to Supervisors", "Retained records must be retrievable and producible to the supervisory authority within 5 business days of a written request."),
                ],
            },
        ],
    },
    {
        "doc_id": "SYN-AML-REG-002",
        "title": "Synthetica Threshold Transaction Reporting Regulation",
        "doc_type": "regulation",
        "regulation_family": "AML",
        "doc_version": "2026.1",
        "sections": [
            {
                "id": "1",
                "heading": "Scope",
                "clauses": [
                    ("1.1", "Application", "This Regulation prescribes mandatory reporting of cash and cash-equivalent transactions that meet or exceed prescribed thresholds, independent of any suspicion."),
                    ("1.2", "Relationship to Suspicious Reporting", "Compliance with threshold reporting does not discharge the separate obligation to file a Suspicious Transaction Report where suspicion exists."),
                ],
            },
            {
                "id": "2",
                "heading": "Cash Transaction Thresholds",
                "clauses": [
                    ("2.1", "Single Transaction Threshold", "A Cash Transaction Report must be filed for any single cash transaction, whether a deposit or a withdrawal, of 10,000 Synthetica Dollars or more."),
                    ("2.2", "Aggregation Rule", "Multiple cash transactions conducted by or on behalf of the same customer must be aggregated where their combined value reaches 25,000 Synthetica Dollars within any rolling period of 7 calendar days."),
                    ("2.3", "Currency Conversion", "Transactions in foreign currency must be converted to Synthetica Dollars using the central bank reference rate applicable on the transaction date for the purpose of threshold assessment."),
                ],
            },
            {
                "id": "3",
                "heading": "Reporting Mechanics",
                "clauses": [
                    ("3.1", "Filing Deadline", "A Cash Transaction Report must be submitted within 15 calendar days of the transaction date, or of the date on which the aggregation threshold was reached."),
                    ("3.2", "Exempt Counterparties", "Transactions between licensed financial institutions, and transactions with government departments listed in Schedule 2, are exempt from threshold reporting but remain subject to monitoring."),
                    ("3.3", "Wire Transfer Threshold", "Cross-border wire transfers of 1,000 Synthetica Dollars or more must carry complete originator and beneficiary information, including full name, account number and address."),
                ],
            },
        ],
    },
    {
        "doc_id": "SYN-AML-REG-003",
        "title": "Synthetica Regulation on Risk-Based Approach and Institutional Risk Assessment",
        "doc_type": "regulation",
        "regulation_family": "AML",
        "doc_version": "2026.1",
        "sections": [
            {
                "id": "1",
                "heading": "Institutional Risk Assessment",
                "clauses": [
                    ("1.1", "Obligation to Assess", "Every reporting entity must document an institutional money laundering and terrorist financing risk assessment covering its customers, products, delivery channels, geographies and transaction types."),
                    ("1.2", "Review Frequency", "The institutional risk assessment must be reviewed and approved by the board at least once every 24 months, and after any material change in business model or regulatory environment."),
                ],
            },
            {
                "id": "2",
                "heading": "Risk Rating of Customers",
                "clauses": [
                    ("2.1", "Rating Categories", "Each customer must be assigned a risk rating of Low, Medium or High at onboarding, based on a documented methodology combining customer type, geography, product usage and expected activity."),
                    ("2.2", "High Risk Triggers", "A customer must be rated High risk where any of the following applies: the customer or a beneficial owner is a politically exposed person; the customer is domiciled in a jurisdiction listed in Schedule 3; the ownership structure involves bearer instruments or nominee arrangements; or the customer operates a cash-intensive business."),
                    ("2.3", "Rating Overrides", "A downward override of a risk rating requires written approval from the Money Laundering Reporting Officer and must record the compensating controls relied upon."),
                ],
            },
            {
                "id": "3",
                "heading": "Governance",
                "clauses": [
                    ("3.1", "MLRO Appointment", "A reporting entity must appoint a Money Laundering Reporting Officer of sufficient seniority and independence, and must notify the supervisory authority within 10 business days of any change in that appointment."),
                    ("3.2", "Independent Testing", "The effectiveness of the financial crime control framework must be independently tested at least once every 24 months by internal audit or an external party."),
                    ("3.3", "Staff Training", "All relevant staff must complete financial crime training at onboarding and at least annually thereafter. Training completion records must be retained for 5 years."),
                ],
            },
        ],
    },
    {
        "doc_id": "SYN-AML-REG-004",
        "title": "Synthetica Regulation on Correspondent Banking and Cross-Border Relationships",
        "doc_type": "regulation",
        "regulation_family": "AML",
        "doc_version": "2026.1",
        "sections": [
            {
                "id": "1",
                "heading": "Correspondent Relationships",
                "clauses": [
                    ("1.1", "Pre-Establishment Due Diligence", "Before establishing a correspondent banking relationship, the entity must gather sufficient information to understand the respondent's business, ownership, management and reputation, and to assess the quality of the respondent's financial crime controls."),
                    ("1.2", "Senior Management Approval", "Every new correspondent banking relationship requires documented approval from senior management prior to establishment."),
                    ("1.3", "Respondent Review Frequency", "Correspondent relationships must be subject to enhanced review at least once every 12 months."),
                ],
            },
            {
                "id": "2",
                "heading": "Prohibited Relationships",
                "clauses": [
                    ("2.1", "Shell Banks", "A reporting entity must not establish or maintain a correspondent relationship with a shell bank, being a bank with no physical presence in its jurisdiction of incorporation and no affiliation with a regulated financial group."),
                    ("2.2", "Payable-Through Accounts", "Payable-through accounts must not be offered unless the respondent can demonstrate that it performs due diligence on each customer with direct access to the account."),
                ],
            },
        ],
    },
    {
        "doc_id": "SYN-AML-REG-005",
        "title": "Synthetica Regulation on Virtual Asset Service Providers",
        "doc_type": "regulation",
        "regulation_family": "AML",
        "doc_version": "2026.1",
        "sections": [
            {
                "id": "1",
                "heading": "Registration and Scope",
                "clauses": [
                    ("1.1", "Registration Requirement", "A virtual asset service provider operating in or from Synthetica must register with the supervisory authority before commencing activity."),
                    ("1.2", "Covered Activities", "Covered activities include exchange between virtual assets and fiat currency, exchange between virtual assets, transfer of virtual assets, and custody or administration of virtual assets on behalf of others."),
                ],
            },
            {
                "id": "2",
                "heading": "Travel Rule",
                "clauses": [
                    ("2.1", "Originator and Beneficiary Information", "For any virtual asset transfer of 1,000 Synthetica Dollars or more, the originating provider must transmit the originator's name, account reference and either address or national identifier, together with the beneficiary's name and account reference."),
                    ("2.2", "Unhosted Wallets", "Transfers to or from an unhosted wallet of 1,000 Synthetica Dollars or more require the provider to collect and verify originator or beneficiary information from its own customer and to apply enhanced scrutiny."),
                    ("2.3", "Counterparty Provider Assessment", "Before transmitting customer information to a counterparty provider, the entity must assess whether the counterparty is able to receive and protect that information."),
                ],
            },
        ],
    },
    {
        "doc_id": "SYN-AML-REG-006",
        "title": "Synthetica Regulation on Group-Wide Programmes and Information Sharing",
        "doc_type": "regulation",
        "regulation_family": "AML",
        "doc_version": "2026.1",
        "sections": [
            {
                "id": "1",
                "heading": "Group-Wide Programme",
                "clauses": [
                    ("1.1", "Scope of Programme", "A financial group must implement a group-wide financial crime programme applicable to all branches and majority-owned subsidiaries, including group-level policies for customer due diligence, monitoring and reporting."),
                    ("1.2", "Higher Standard Rule", "Where the standard required by this Regulation exceeds that of a host jurisdiction, the group must apply the higher standard to the extent host law permits, and must notify the supervisory authority where it does not."),
                ],
            },
            {
                "id": "2",
                "heading": "Information Sharing",
                "clauses": [
                    ("2.1", "Intra-Group Sharing", "Customer due diligence information and suspicion-related analysis may be shared within the group for financial crime purposes, subject to safeguards on confidentiality and data protection."),
                    ("2.2", "Restrictions", "Information relating to a filed Suspicious Transaction Report may be shared only with the group financial crime function and only where the receiving jurisdiction affords equivalent confidentiality protection."),
                ],
            },
        ],
    },
]

# --------------------------------------------------------------------------- #
# 2. KYC REGULATIONS (synthetic analogues)
# --------------------------------------------------------------------------- #
KYC_REGULATIONS: List[Dict[str, Any]] = [
    {
        "doc_id": "SYN-KYC-REG-001",
        "title": "Synthetica Customer Identification and Beneficial Ownership Regulation",
        "doc_type": "regulation",
        "regulation_family": "KYC",
        "doc_version": "2026.1",
        "sections": [
            {
                "id": "1",
                "heading": "Customer Identification",
                "clauses": [
                    ("1.1", "Obligation to Identify", "A reporting entity must identify every customer and verify that identity using reliable, independent source documents, data or information before establishing a business relationship."),
                    ("1.2", "Natural Persons", "For a natural person the entity must collect full legal name, date of birth, residential address, nationality, and a government-issued identity number, and must verify at least name, date of birth and address."),
                    ("1.3", "Legal Persons", "For a legal person the entity must collect the registered name, registration number, legal form, registered office address, the identities of directors or equivalent officers, and evidence of incorporation."),
                    ("1.4", "Timing of Verification", "Verification must be completed before the business relationship is established. Where verification is deferred on a risk-sensitive basis, it must be completed within 30 calendar days and the account must remain restricted until completion."),
                ],
            },
            {
                "id": "2",
                "heading": "Beneficial Ownership",
                "clauses": [
                    ("2.1", "Definition of Beneficial Owner", "A beneficial owner is a natural person who ultimately owns or controls a customer, or on whose behalf a transaction is conducted."),
                    ("2.2", "Ownership Threshold", "A natural person holding, directly or indirectly, 25 percent or more of the shares or voting rights of a legal person is a beneficial owner and must be identified and verified."),
                    ("2.3", "Control Test", "Where no natural person meets the 25 percent ownership threshold, the entity must identify any natural person exercising control by other means, and failing that, must identify the senior managing official."),
                    ("2.4", "Layered Structures", "Where ownership is held through intermediate entities, the entity must trace ownership through each layer until the natural person beneficial owners are identified, and must record the ownership chain."),
                ],
            },
            {
                "id": "3",
                "heading": "Reliance and Outsourcing",
                "clauses": [
                    ("3.1", "Third-Party Reliance", "An entity may rely on a regulated third party to perform identification and verification, but remains fully responsible for compliance and must obtain the underlying records within 5 business days of request."),
                    ("3.2", "Prohibited Reliance", "Reliance is not permitted where the third party is established in a jurisdiction listed in Schedule 3."),
                ],
            },
        ],
    },
    {
        "doc_id": "SYN-KYC-REG-002",
        "title": "Synthetica Regulation on Politically Exposed Persons",
        "doc_type": "regulation",
        "regulation_family": "KYC",
        "doc_version": "2026.1",
        "sections": [
            {
                "id": "1",
                "heading": "Definitions",
                "clauses": [
                    ("1.1", "Politically Exposed Person", "A politically exposed person is an individual who is, or has at any time been, entrusted with a prominent public function, including heads of state, senior politicians, senior judicial or military officials, senior executives of state-owned enterprises, and important political party officials."),
                    ("1.2", "Family Members and Close Associates", "The obligations applicable to a politically exposed person extend to immediate family members, being spouse or partner, children and their spouses or partners, and parents, and to known close associates."),
                    ("1.3", "Domestic and Foreign", "Both domestic and foreign politically exposed persons are within scope. A foreign politically exposed person is presumed to be high risk."),
                ],
            },
            {
                "id": "2",
                "heading": "Obligations",
                "clauses": [
                    ("2.1", "Identification Systems", "An entity must operate a risk-based system to determine whether a customer or beneficial owner is a politically exposed person, applied at onboarding and on an ongoing basis."),
                    ("2.2", "Senior Management Approval", "Establishing or continuing a business relationship with a politically exposed person requires the approval of senior management."),
                    ("2.3", "Source of Wealth and Funds", "The entity must take reasonable measures to establish the source of wealth and the source of funds of a politically exposed person and of any beneficial owner who is a politically exposed person."),
                    ("2.4", "Enhanced Ongoing Monitoring", "Business relationships with politically exposed persons must be subject to enhanced ongoing monitoring and to a documented relationship review at least once every 12 months."),
                ],
            },
            {
                "id": "3",
                "heading": "Declassification",
                "clauses": [
                    ("3.1", "Cooling-Off Period", "An individual who has ceased to hold a prominent public function must continue to be treated as a politically exposed person for a minimum of 12 months, and thereafter until a documented risk assessment concludes that the residual risk no longer warrants that treatment."),
                ],
            },
        ],
    },
    {
        "doc_id": "SYN-KYC-REG-003",
        "title": "Synthetica Record Keeping and Data Retention Regulation",
        "doc_type": "regulation",
        "regulation_family": "KYC",
        "doc_version": "2026.1",
        "sections": [
            {
                "id": "1",
                "heading": "Records to be Kept",
                "clauses": [
                    ("1.1", "Identification Records", "An entity must retain copies of all documents, data and information obtained for the purpose of customer identification and verification, including the beneficial ownership chain."),
                    ("1.2", "Transaction Records", "An entity must retain records of all transactions in sufficient detail to permit reconstruction of individual transactions, including amounts, currencies, dates, counterparties and instruments used."),
                    ("1.3", "Internal Analysis", "Records of the analysis undertaken in relation to alerts, escalations and reporting decisions must be retained alongside the underlying data."),
                ],
            },
            {
                "id": "2",
                "heading": "Retention Periods",
                "clauses": [
                    ("2.1", "Customer Due Diligence Records", "Customer due diligence records must be retained for 7 years from the date on which the business relationship ends."),
                    ("2.2", "Transaction Records", "Transaction records must be retained for 7 years from the date of the transaction."),
                    ("2.3", "Extension on Request", "Where the supervisory authority or a law enforcement agency issues a written direction, the retention period must be extended for the period specified in that direction."),
                    ("2.4", "Deletion Obligation", "Records must be securely deleted once the applicable retention period expires, unless a lawful basis for continued retention exists and is documented."),
                ],
            },
            {
                "id": "3",
                "heading": "Form and Accessibility",
                "clauses": [
                    ("3.1", "Format", "Records may be retained in electronic form provided they remain legible, complete and tamper-evident for the whole retention period."),
                    ("3.2", "Retrieval Time", "Records must be retrievable and producible to the supervisory authority within 5 business days of a written request."),
                ],
            },
        ],
    },
    {
        "doc_id": "SYN-KYC-REG-004",
        "title": "Synthetica Regulation on Simplified and Enhanced Due Diligence",
        "doc_type": "regulation",
        "regulation_family": "KYC",
        "doc_version": "2026.1",
        "sections": [
            {
                "id": "1",
                "heading": "Simplified Due Diligence",
                "clauses": [
                    ("1.1", "Eligibility", "Simplified due diligence may be applied only where a documented risk assessment concludes that the risk is low, and only to customer types listed in Schedule 1, which includes regulated domestic financial institutions, listed companies subject to disclosure requirements, and public authorities."),
                    ("1.2", "Permitted Simplifications", "Simplified due diligence permits reduced verification evidence and a reduced frequency of periodic review, but never permits the omission of customer identification or of sanctions screening."),
                    ("1.3", "Cessation", "Simplified due diligence must cease immediately where suspicion arises or where the risk profile changes, and full customer due diligence must be applied."),
                ],
            },
            {
                "id": "2",
                "heading": "Enhanced Due Diligence",
                "clauses": [
                    ("2.1", "Mandatory Triggers", "Enhanced due diligence must be applied where the customer is rated High risk, where the customer or a beneficial owner is a politically exposed person, where the customer is established in a jurisdiction listed in Schedule 3, where the relationship is a correspondent banking relationship, or where the transaction is complex, unusually large or without apparent economic purpose."),
                    ("2.2", "Required Measures", "Enhanced due diligence requires obtaining additional identifying information, establishing the source of wealth and source of funds, obtaining senior management approval, and applying increased monitoring intensity."),
                    ("2.3", "Non-Face-to-Face", "Where a relationship is established without physical presence, at least one additional independent verification measure must be applied, such as a certified document, a video verification session, or a verified payment from an account in the customer's name at a regulated institution."),
                ],
            },
        ],
    },
    {
        "doc_id": "SYN-KYC-REG-005",
        "title": "Synthetica Regulation on Ongoing Monitoring and Periodic Review",
        "doc_type": "regulation",
        "regulation_family": "KYC",
        "doc_version": "2026.1",
        "sections": [
            {
                "id": "1",
                "heading": "Ongoing Monitoring",
                "clauses": [
                    ("1.1", "Duty of Ongoing Monitoring", "An entity must conduct ongoing monitoring of each business relationship, including scrutiny of transactions to ensure consistency with the entity's knowledge of the customer, the customer's business and risk profile, and where relevant the source of funds."),
                    ("1.2", "Keeping Information Current", "Documents, data and information collected for due diligence purposes must be kept up to date and relevant through periodic review and event-driven trigger events."),
                ],
            },
            {
                "id": "2",
                "heading": "Periodic Review Frequency",
                "clauses": [
                    ("2.1", "Review Cycles", "Customer due diligence information must be refreshed at least every 12 months for High risk customers, at least every 24 months for Medium risk customers, and at least every 48 months for Low risk customers."),
                    ("2.2", "Trigger Events", "A review must also be performed on the occurrence of a trigger event, including a change in beneficial ownership, a change in the customer's declared activity, an adverse media match, a sanctions or politically exposed person screening match, or the filing of a Suspicious Transaction Report."),
                    ("2.3", "Overdue Reviews", "Where a periodic review becomes more than 30 calendar days overdue, the relationship must be escalated to the compliance function and restrictions considered."),
                ],
            },
        ],
    },
    {
        "doc_id": "SYN-KYC-REG-006",
        "title": "Synthetica Regulation on Customer Onboarding Channels and Identity Verification Technology",
        "doc_type": "regulation",
        "regulation_family": "KYC",
        "doc_version": "2026.1",
        "sections": [
            {
                "id": "1",
                "heading": "Electronic Identity Verification",
                "clauses": [
                    ("1.1", "Permitted Use", "Electronic identity verification may be used provided the solution draws on multiple independent data sources, is resistant to manipulation, and produces an auditable verification record."),
                    ("1.2", "Biometric Verification", "Where biometric comparison is used, the entity must apply liveness detection and must retain the verification decision, the confidence score and the model version used."),
                ],
            },
            {
                "id": "2",
                "heading": "Controls",
                "clauses": [
                    ("2.1", "Fallback Path", "A manual verification path must remain available where electronic verification fails, and the reason for failure must be recorded."),
                    ("2.2", "Vendor Oversight", "Identity verification vendors must be subject to due diligence at onboarding and to performance review at least every 12 months, covering false acceptance and false rejection rates."),
                ],
            },
        ],
    },
]
