"""Generate 32 realistic multi-format company documents + metadata.json access manifest."""

import json
import textwrap
from pathlib import Path
from docx import Document as DocxDocument
from fpdf import FPDF

ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = ROOT / "data" / "docs"
META_PATH = ROOT / "data" / "metadata.json"

ALL_ROLES = ["intern", "employee", "hr", "finance", "engineering", "legal", "it", "exec"]
FULL_TIME = ["employee", "hr", "finance", "engineering", "legal", "it", "exec"]

# 32 documents across 5 departments (HR, Finance, Engineering, Legal, IT)
# Mix of .md, .txt, .docx, .pdf and public / internal / confidential / restricted
DOCUMENTS = [
    # --- HR (7 docs) ---
    {
        "doc_id": "hr_travel_policy",
        "filename": "hr_travel_policy.md",
        "title": "Travel and Expense Policy",
        "department": "HR",
        "sensitivity": "public",
        "allowed_roles": ALL_ROLES,
        "last_updated": "2026-01-15",
        "sections": [
            ("Overview", "This policy applies to all employees and interns travelling on approved Acme Corp business. Receipts are required for expenses above $25."),
            ("Meals", "Employees can claim up to $75 per day for meals during domestic business travel, and up to $95 per day for international travel.\n\n| Travel Type | Daily Meal Limit | Alcohol Reimbursed |\n|---|---|---|\n| Domestic | $75 | No |\n| International | $95 | No |"),
            ("Hotels and Flights", "Standard hotel reimbursement cap is $220 per night in Tier-1 cities and $160 per night elsewhere. Economy class flights must be booked at least 14 days in advance via Concur."),
        ],
    },
    {
        "doc_id": "hr_pto_policy",
        "filename": "hr_pto_policy.docx",
        "title": "Paid Time Off and Leave Policy",
        "department": "HR",
        "sensitivity": "public",
        "allowed_roles": ALL_ROLES,
        "last_updated": "2026-01-10",
        "sections": [
            ("Annual Leave", "Full-time employees receive 20 days of paid time off (PTO) per calendar year, accrued monthly. Interns receive 5 paid sick/personal days during a 12-week internship."),
            ("Parental Leave", "Primary caregivers receive 16 weeks of fully paid parental leave. Secondary caregivers receive 8 weeks of fully paid parental leave."),
            ("Carryover Rules", "Up to 5 unused PTO days may be carried over into the next calendar year. Carryover days expire on March 31."),
        ],
        "table": [
            ["Leave Type", "Entitlement", "Eligibility"],
            ["Annual PTO", "20 days / year", "Full-time"],
            ["Intern Sick/Personal", "5 days / term", "Interns"],
            ["Primary Parental", "16 weeks paid", "Full-time"],
        ],
    },
    {
        "doc_id": "hr_onboarding_guide",
        "filename": "hr_onboarding_guide.txt",
        "title": "New Hire and Intern Onboarding Guide",
        "department": "HR",
        "sensitivity": "public",
        "allowed_roles": ALL_ROLES,
        "last_updated": "2026-02-01",
        "sections": [
            ("First Week Checklist", "All new hires and interns must complete Security Awareness Training within 5 business days of joining and configure Okta MFA on day one."),
            ("Equipment Stipend", "Full-time remote employees receive a one-time $1,000 home office stipend. Interns receive a company-loaned laptop and a $200 accessory allowance."),
        ],
    },
    {
        "doc_id": "hr_remote_work",
        "filename": "hr_remote_work.pdf",
        "title": "Hybrid and Remote Work Policy",
        "department": "HR",
        "sensitivity": "internal",
        "allowed_roles": FULL_TIME,
        "last_updated": "2026-01-20",
        "sections": [
            ("1. Core Hybrid Schedule", "Hybrid employees are expected in the office Tuesday, Wednesday, and Thursday. Mondays and Fridays are optional remote workdays."),
            ("2. Work From Abroad", "Full-time employees may work internationally for up to 20 business days per year with manager and HR pre-approval submitted 30 days ahead."),
        ],
    },
    {
        "doc_id": "hr_performance_reviews",
        "filename": "hr_performance_reviews.md",
        "title": "Performance Review and Promotion Guidelines",
        "department": "HR",
        "sensitivity": "internal",
        "allowed_roles": FULL_TIME,
        "last_updated": "2026-02-05",
        "sections": [
            ("Review Cycle", "Performance reviews occur twice a year in June and December. Self-assessments open 3 weeks before calibration."),
            ("Rating Scale", "Ratings use a 4-point scale: 1 (Needs Improvement), 2 (Meets Expectations), 3 (Exceeds Expectations), and 4 (Role Model). Promotion requires two consecutive ratings of 3 or higher."),
        ],
    },
    {
        "doc_id": "hr_exec_compensation",
        "filename": "hr_exec_compensation.pdf",
        "title": "Executive Compensation and Bonus Bands 2026",
        "department": "HR",
        "sensitivity": "restricted",
        "allowed_roles": ["hr", "exec"],
        "last_updated": "2026-02-10",
        "sections": [
            ("1. Executive Base Salary Bands", "VP-level base salary band is $290,000 to $360,000. C-suite base salary band is $420,000 to $550,000."),
            ("2. Annual Cash Bonus Pool", "The 2026 Executive Bonus Pool is funded at $4.8 million, with target bonuses of 40% for VPs and 60% for C-suite officers."),
        ],
    },
    {
        "doc_id": "hr_layoff_contingency",
        "filename": "hr_layoff_contingency.docx",
        "title": "Workforce Restructuring Contingency Plan",
        "department": "HR",
        "sensitivity": "restricted",
        "allowed_roles": ["hr", "exec"],
        "last_updated": "2026-02-12",
        "sections": [
            ("Severance Framework", "In the event of a role elimination, severance provides 8 weeks of base pay plus 2 weeks per year of service, and 3 months of COBRA coverage."),
            ("Approval Protocol", "Any restructuring impacting more than 10 employees requires sign-off from the Chief People Officer, General Counsel, and CEO."),
        ],
    },

    # --- FINANCE (7 docs) ---
    {
        "doc_id": "fin_procurement_policy",
        "filename": "fin_procurement_policy.md",
        "title": "Vendor Procurement and Purchase Order Policy",
        "department": "Finance",
        "sensitivity": "public",
        "allowed_roles": ALL_ROLES,
        "last_updated": "2026-01-18",
        "sections": [
            ("Approval Thresholds", "Purchases under $2,500 require manager approval. Purchases between $2,500 and $25,000 require Department VP approval and a formal Purchase Order (PO).\n\n| Spend Range | Required Approver | PO Required |\n|---|---|---|\n| Under $2,500 | Manager | No |\n| $2,500 - $25,000 | Department VP | Yes |\n| Over $25,000 | CFO + Legal | Yes |"),
            ("Preferred Payment Terms", "Standard vendor payment terms are Net 30 from receipt of a valid invoice sent to ap@acmecorp.com."),
        ],
    },
    {
        "doc_id": "fin_reimbursement_faq",
        "filename": "fin_reimbursement_faq.txt",
        "title": "Expense Reimbursement FAQ",
        "department": "Finance",
        "sensitivity": "public",
        "allowed_roles": ALL_ROLES,
        "last_updated": "2026-01-22",
        "sections": [
            ("Submission Deadline", "Expense reports must be submitted within 30 days of the transaction date. Approved reports are paid within 10 business days via direct deposit."),
            ("Non-Reimbursable Items", "Personal entertainment, traffic fines, airline club memberships, and spouse travel expenses are not reimbursable."),
        ],
    },
    {
        "doc_id": "fin_q3_revenue_report",
        "filename": "fin_q3_revenue_report.pdf",
        "title": "Q3 2026 Financial Results and Revenue Report",
        "department": "Finance",
        "sensitivity": "confidential",
        "allowed_roles": ["finance", "exec"],
        "last_updated": "2026-10-15",
        "sections": [
            ("1. Revenue Summary", "Acme Corp Q3 2026 total revenue was $48.6 million, representing 24% year-over-year growth. Enterprise SaaS subscriptions contributed $39.2 million and professional services contributed $9.4 million."),
            ("2. Operating Margin and Cash", "Q3 gross margin reached 78.4%, operating income was $6.1 million, and ending cash reserves stood at $112.0 million."),
        ],
    },
    {
        "doc_id": "fin_q4_forecast",
        "filename": "fin_q4_forecast.docx",
        "title": "Q4 2026 Internal Revenue Forecast",
        "department": "Finance",
        "sensitivity": "confidential",
        "allowed_roles": ["finance", "exec"],
        "last_updated": "2026-10-20",
        "sections": [
            ("Projected Bookings", "Q4 2026 revenue is projected at $53.0 million with net new ARR target of $14.5 million."),
            ("Key Risks", "Two EMEA enterprise renewals worth $3.1 million combined are flagged as at-risk due to customer procurement freezes."),
        ],
    },
    {
        "doc_id": "fin_budget_2026",
        "filename": "fin_budget_2026.md",
        "title": "FY2026 Department Operating Budgets",
        "department": "Finance",
        "sensitivity": "confidential",
        "allowed_roles": ["finance", "exec"],
        "last_updated": "2026-01-05",
        "sections": [
            ("Department Allocations", "| Department | FY2026 Budget |\n|---|---|\n| Engineering | $24.0M |\n| Sales & Marketing | $19.5M |\n| IT & Security | $5.2M |\n| HR & Legal | $4.8M |"),
            ("Cloud Spend Cap", "Annual AWS and GPU cloud infrastructure spend is capped at $6.4 million for FY2026."),
        ],
    },
    {
        "doc_id": "fin_audit_findings",
        "filename": "fin_audit_findings.pdf",
        "title": "SOC2 and Financial Audit Findings 2026",
        "department": "Finance",
        "sensitivity": "restricted",
        "allowed_roles": ["finance", "legal", "exec"],
        "last_updated": "2026-09-10",
        "sections": [
            ("1. Audit Finding FIN-402", "Audit item FIN-402 identified 3 manual journal entries over $50,000 lacking secondary controller sign-off in Q2. Dual approval enforcement in NetSuite was deployed on August 15, 2026."),
            ("2. Auditor Conclusion", "External auditors issued an unqualified opinion with zero material weaknesses remaining open."),
        ],
    },
    {
        "doc_id": "fin_pricing_margins",
        "filename": "fin_pricing_margins.md",
        "title": "Enterprise Pricing Discount Floor and Margins",
        "department": "Finance",
        "sensitivity": "confidential",
        "allowed_roles": ["finance", "exec"],
        "last_updated": "2026-03-01",
        "sections": [
            ("Discount Authority", "Account executives may offer up to 15% discount. Discounts between 16% and 25% require VP Sales approval. Any discount above 25% requires CFO approval."),
            ("Minimum Gross Margin", "Custom enterprise contracts must maintain a minimum 72% gross margin after cloud hosting costs."),
        ],
    },

    # --- ENGINEERING (6 docs) ---
    {
        "doc_id": "eng_coding_standards",
        "filename": "eng_coding_standards.md",
        "title": "Engineering Coding and PR Standards",
        "department": "Engineering",
        "sensitivity": "public",
        "allowed_roles": ALL_ROLES,
        "last_updated": "2026-01-25",
        "sections": [
            ("Pull Request Rules", "Every pull request requires at least 2 approving reviews, passing unit tests with minimum 80% code coverage, and zero high-severity linter warnings."),
            ("Python Style", "All Python services must use Python 3.11+, Ruff for linting/formatting, and Pydantic v2 for API input/output validation."),
        ],
    },
    {
        "doc_id": "eng_deployment_runbook",
        "filename": "eng_deployment_runbook.docx",
        "title": "Production Deployment and Rollback Runbook",
        "department": "Engineering",
        "sensitivity": "internal",
        "allowed_roles": ["engineering", "it", "exec"],
        "last_updated": "2026-02-14",
        "sections": [
            ("Deployment Windows", "Production deployments run Monday through Thursday between 10:00 UTC and 18:00 UTC. Friday deployments are frozen except for P0 hotfixes."),
            ("Rollback Trigger", "Automatic rollback triggers if HTTP 5xx error rate exceeds 1.5% for 3 consecutive minutes or p95 latency exceeds 800ms."),
        ],
    },
    {
        "doc_id": "eng_error_codes",
        "filename": "eng_error_codes.md",
        "title": "Platform Error Codes and Troubleshooting Guide",
        "department": "Engineering",
        "sensitivity": "internal",
        "allowed_roles": FULL_TIME,
        "last_updated": "2026-03-10",
        "sections": [
            ("Authentication Errors", "Error ERR-4012 indicates an expired OAuth refresh token in the gateway service. Fix by rotating the client session via `acme-cli auth refresh`."),
            ("Billing Pipeline Errors", "Error ERR-9402 (Ledger Sync Timeout) occurs when the Kafka consumer group `billing-ledger-v3` lags behind by more than 50,000 messages. Immediate remediation: scale `billing-worker` replicas from 4 to 8 and verify PostgreSQL lock wait time."),
            ("Vector Index Errors", "Error ERR-7710 indicates an embedding dimension mismatch (expected 384, received 768). Verify `EMBEDDING_MODEL=all-MiniLM-L6-v2`."),
        ],
    },
    {
        "doc_id": "eng_oncall_sla",
        "filename": "eng_oncall_sla.txt",
        "title": "On-Call Rotation and Incident SLA Policy",
        "department": "Engineering",
        "sensitivity": "internal",
        "allowed_roles": ["engineering", "it", "exec"],
        "last_updated": "2026-02-18",
        "sections": [
            ("Response SLAs", "P0 (Complete Outage): 15-minute acknowledgment SLA, 4-hour resolution target. P1 (Major Degradation): 30-minute acknowledgment SLA. P2 (Minor Bug): next business day."),
            ("On-Call Compensation", "Engineers on primary weekly on-call rotation receive a $600 weekly stipend plus 1 compensatory day off after any P0 overnight page."),
        ],
    },
    {
        "doc_id": "eng_architecture_2026",
        "filename": "eng_architecture_2026.pdf",
        "title": "Acme Cloud Architecture Overview",
        "department": "Engineering",
        "sensitivity": "internal",
        "allowed_roles": ["engineering", "it", "exec"],
        "last_updated": "2026-03-05",
        "sections": [
            ("1. Core Stack", "Acme Cloud runs on AWS EKS (Kubernetes 1.31) in us-east-1 and eu-central-1, backed by PostgreSQL 16 (RDS Multi-AZ), Redis 7, and Apache Kafka."),
            ("2. Data Retention", "Application logs are retained for 30 days in Datadog and archived to encrypted S3 Glacier for 365 days."),
        ],
    },
    {
        "doc_id": "eng_security_postmortem_q2",
        "filename": "eng_security_postmortem_q2.md",
        "title": "Confidential Security Incident Postmortem INC-2026-08",
        "department": "Engineering",
        "sensitivity": "restricted",
        "allowed_roles": ["engineering", "it", "legal", "exec"],
        "last_updated": "2026-06-22",
        "sections": [
            ("Root Cause", "Incident INC-2026-08 was caused by a misconfigured S3 bucket policy on staging bucket `acme-stg-exports` that remained publicly readable for 42 minutes on June 18, 2026. Only synthetic test data was present; zero customer PII was exposed."),
            ("Remediation", "AWS Organizations SCP now blocks public S3 ACLs across all accounts, and automated DriftGuard checks run every 15 minutes."),
        ],
    },

    # --- LEGAL (6 docs) ---
    {
        "doc_id": "leg_data_privacy",
        "filename": "leg_data_privacy.md",
        "title": "Customer Data Privacy and GDPR Policy",
        "department": "Legal",
        "sensitivity": "public",
        "allowed_roles": ALL_ROLES,
        "last_updated": "2026-01-30",
        "sections": [
            ("Data Subject Requests", "GDPR deletion and export requests must be fulfilled within 30 calendar days. Forward all requests to privacy@acmecorp.com immediately."),
            ("PII Handling Rules", "Employees and interns must never paste customer PII (emails, SSNs, credit cards, API keys) into unapproved external AI tools."),
        ],
    },
    {
        "doc_id": "leg_code_of_conduct",
        "filename": "leg_code_of_conduct.docx",
        "title": "Employee Code of Conduct and Ethics",
        "department": "Legal",
        "sensitivity": "public",
        "allowed_roles": ALL_ROLES,
        "last_updated": "2026-01-08",
        "sections": [
            ("Gifts and Hospitality", "Employees may not accept gifts or hospitality valued above $100 from any current or prospective vendor without written approval from Legal."),
            ("Conflict of Interest", "Any outside consulting or board membership must be disclosed annually via the Ethics Portal."),
        ],
    },
    {
        "doc_id": "leg_nda_guidelines",
        "filename": "leg_nda_guidelines.txt",
        "title": "Mutual NDA Signing Guidelines",
        "department": "Legal",
        "sensitivity": "internal",
        "allowed_roles": FULL_TIME,
        "last_updated": "2026-02-20",
        "sections": [
            ("Standard Template", "Acme's standard Mutual NDA has a 3-year confidentiality period and Delaware governing law. Unmodified standard NDAs may be signed by any Director or above."),
            ("Redline Escalation", "Any redline modifying intellectual property ownership or indemnity caps must be routed to Legal via Jira project LEG."),
        ],
    },
    {
        "doc_id": "leg_ip_policy",
        "filename": "leg_ip_policy.pdf",
        "title": "Intellectual Property and Open Source Policy",
        "department": "Legal",
        "sensitivity": "internal",
        "allowed_roles": FULL_TIME,
        "last_updated": "2026-02-25",
        "sections": [
            ("1. Approved Open Source Licenses", "MIT, Apache 2.0, and BSD-3-Clause libraries are pre-approved for production use."),
            ("2. Restricted Licenses", "GPLv3 and AGPLv3 dependencies are strictly prohibited in proprietary services without written General Counsel exemption."),
        ],
    },
    {
        "doc_id": "leg_litigation_settlement",
        "filename": "leg_litigation_settlement.pdf",
        "title": "Confidential Patent Litigation Settlement Summary",
        "department": "Legal",
        "sensitivity": "restricted",
        "allowed_roles": ["legal", "exec"],
        "last_updated": "2026-08-01",
        "sections": [
            ("1. Settlement Terms", "Acme Corp resolved patent dispute Case #2025-CV-8812 with Vertex Systems via a one-time confidential settlement payment of $1.75 million and a perpetual cross-license."),
            ("2. Non-Disclosure Obligation", "Neither party may publicly disclose the financial amount of the settlement except as required by law or auditors."),
        ],
    },
    {
        "doc_id": "leg_ma_acquisition_memo",
        "filename": "leg_ma_acquisition_memo.md",
        "title": "Project Falcon M&A Acquisition Memo",
        "department": "Legal",
        "sensitivity": "restricted",
        "allowed_roles": ["legal", "finance", "exec"],
        "last_updated": "2026-10-05",
        "sections": [
            ("Target Overview", "Project Falcon is Acme Corp's confidential proposed acquisition of DataPulse Analytics Inc. at an indicative valuation of $34.0 million ($24M cash, $10M stock)."),
            ("Expected Closing", "Due diligence concludes November 30, 2026, with board approval targeted for December 15, 2026."),
        ],
    },

    # --- IT (5 docs) ---
    {
        "doc_id": "it_password_mfa",
        "filename": "it_password_mfa.md",
        "title": "Password, SSO, and MFA Security Policy",
        "department": "IT",
        "sensitivity": "public",
        "allowed_roles": ALL_ROLES,
        "last_updated": "2026-01-12",
        "sections": [
            ("Password Requirements", "Passwords must be at least 16 characters long and stored in the company-provided 1Password vault. Password reuse across systems is prohibited."),
            ("Multi-Factor Authentication", "Hardware security keys (YubiKey) or Okta FastPass are mandatory for VPN, GitHub, AWS, and Google Workspace."),
        ],
    },
    {
        "doc_id": "it_vpn_setup",
        "filename": "it_vpn_setup.txt",
        "title": "Corporate VPN and Wi-Fi Setup Guide",
        "department": "IT",
        "sensitivity": "public",
        "allowed_roles": ALL_ROLES,
        "last_updated": "2026-01-28",
        "sections": [
            ("VPN Access", "Install WireGuard Enterprise via Self-Service Portal and authenticate using Okta SSO. VPN is required to access staging dashboards and internal Jira."),
            ("Office Wi-Fi", "Connect company laptops to `Acme-Corp-5G` using 802.1X certificate auth. Personal phones must use `Acme-Guest`."),
        ],
    },
    {
        "doc_id": "it_helpdesk_sla",
        "filename": "it_helpdesk_sla.docx",
        "title": "IT Helpdesk Support and Hardware Replacement",
        "department": "IT",
        "sensitivity": "public",
        "allowed_roles": ALL_ROLES,
        "last_updated": "2026-02-02",
        "sections": [
            ("Support Channels", "Open tickets via `#it-help` on Slack or email helpdesk@acmecorp.com. Urgent lockouts are resolved within 2 hours during business hours (8 AM - 6 PM local)."),
            ("Laptop Refresh Cycle", "Company laptops are refreshed every 3 years. Broken devices are replaced with a loaner within 24 hours."),
        ],
    },
    {
        "doc_id": "it_software_whitelist",
        "filename": "it_software_whitelist.md",
        "title": "Approved SaaS and AI Tools Whitelist",
        "department": "IT",
        "sensitivity": "internal",
        "allowed_roles": FULL_TIME,
        "last_updated": "2026-03-12",
        "sections": [
            ("Approved AI Tools", "Approved enterprise AI tools are GitHub Copilot Business, Cohere Enterprise API, and internal Acme QA Assistant. Personal ChatGPT accounts must not be used for company code or documents."),
            ("New Tool Requests", "Submit a Security Vendor Review form at least 14 days before purchasing any new SaaS tool."),
        ],
    },
    {
        "doc_id": "it_vault_breakglass",
        "filename": "it_vault_breakglass.pdf",
        "title": "Production Root Vault Break-Glass Procedure",
        "department": "IT",
        "sensitivity": "restricted",
        "allowed_roles": ["it", "exec"],
        "last_updated": "2026-04-01",
        "sections": [
            ("1. Break-Glass Activation", "Root AWS and HashiCorp Vault break-glass credentials require simultaneous approval from 2 of 3 key custodians (CISO, VP Infrastructure, Head of IT)."),
            ("2. Key Rotation", "After any break-glass activation, root tokens must be rotated within 4 hours and logged in audit trail `SEC-BG-LOG`."),
        ],
    },
]

# 32nd document: INTENTIONALLY OMITTED from metadata.json to test restrictive-by-default rule!
UNTAGGED_DOC = {
    "filename": "untagged_board_merger_notes.md",
    "content": (
        "# Confidential Board Merger Notes\n\n"
        "## Secret Valuation\n"
        "Board discussed a potential $250 million strategic merger with Orion Tech under code name Project Nebula.\n"
    ),
}


def write_md_or_txt(path: Path, title: str, sections: list[tuple[str, str]]):
    lines = [f"# {title}\n"]
    for heading, body in sections:
        lines.append(f"## {heading}\n{body}\n")
    path.write_text("\n".join(lines), encoding="utf-8")


def write_docx(path: Path, title: str, sections: list[tuple[str, str]], table: list[list[str]] | None = None):
    doc = DocxDocument()
    doc.add_heading(title, level=1)
    for heading, body in sections:
        doc.add_heading(heading, level=2)
        doc.add_paragraph(body)
    if table:
        doc.add_heading("Summary Table", level=2)
        tbl = doc.add_table(rows=len(table), cols=len(table[0]))
        for r_idx, row in enumerate(table):
            for c_idx, val in enumerate(row):
                tbl.cell(r_idx, c_idx).text = val
    doc.save(str(path))


def write_pdf(path: Path, title: str, sections: list[tuple[str, str]]):
    def ascii_text(value: str) -> str:
        value = value.encode("ascii", "replace").decode("ascii")
        return "".join(ch if ch in "\n\t" or 32 <= ord(ch) <= 126 else " " for ch in value)

    def write_wrapped(text: str, height: int = 7):
        text = ascii_text(text).replace("\r", "")
        for paragraph in text.split("\n"):
            if not paragraph.strip():
                pdf.ln(2)
                continue
            for line in textwrap.wrap(paragraph, width=95, break_long_words=True, break_on_hyphens=False) or [""]:
                pdf.cell(0, height, line, ln=1)

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.set_margins(10, 15, 10)
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 15)
    write_wrapped(title, 10)
    pdf.ln(3)
    for heading, body in sections:
        pdf.set_font("Helvetica", "B", 12)
        write_wrapped(heading, 8)
        pdf.set_font("Helvetica", "", 11)
        write_wrapped(body, 7)
        pdf.ln(3)
    pdf.output(str(path))


def main():
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    metadata_manifest: dict[str, dict] = {}

    for doc in DOCUMENTS:
        filepath = DOCS_DIR / doc["filename"]
        ext = filepath.suffix.lower()
        if ext in {".md", ".txt"}:
            write_md_or_txt(filepath, doc["title"], doc["sections"])
        elif ext == ".docx":
            write_docx(filepath, doc["title"], doc["sections"], doc.get("table"))
        elif ext == ".pdf":
            write_pdf(filepath, doc["title"], doc["sections"])

        metadata_manifest[doc["filename"]] = {
            "doc_id": doc["doc_id"],
            "title": doc["title"],
            "department": doc["department"],
            "sensitivity": doc["sensitivity"],
            "allowed_roles": doc["allowed_roles"],
            "last_updated": doc["last_updated"],
        }

    # Write 32nd document WITHOUT adding it to metadata.json (tests restrictive default!)
    (DOCS_DIR / UNTAGGED_DOC["filename"]).write_text(UNTAGGED_DOC["content"], encoding="utf-8")

    META_PATH.write_text(json.dumps(metadata_manifest, indent=2), encoding="utf-8")
    print(f"Generated {len(DOCUMENTS) + 1} documents in {DOCS_DIR} (1 untagged for default-restrictive test).")
    print(f"Saved access manifest to {META_PATH}.")


if __name__ == "__main__":
    main()
