# Confidential Security Incident Postmortem INC-2026-08

## Root Cause
Incident INC-2026-08 was caused by a misconfigured S3 bucket policy on staging bucket `acme-stg-exports` that remained publicly readable for 42 minutes on June 18, 2026. Only synthetic test data was present; zero customer PII was exposed.

## Remediation
AWS Organizations SCP now blocks public S3 ACLs across all accounts, and automated DriftGuard checks run every 15 minutes.
