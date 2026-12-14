# Platform Error Codes and Troubleshooting Guide

## Authentication Errors
Error ERR-4012 indicates an expired OAuth refresh token in the gateway service. Fix by rotating the client session via `acme-cli auth refresh`.

## Billing Pipeline Errors
Error ERR-9402 (Ledger Sync Timeout) occurs when the Kafka consumer group `billing-ledger-v3` lags behind by more than 50,000 messages. Immediate remediation: scale `billing-worker` replicas from 4 to 8 and verify PostgreSQL lock wait time.

## Vector Index Errors
Error ERR-7710 indicates an embedding dimension mismatch (expected 384, received 768). Verify `EMBEDDING_MODEL=all-MiniLM-L6-v2`.
