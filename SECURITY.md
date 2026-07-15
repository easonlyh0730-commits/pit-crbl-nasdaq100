# Security and Data Handling

## Never Commit

- API keys, tokens, passwords, cookies, certificates, or `.env` files
- Personal filesystem paths, emails, account identifiers, or brokerage details
- Paper-trading state, holdings, trades, or live-price snapshots
- Raw or derived datasets whose license does not permit redistribution
- Trained models if their data license prohibits redistribution
- Local scheduler, Codex automation, editor, or cloud credential files

## Repository Defaults

The `.gitignore` excludes credentials, provider CSV files, reports, model artifacts, and paper-trading state. This is a safeguard, not a substitute for reviewing staged files.

Before every public push:

```bash
git status --short
git diff --cached
python scripts/security_scan.py
```

If a credential has ever been committed, removing the current file is not enough. Revoke the credential, rotate it, and remove it from Git history before publishing.

## Reporting

Please open a private security advisory for credential exposure or a vulnerability that could cause unintended order execution. This repository intentionally contains no live brokerage connector.
