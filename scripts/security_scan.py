from __future__ import annotations

import re
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SKIP_PARTS = {".git", ".venv", "venv", "__pycache__"}
SKIP_FILES = {Path("scripts/security_scan.py"), Path(".env.example")}
FORBIDDEN_PREFIXES = [
    Path("data/connectors/financial_datasets/prices"),
    Path("data/raw"),
    Path("data/processed"),
    Path("models"),
    Path("reports"),
]
PATTERNS = {
    "private key": re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    "OpenAI-style secret": re.compile(r"\bsk-[A-Za-z0-9_-]{16,}"),
    "GitHub token": re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}"),
    "assigned credential": re.compile(
        r"(?i)(?:api[_-]?key|access[_-]?token|secret|password)\s*[:=]\s*[\"']?[^\s\"']{8,}"
    ),
    "bearer token": re.compile(r"(?i)authorization\s*[:=]\s*[\"']?bearer\s+\S+"),
    "personal Windows path": re.compile(r"(?i)[A-Z]:\\Users\\[^\\\s]+"),
    "email address": re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
}


def main() -> int:
    findings = []
    for path in ROOT.rglob("*"):
        if not path.is_file() or any(part in SKIP_PARTS for part in path.parts):
            continue
        relative = path.relative_to(ROOT)
        if relative in SKIP_FILES:
            continue
        if any(relative == prefix or prefix in relative.parents for prefix in FORBIDDEN_PREFIXES):
            findings.append(f"forbidden generated/data path: {relative}")
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        for label, pattern in PATTERNS.items():
            if pattern.search(text):
                findings.append(f"{label}: {relative}")

    if findings:
        print("Security scan failed:")
        for finding in sorted(set(findings)):
            print(f"- {finding}")
        return 1
    print("Security scan passed: no credentials, personal paths, or forbidden data artifacts found.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
