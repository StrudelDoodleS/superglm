"""Run strict pip-audit and report the one temporary Pillow exception in CI."""

import json
import os
import subprocess
import sys
from datetime import UTC, date, datetime

PILLOW_ADVISORY = "GHSA-rr9w-vmjp-9cg9"
EXPIRES = date(2027, 1, 10)


def audit_status(status: int, output: str, event: str, today: date) -> int:
    """Keep the scanner's failure unless its entire report matches the exception."""
    # pip-audit also exits 1 on collection errors, without a JSON report.
    if status != 1 or not output:
        return status

    findings = [
        (package["name"], package["version"], vuln["id"], vuln["fix_versions"])
        for package in json.loads(output)["dependencies"]
        for vuln in package["vulns"]
    ]
    # Matplotlib pulls in Pillow. SuperGLM does not use the affected ImageMath
    # operations. Keep scheduled and manual audits strict while awaiting a release.
    if (
        event in {"pull_request", "push"}
        and today < EXPIRES
        and findings == [("pillow", "13.0.0", PILLOW_ADVISORY, [])]
    ):
        print(
            f"::warning::Pillow 13.0.0 {PILLOW_ADVISORY} has no listed fix. "
            f"Upgrade when patched. This exception expires {EXPIRES} UTC."
        )
        return 0

    for package, version, advisory, fixes in findings:
        print(f"{package} {version} {advisory} (fix versions: {', '.join(fixes) or 'none'})")
    return status


if __name__ == "__main__":
    audit = subprocess.run(
        [
            "uvx",
            "--from",
            "pip-audit==2.9.0",
            "pip-audit",
            "--strict",
            "--progress-spinner=off",
            "--format=json",
            "--desc=off",
            *sys.argv[1:],
        ],
        stdout=subprocess.PIPE,
        text=True,
    )
    sys.exit(
        audit_status(
            audit.returncode,
            audit.stdout,
            os.getenv("GITHUB_EVENT_NAME", ""),
            datetime.now(UTC).date(),
        )
    )
