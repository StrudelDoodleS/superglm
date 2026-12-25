# Security Policy

## Supported Versions

Only the latest released minor version is supported for security fixes.

## Reporting a vulnerability

Please report suspected vulnerabilities privately to the repository owner. Do not open public
issues for suspected vulnerabilities until a fix or disclosure plan is agreed.

## Security Controls

This repository uses a supply-chain security evidence workflow on pull requests, `master`
pushes, scheduled runs, and manual dispatch. The controls are intended to produce auditable
evidence for model-risk and software-governance review. They do not mathematically prove the
absence of malicious code.

Current controls include:

- CodeQL code scanning for common vulnerable code patterns.
- Dependency vulnerability scanning with `pip-audit`.
- Dependency review on pull requests.
- OpenSSF Scorecard reporting.
- CycloneDX SBOM generation.
- Package build/content checks for wheel and source distributions.
- Restricted GitHub Actions token permissions.
- CODEOWNERS coverage for workflow, packaging, and package-source changes.

### Temporary Pillow advisory

Matplotlib installs Pillow. SuperGLM does not call the ImageMath operations in
[GHSA-rr9w-vmjp-9cg9](https://github.com/advisories/GHSA-rr9w-vmjp-9cg9).
Until 10 January 2027 UTC, pull requests and pushes report a warning only when
that advisory on Pillow 13.0.0 is the audit's sole finding and has no listed fix.
Scheduled and manual audits still fail on it. When a fix is available, update
the lock and remove the exception from [the audit script](scripts/run_pip_audit.py).

## Release Provenance

Release artifact attestation and signed provenance should be added when the project has a
formal package publishing workflow. Until then, the security workflow builds and inspects local
wheel and source-distribution artifacts as governance evidence.
