"""Refresh ``.test_durations`` from the per-test times CI measured.

``scripts/run_test_suite.py`` divides the test files across CI's jobs using the
total seconds ``.test_durations`` records for each file's tests. Those times are
only useful when they reflect what CI runners see, so rebuild the file from the
``pytest-results*.xml`` reports the shards upload (artifact
``pytest-<os>-<arch>-py<version>-<group>``, kept for 7 days):

    uv run python scripts/update_test_durations.py --run 39563911618 --run 39560218439
    uv run python scripts/update_test_durations.py path/to/junit-dir-or-file ...

``--run`` downloads a CI run's artifacts with ``gh``. On master, the Python 3.12
job runs under coverage, which slows pure-Python tests far more than numerical
ones, so it is dropped from master runs rather than scaled.

One duration per test: the mean over every runtime and run that executed it. The
shared fixtures that tests build lazily (an ``lru_cache`` reference) are paid by
whichever test reaches them first on a worker, so one test's time is not a property
of the test; the mean keeps its share of that cost in the expected shard total, which
the median discards and which leave-one-run-out replay of CI shows to balance
shards better. A test CI skipped keeps its CI time (about zero), not a local one;
an entry for a test CI never ran is kept as it stands.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import statistics
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COVERAGE_RUNTIME = "-py3.12-"  # the master run measures this one under coverage
MASTER_EVENTS = ("schedule", "workflow_dispatch")  # events that run ci.yml on master
DEFAULT_MIN_COVERAGE = 0.995
PR_BRANCH = "ci/refresh-test-durations"
BOT_NAME = "github-actions[bot]"
BOT_EMAIL = "41898282+github-actions[bot]@users.noreply.github.com"


@dataclass(frozen=True)
class CoverageReport:
    """Coverage of collected non-browser tests in ``.test_durations``."""

    collected: int
    missing: tuple[str, ...]

    @property
    def covered(self) -> int:
        return self.collected - len(self.missing)

    @property
    def ratio(self) -> float:
        return self.covered / self.collected if self.collected else 0.0

    def meets(self, min_coverage: float) -> bool:
        return self.collected > 0 and self.covered >= min_coverage * self.collected


def collect_non_browser_nodeids(root: Path = ROOT) -> set[str]:
    """Return the non-browser pytest node ids collected from ``tests/``."""
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "tests/",
            "--collect-only",
            "-qq",
            "--no-cov",
            "-m",
            "not browser",
        ],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
        # Guard against a hang while leaving room for cold compilation in a new worktree.
        timeout=600,
    )
    return {
        line for line in completed.stdout.splitlines() if line.startswith("tests/") and "::" in line
    }


def duration_coverage(collected: set[str], recorded: dict[str, float]) -> CoverageReport:
    """Measure how many collected node ids already have an entry in ``recorded``."""
    missing = tuple(sorted(collected - recorded.keys()))
    return CoverageReport(collected=len(collected), missing=missing)


def latest_master_ci_run(repo: str | None = None) -> str:
    """Return the databaseId of the latest green nightly CI run on ``master``."""
    scope = ["--repo", repo] if repo else []
    completed = subprocess.run(
        [
            "gh",
            "run",
            "list",
            *scope,
            "--workflow",
            "ci.yml",
            "--branch",
            "master",
            "--event",
            "schedule",
            "--status",
            "success",
            "--limit",
            "1",
            "--json",
            "databaseId",
            "--jq",
            ".[0].databaseId // empty",
        ],
        check=True,
        capture_output=True,
        text=True,
        cwd=ROOT,
    )
    run_id = completed.stdout.strip()
    if not re.fullmatch(r"\d+", run_id):
        raise RuntimeError("no successful nightly CI run found on master")
    return run_id


def render_pr_body(
    run_ids: list[str],
    before: CoverageReport | None,
    after: CoverageReport | None,
    *,
    repo: str | None = None,
    server_url: str = "https://github.com",
) -> str:
    """Build the pull request body for an automated ``.test_durations`` refresh."""
    lines = [
        "## Summary",
        "",
        "Automated refresh of `.test_durations`, which balances test files across CI's jobs.",
        "",
    ]
    if run_ids:
        links = [
            f"[`{run_id}`]({server_url}/{repo}/actions/runs/{run_id})" if repo else f"`{run_id}`"
            for run_id in run_ids
        ]
        lines.append(f"- Source green `CI` run: {', '.join(links)}")
    if before is not None:
        lines.append(
            f"- Coverage before: `{before.ratio:.2%}` "
            f"(`{before.covered}/{before.collected}`, `{len(before.missing)}` missing)"
        )
    if after is not None:
        lines.append(
            f"- Coverage after: `{after.ratio:.2%}` "
            f"(`{after.covered}/{after.collected}`, `{len(after.missing)}` missing)"
        )
    lines.extend(
        [
            "",
            "## Release impact",
            "",
            "Release impact: `release:none`",
            "",
            "### Rationale",
            "",
            "Refreshes CI test-splitting duration metadata only; no packaged runtime or public API change.",
            "",
            "### Compatibility and migration",
            "",
            "None.",
            "",
            "## Validation",
            "",
            "- Generated by `scripts/update_test_durations.py` from green `master` CI shard junit artifacts.",
            "",
            "> Note: Pull requests opened with the default `GITHUB_TOKEN` do not trigger required `pull_request` CI checks automatically unless closed and reopened, or unless `TEST_DURATIONS_BOT_TOKEN` is configured.",
        ]
    )
    return "\n".join(lines) + "\n"


def _pr_gh_env() -> dict[str, str] | None:
    """Environment for ``gh pr`` commands, preferring ``PR_TOKEN`` over ``GH_TOKEN``."""
    pr_token = os.environ.get("PR_TOKEN", "").strip()
    if not pr_token:
        return None
    return {**os.environ, "GH_TOKEN": pr_token}


def _resolve_repo(repo: str | None) -> str:
    """Return ``OWNER/NAME`` from ``repo`` or the checkout's default GitHub repository."""
    if repo:
        return repo
    resolved = subprocess.run(
        ["gh", "repo", "view", "--json", "nameWithOwner", "--jq", ".nameWithOwner"],
        check=True,
        capture_output=True,
        text=True,
        cwd=ROOT,
    ).stdout.strip()
    if not resolved or "/" not in resolved:
        raise RuntimeError(f"could not determine repository name: {resolved!r}")
    return resolved


def validate_green_master_run(
    run_id: str,
    *,
    repo: str | None = None,
    base_branch: str = "master",
) -> None:
    """Verify ``run_id`` is a green nightly or manual ``ci.yml`` run on ``base_branch``.

    Rejects failed, pull-request, fork, and other-workflow runs.
    """
    target_repo = _resolve_repo(repo)
    data = json.loads(
        subprocess.run(
            ["gh", "api", f"repos/{target_repo}/actions/runs/{run_id}"],
            check=True,
            capture_output=True,
            text=True,
            cwd=ROOT,
        ).stdout
    )
    problems: list[str] = []
    if data.get("path") != ".github/workflows/ci.yml":
        problems.append(
            f"workflow path is {data.get('path')!r}, expected '.github/workflows/ci.yml'"
        )
    head_repo = (data.get("head_repository") or {}).get("full_name")
    if not isinstance(head_repo, str) or head_repo.lower() != target_repo.lower():
        problems.append(f"head_repository is {head_repo!r}, expected {target_repo!r}")
    if data.get("head_branch") != base_branch:
        problems.append(f"head_branch is {data.get('head_branch')!r}, expected {base_branch!r}")
    if data.get("event") not in MASTER_EVENTS:
        expected = " or ".join(map(repr, MASTER_EVENTS))
        problems.append(f"event is {data.get('event')!r}, expected {expected}")
    if data.get("status") != "completed" or data.get("conclusion") != "success":
        problems.append(
            f"status/conclusion is {data.get('status')!r}/{data.get('conclusion')!r}, "
            "expected 'completed'/'success'"
        )
    if problems:
        raise RuntimeError(
            f"run {run_id} is not a green {base_branch} CI run in {target_repo}: "
            + "; ".join(problems)
        )


def _open_refresh_prs(repo: str | None, base_branch: str, pr_branch: str) -> list[dict]:
    """Return same-repository open pull requests targeting ``base_branch`` from ``pr_branch``."""
    scope = ["--repo", repo] if repo else []
    prs = json.loads(
        subprocess.run(
            [
                "gh",
                "pr",
                "list",
                *scope,
                "--base",
                base_branch,
                "--head",
                pr_branch,
                "--state",
                "open",
                "--json",
                "number,url,isCrossRepository,headRepositoryOwner,headRepository",
            ],
            check=True,
            capture_output=True,
            text=True,
            cwd=ROOT,
            env=_pr_gh_env(),
        ).stdout
    )
    return [pr for pr in prs if not pr.get("isCrossRepository", True)]


def _remote_branch_state(pr_branch: str, rel_path: str) -> tuple[str, dict[str, float] | None]:
    """Fetch ``origin/<pr_branch>`` once and return ``(remote_sha, parsed_durations_or_none)``."""
    fetched = subprocess.run(
        [
            "git",
            "fetch",
            "--no-tags",
            "origin",
            f"refs/heads/{pr_branch}:refs/remotes/origin/{pr_branch}",
        ],
        check=False,
        capture_output=True,
        text=True,
        cwd=ROOT,
    )
    if fetched.returncode != 0:
        return "", None
    rev = subprocess.run(
        ["git", "rev-parse", f"refs/remotes/origin/{pr_branch}"],
        check=False,
        capture_output=True,
        text=True,
        cwd=ROOT,
    )
    if rev.returncode != 0:
        return "", None
    remote_sha = rev.stdout.strip()
    shown = subprocess.run(
        ["git", "show", f"{remote_sha}:{rel_path}"],
        check=False,
        capture_output=True,
        text=True,
        cwd=ROOT,
    )
    if shown.returncode != 0:
        return remote_sha, None
    try:
        data = json.loads(shown.stdout)
    except json.JSONDecodeError:
        return remote_sha, None
    return remote_sha, (data if isinstance(data, dict) else None)


def _remote_branch_durations(pr_branch: str, rel_path: str) -> dict[str, float] | None:
    """Read ``rel_path`` from ``origin/<pr_branch>`` if fetchable and valid JSON, else None."""
    _, data = _remote_branch_state(pr_branch, rel_path)
    return data


def _fetch_base_commit(base_branch: str) -> str:
    """Fetch ``origin/<base_branch>`` and return its commit SHA."""
    subprocess.run(
        [
            "git",
            "fetch",
            "--no-tags",
            "origin",
            f"refs/heads/{base_branch}:refs/remotes/origin/{base_branch}",
        ],
        check=True,
        cwd=ROOT,
    )
    return subprocess.run(
        ["git", "rev-parse", f"refs/remotes/origin/{base_branch}"],
        check=True,
        capture_output=True,
        text=True,
        cwd=ROOT,
    ).stdout.strip()


def _verified_base_commit(base_branch: str) -> str:
    """Fetch ``origin/<base_branch>`` and verify a clean checkout whose ``HEAD`` matches it."""
    base_commit = _fetch_base_commit(base_branch)
    head_commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
        cwd=ROOT,
    ).stdout.strip()
    if head_commit != base_commit:
        raise RuntimeError(
            f"refusing --open-pr: checkout HEAD ({head_commit[:12]}) does not match "
            f"origin/{base_branch} ({base_commit[:12]}); check out origin/{base_branch} first"
        )
    dirty = subprocess.run(
        ["git", "status", "--porcelain"],
        check=True,
        capture_output=True,
        text=True,
        cwd=ROOT,
    ).stdout.strip()
    if dirty:
        raise RuntimeError(
            f"refusing --open-pr: checkout has local modifications; "
            f"run from a clean checkout of origin/{base_branch}"
        )
    return base_commit


def _durations_at_commit(commit: str, rel_path: str) -> dict[str, float]:
    """Read JSON duration manifest at ``commit:rel_path`` (or ``{}`` if absent)."""
    shown = subprocess.run(
        ["git", "show", f"{commit}:{rel_path}"],
        check=False,
        capture_output=True,
        text=True,
        cwd=ROOT,
    )
    if shown.returncode != 0:
        return {}
    data = json.loads(shown.stdout)
    return data if isinstance(data, dict) else {}


def _remote_head_sha(branch: str) -> str:
    """Return the current SHA of ``refs/heads/<branch>`` on ``origin``, or ``""`` if absent."""
    listed = subprocess.run(
        ["git", "ls-remote", "--heads", "origin", f"refs/heads/{branch}"],
        check=True,
        capture_output=True,
        text=True,
        cwd=ROOT,
    ).stdout.strip()
    if not listed:
        return ""
    return listed.splitlines()[0].split()[0]


def _remote_base_matches(base_branch: str, base_commit: str, action: str) -> bool:
    """Verify ``origin/<base_branch>`` still exists and points to ``base_commit`` (fail closed)."""
    current_base = _remote_head_sha(base_branch)
    if not current_base or current_base != base_commit:
        observed = current_base[:12] if current_base else "missing"
        print(
            f"origin/{base_branch} moved or is missing ({base_commit[:12]} -> {observed}); "
            f"skipping {action}"
        )
        return False
    return True


def close_stale_refresh_pr(
    *,
    repo: str | None = None,
    base_branch: str = "master",
    base_commit: str | None = None,
    pr_branch: str = PR_BRANCH,
    coverage: CoverageReport | None = None,
    min_coverage: float | None = None,
) -> str:
    """Close any same-repo open automated refresh PR on ``pr_branch`` once ``base_branch`` recovers."""
    existing = _open_refresh_prs(repo, base_branch, pr_branch)
    if not existing:
        return "none"
    if base_commit is not None and not _remote_base_matches(
        base_branch, base_commit, "stale PR closure"
    ):
        return "stale-base"

    scope = ["--repo", repo] if repo else []
    if coverage is not None and min_coverage is not None:
        comment = (
            f"Closing: `{base_branch}` `.test_durations` already covers {coverage.ratio:.2%} "
            f"({coverage.covered}/{coverage.collected}) >= {min_coverage:.2%}, so this refresh "
            "PR is no longer needed."
        )
    else:
        comment = (
            f"Closing: `{base_branch}` `.test_durations` already meets the coverage threshold."
        )

    for pr in existing:
        number = str(pr["number"])
        subprocess.run(
            ["gh", "pr", "close", *scope, number, "--comment", comment],
            check=True,
            cwd=ROOT,
            env=_pr_gh_env(),
        )
        print(f"closed stale open PR #{number} ({pr.get('url', pr_branch)})")
    return "closed"


def sync_refresh_pr(
    *,
    output_path: Path,
    run_ids: list[str],
    before: CoverageReport | None,
    after: CoverageReport | None,
    collected: set[str] | None = None,
    min_coverage: float | None = None,
    repo: str | None = None,
    base_branch: str = "master",
    base_commit: str | None = None,
    pr_branch: str = PR_BRANCH,
    dry_run: bool = False,
    server_url: str = "https://github.com",
) -> str:
    """Create a commit on ``origin/<base_branch>`` touching only ``output_path``, push it to
    ``pr_branch`` with ``--force-with-lease``, and create or update one same-repo open PR."""
    if dry_run:
        print(
            f"dry run: would commit {output_path.name} on {pr_branch} and sync PR to {base_branch}"
        )
        return "dry-run"

    resolved_output = output_path.resolve()
    resolved_root = ROOT.resolve()
    rel_path = (
        resolved_output.relative_to(resolved_root).as_posix()
        if resolved_output.is_relative_to(resolved_root)
        else str(resolved_output)
    )

    if base_commit is None:
        base_commit = _fetch_base_commit(base_branch)
    elif not _remote_base_matches(base_branch, base_commit, "PR publication"):
        return "stale-base"

    base_blob = subprocess.run(
        ["git", "show", f"{base_commit}:{rel_path}"],
        check=False,
        capture_output=True,
        cwd=ROOT,
    )
    new_bytes = resolved_output.read_bytes()
    if base_blob.returncode == 0 and base_blob.stdout == new_bytes:
        print(f"no changes to {rel_path} vs origin/{base_branch}; skipping PR")
        return "unchanged"

    # Inspect the remote branch state BEFORE listing PRs so a concurrent publisher
    # cannot push a branch and open a sufficient PR between PR listing and branch
    # inspection and get overwritten under its own freshly-read SHA.
    expected_remote_sha, remote_recorded = _remote_branch_state(pr_branch, rel_path)
    existing = _open_refresh_prs(repo, base_branch, pr_branch)
    if (
        existing
        and collected is not None
        and min_coverage is not None
        and remote_recorded is not None
    ):
        remote_cov = duration_coverage(collected, remote_recorded)
        if remote_cov.meets(min_coverage):
            number = str(existing[0]["number"])
            print(
                f"open PR #{number} already covers {remote_cov.ratio:.2%} "
                f"({remote_cov.covered}/{remote_cov.collected}) >= {min_coverage:.2%}; "
                "keeping open PR untouched"
            )
            return "kept"

    run_suffix = f" from master run {run_ids[0]}" if len(run_ids) == 1 else ""
    commit_message = f"CI: refresh .test_durations{run_suffix}"
    pr_title = "CI: refresh .test_durations"
    pr_body = render_pr_body(run_ids, before, after, repo=repo, server_url=server_url)

    # Build a single-file commit parented strictly on origin/<base_branch> via a temporary index
    # so unrelated local commits, staged files, and the caller's checked-out branch are untouched.
    with tempfile.TemporaryDirectory() as tmp:
        index_env = {**os.environ, "GIT_INDEX_FILE": str(Path(tmp) / "index")}
        subprocess.run(["git", "read-tree", base_commit], check=True, cwd=ROOT, env=index_env)
        blob_sha = subprocess.run(
            ["git", "hash-object", "-w", "--", str(resolved_output)],
            check=True,
            capture_output=True,
            text=True,
            cwd=ROOT,
        ).stdout.strip()
        subprocess.run(
            ["git", "update-index", "--add", "--cacheinfo", f"100644,{blob_sha},{rel_path}"],
            check=True,
            cwd=ROOT,
            env=index_env,
        )
        tree_sha = subprocess.run(
            ["git", "write-tree"],
            check=True,
            capture_output=True,
            text=True,
            cwd=ROOT,
            env=index_env,
        ).stdout.strip()

    commit_sha = subprocess.run(
        [
            "git",
            "-c",
            f"user.name={BOT_NAME}",
            "-c",
            f"user.email={BOT_EMAIL}",
            "commit-tree",
            tree_sha,
            "-p",
            base_commit,
            "-m",
            commit_message,
        ],
        check=True,
        capture_output=True,
        text=True,
        cwd=ROOT,
    ).stdout.strip()

    if not _remote_base_matches(base_branch, base_commit, "PR publication before push"):
        return "stale-base"

    lease = f"--force-with-lease=refs/heads/{pr_branch}:{expected_remote_sha}"
    subprocess.run(
        ["git", "push", lease, "origin", f"{commit_sha}:refs/heads/{pr_branch}"],
        check=True,
        cwd=ROOT,
    )

    scope = ["--repo", repo] if repo else []
    pr_env = _pr_gh_env()
    if existing:
        number = str(existing[0]["number"])
        subprocess.run(
            [
                "gh",
                "pr",
                "edit",
                *scope,
                number,
                "--title",
                pr_title,
                "--body",
                pr_body,
            ],
            check=True,
            cwd=ROOT,
            env=pr_env,
        )
        print(f"updated open PR #{number} ({existing[0].get('url', pr_branch)})")
        return "updated"

    subprocess.run(
        [
            "gh",
            "pr",
            "create",
            *scope,
            "--base",
            base_branch,
            "--head",
            pr_branch,
            "--title",
            pr_title,
            "--body",
            pr_body,
        ],
        check=True,
        cwd=ROOT,
        env=pr_env,
    )
    print(f"created PR from {pr_branch} -> {base_branch}")
    return "created"


def node_id(classname: str, name: str) -> str | None:
    """The pytest node id of a junit test case, found by matching the dotted classname to a file."""
    parts = classname.split(".")
    for i in range(len(parts), 0, -1):
        path = "/".join(parts[:i]) + ".py"
        if (ROOT / path).is_file():
            return "::".join([path, *parts[i:], name])
    return None  # a module skipped at collection has no classname


def download(run: str, repo: str | None, into: Path) -> list[Path]:
    """Download one CI run's junit files, dropping the coverage runtime on master runs."""
    scope = ["--repo", repo] if repo else []
    subprocess.run(
        ["gh", "run", "download", run, *scope, "-p", "pytest-*", "-D", str(into / run)],
        check=True,
        cwd=ROOT,
    )
    event = subprocess.run(
        ["gh", "run", "view", run, *scope, "--json", "event", "--jq", ".event"],
        check=True,
        capture_output=True,
        text=True,
        cwd=ROOT,
    ).stdout.strip()
    files = sorted((into / run).rglob("pytest-results*.xml"))
    return [f for f in files if event == "pull_request" or COVERAGE_RUNTIME not in str(f)]


def read_times(files: list[Path]) -> tuple[dict[str, list[float]], set[str]]:
    """Every observed time of each node id, and the case names that matched no file."""
    times: dict[str, list[float]] = {}
    unmapped: set[str] = set()
    for file in files:
        seen: dict[str, float] = {}
        for case in ET.parse(file).getroot().iter("testcase"):
            nid = node_id(case.get("classname", ""), case.get("name", ""))
            if nid is None:
                unmapped.add(f"{case.get('classname', '')}::{case.get('name')}")
            else:
                seen[nid] = seen.get(nid, 0.0) + float(case.get("time", 0))
        for nid, seconds in seen.items():
            times.setdefault(nid, []).append(seconds)
    return times, unmapped


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("paths", nargs="*", type=Path, help="junit files or directories of them")
    parser.add_argument("--run", action="append", default=[], help="CI run id to download")
    parser.add_argument(
        "--latest-master-run",
        action="store_true",
        help="use the latest green nightly CI run on master when no paths or --run are given",
    )
    parser.add_argument(
        "--if-coverage-below",
        type=float,
        default=None,
        metavar="RATIO",
        help="skip refresh when .test_durations already covers at least RATIO of collected tests",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="compute the refresh without writing .test_durations or pushing/opening a PR",
    )
    parser.add_argument(
        "--open-pr",
        action="store_true",
        help="commit .test_durations to --pr-branch and open or update one PR against --base-branch",
    )
    parser.add_argument(
        "--require-green-master-run",
        action="store_true",
        help="validate each --run id is a green nightly or manual ci.yml run on --base-branch",
    )
    parser.add_argument(
        "--pr-branch",
        default=PR_BRANCH,
        help=f"branch name used with --open-pr (default: {PR_BRANCH})",
    )
    parser.add_argument(
        "--base-branch",
        default="master",
        help="base branch used with --open-pr (default: master)",
    )
    parser.add_argument("--repo", help="OWNER/NAME for --run (default: the checkout's remote)")
    parser.add_argument("--output", type=Path, default=ROOT / ".test_durations")
    args = parser.parse_args(argv)

    if args.if_coverage_below is not None and not (
        math.isfinite(args.if_coverage_below) and 0.0 < args.if_coverage_below <= 1.0
    ):
        parser.error("--if-coverage-below must be a finite number in (0, 1]")

    runs = [run.strip() for run in args.run]
    for run in runs:
        if not re.fullmatch(r"\d+", run):
            parser.error(f"invalid --run id: {run!r}")

    args.output = args.output.resolve()
    base_commit: str | None = None
    if args.open_pr and not args.dry_run:
        base_commit = _verified_base_commit(args.base_branch)
        resolved_root = ROOT.resolve()
        if not args.output.is_relative_to(resolved_root):
            raise RuntimeError(
                f"refusing --open-pr: --output ({args.output}) must be inside "
                f"repository checkout {ROOT}"
            )
        rel_out = args.output.relative_to(resolved_root).as_posix()
        recorded = _durations_at_commit(base_commit, rel_out)
    else:
        recorded = (
            json.loads(args.output.read_text(encoding="utf-8")) if args.output.exists() else {}
        )
    collected: set[str] | None = None
    before: CoverageReport | None = None
    if args.if_coverage_below is not None:
        collected = collect_non_browser_nodeids(ROOT)
        if not collected:
            raise RuntimeError(
                "pytest collected zero non-browser tests; refusing to evaluate coverage"
            )
        before = duration_coverage(collected, recorded)
        if before.meets(args.if_coverage_below):
            print(
                f"{args.output.name} covers {before.ratio:.2%} "
                f"({before.covered}/{before.collected}, {len(before.missing)} missing) "
                f">= {args.if_coverage_below:.2%}; skipping refresh"
            )
            if args.open_pr and not args.dry_run:
                close_stale_refresh_pr(
                    repo=args.repo,
                    base_branch=args.base_branch,
                    base_commit=base_commit,
                    pr_branch=args.pr_branch,
                    coverage=before,
                    min_coverage=args.if_coverage_below,
                )
            return 0

    files = [
        f
        for p in args.paths
        for f in (sorted(p.rglob("pytest-results*.xml")) if p.is_dir() else [p])
    ]
    if any(COVERAGE_RUNTIME in str(f) for f in files):
        print(
            f"warning: {COVERAGE_RUNTIME} files are timed as given; if they come from a master run, "
            "they ran under coverage and should be left out (--run drops them itself)",
            file=sys.stderr,
        )
    if not runs and not files and args.latest_master_run:
        runs = [latest_master_ci_run(args.repo)]

    if args.require_green_master_run or args.open_pr:
        for run in runs:
            validate_green_master_run(run, repo=args.repo, base_branch=args.base_branch)

    with tempfile.TemporaryDirectory() as tmp:
        for run in runs:
            files += download(run, args.repo, Path(tmp))
        if not files:
            parser.error("no junit files: give paths, --run, or --latest-master-run")
        times, unmapped = read_times(files)

    refreshed = {nid: round(statistics.fmean(v), 3) for nid, v in times.items()}
    kept = len(recorded.keys() - refreshed.keys())
    merged = {**recorded, **refreshed}
    after = duration_coverage(collected, merged) if collected is not None else None
    elsewhere = sorted(name for name in unmapped if not name.startswith("::"))
    if (
        args.open_pr
        and args.if_coverage_below is not None
        and after is not None
        and not after.meets(args.if_coverage_below)
    ):
        print(
            f"refusing to publish PR: post-refresh coverage {after.ratio:.2%} "
            f"({after.covered}/{after.collected}, {len(after.missing)} missing) "
            f"is still below {args.if_coverage_below:.2%}; waiting for a newer "
            f"{args.base_branch} CI run"
        )
        return 0
    action = "would be written (dry run)" if args.dry_run else "written"
    if not args.dry_run:
        args.output.write_text(
            json.dumps(merged, indent=4, sort_keys=True) + "\n", encoding="utf-8"
        )
    print(
        f"{len(files)} junit files, {len(refreshed)} tests timed, {kept} earlier entries kept, "
        f"{len(unmapped) - len(elsewhere)} module-level skips unmapped, {len(merged)} entries {action}"
    )
    if before is not None and after is not None:
        print(
            f"coverage: {before.ratio:.2%} ({before.covered}/{before.collected}) -> "
            f"{after.ratio:.2%} ({after.covered}/{after.collected})"
        )
    if elsewhere:  # a file renamed or deleted since the run, or a checkout on another commit
        print(f"{len(elsewhere)} cases name no file in this checkout, e.g. {elsewhere[:3]}")

    if args.open_pr:
        sync_refresh_pr(
            output_path=args.output,
            run_ids=runs,
            before=before,
            after=after,
            collected=collected,
            min_coverage=args.if_coverage_below,
            repo=args.repo,
            base_branch=args.base_branch,
            base_commit=base_commit,
            pr_branch=args.pr_branch,
            dry_run=args.dry_run,
            server_url=os.environ.get("GITHUB_SERVER_URL", "https://github.com"),
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
