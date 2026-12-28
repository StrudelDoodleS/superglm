"""scripts/update_test_durations.py: junit cases map back to the ids .test_durations records."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
import scripts.update_test_durations as refresh
from scripts.update_test_durations import COVERAGE_RUNTIME, main, node_id, read_times

CASES = """<testsuites><testsuite>
<testcase classname="tests.test_ci_contracts" name="test_module_level" time="1.0"/>
<testcase classname="tests.test_api.TestBinomialDistribution" name="test_method" time="2.0"/>
<testcase classname="tests.editor.test_editor_knots_browser" name="test_nested[a.b::c]" time="3.0"/>
<testcase classname="" name="tests.docs.test_notebooks" time="0.0"/>
<testcase classname="tests.test_renamed_away" name="test_gone" time="4.0"/>
</testsuite></testsuites>"""


def test_a_junit_case_maps_to_its_pytest_node_id() -> None:
    assert node_id("tests.test_ci_contracts", "test_x") == "tests/test_ci_contracts.py::test_x"
    # the longest dotted prefix that is a file: a class, then its method
    assert (
        node_id("tests.test_api.TestBinomialDistribution", "test_m")
        == "tests/test_api.py::TestBinomialDistribution::test_m"
    )
    # a test in a subpackage, with a parametrized id holding "." and "::"
    assert (
        node_id("tests.editor.test_editor_knots_browser", "test_n[a.b::c]")
        == "tests/editor/test_editor_knots_browser.py::test_n[a.b::c]"
    )
    assert node_id("", "tests.docs.test_notebooks") is None  # a module skipped at collection
    assert node_id("tests.test_renamed_away", "test_gone") is None  # no such file here


def test_the_refresh_averages_runs_and_keeps_tests_ci_never_ran(tmp_path, capsys) -> None:
    for run in ("a", "b"):
        (tmp_path / run).mkdir()
        scale = 1.0 if run == "a" else 3.0
        text = CASES.replace('time="1.0"', f'time="{scale}"')
        (tmp_path / run / "pytest-results.xml").write_text(text, encoding="utf-8")
    times, unmapped = read_times(sorted(tmp_path.rglob("pytest-results.xml")))
    assert times["tests/test_ci_contracts.py::test_module_level"] == [1.0, 3.0]
    assert unmapped == {"::tests.docs.test_notebooks", "tests.test_renamed_away::test_gone"}

    output = tmp_path / "durations.json"
    output.write_text(
        json.dumps({"tests/test_ci_contracts.py::test_module_level": 9.0, "tests/x.py::kept": 5.0})
    )
    assert main([str(tmp_path / "a"), str(tmp_path / "b"), "--output", str(output)]) == 0
    merged = json.loads(output.read_text())
    assert merged["tests/test_ci_contracts.py::test_module_level"] == 2.0  # the mean of 1 and 3
    assert merged["tests/x.py::kept"] == 5.0
    reported = capsys.readouterr().out
    assert "1 module-level skips unmapped" in reported
    assert "1 cases name no file in this checkout" in reported


def test_a_coverage_runtime_given_by_path_is_flagged(tmp_path, capsys) -> None:
    run = tmp_path / f"pytest-Linux-X64{COVERAGE_RUNTIME}1"
    run.mkdir()
    (run / "pytest-results.xml").write_text(CASES, encoding="utf-8")
    main([str(run), "--output", str(tmp_path / "durations.json")])
    assert "ran under coverage" in capsys.readouterr().err


@pytest.mark.parametrize("master_event", refresh.MASTER_EVENTS)
def test_a_master_run_drops_its_coverage_shards_and_a_pull_request_run_keeps_them(
    tmp_path, monkeypatch, master_event
) -> None:
    def fake(event):
        def run(cmd, **kwargs):
            if cmd[:3] == ["gh", "run", "download"]:
                into = Path(cmd[cmd.index("-D") + 1])
                for name in (f"pytest-Linux-X64{COVERAGE_RUNTIME}1", "pytest-Linux-X64-py3.14-1"):
                    (into / name).mkdir(parents=True, exist_ok=True)
                    (into / name / "pytest-results.xml").write_text(CASES, encoding="utf-8")
                return subprocess.CompletedProcess(cmd, 0)
            return subprocess.CompletedProcess(cmd, 0, stdout=f"{event}\n")

        return SimpleNamespace(run=run)

    monkeypatch.setattr(refresh, "subprocess", fake(master_event))
    kept = refresh.download("1", None, tmp_path)
    assert [f.parent.name for f in kept] == ["pytest-Linux-X64-py3.14-1"]
    monkeypatch.setattr(refresh, "subprocess", fake("pull_request"))
    assert len(refresh.download("2", None, tmp_path)) == 2


def test_the_listing_is_given_time_for_a_first_run_in_a_new_worktree(monkeypatch) -> None:
    """A tight collection timeout fails on a busy machine in a new worktree without bytecode.

    A cold listing needs about 110 s of CPU, so the subprocess timeout must stay at least 600 s.
    """
    limits = []

    def listing(cmd, **kwargs):
        limits.append(kwargs["timeout"])
        return subprocess.CompletedProcess(cmd, 0, stdout="tests/test_a.py::test_b\n")

    monkeypatch.setattr(refresh.subprocess, "run", listing)
    assert refresh.collect_non_browser_nodeids() == {"tests/test_a.py::test_b"}
    assert limits[0] >= 600


def test_update_test_durations_skips_when_coverage_meets_threshold_and_closes_stale_pr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """When .test_durations already meets --if-coverage-below, no download or write occurs,
    and --open-pr closes any stale open bot PR (unless --dry-run is set)."""
    collected = {f"tests/test_ci_contracts.py::test_{i}" for i in range(1000)}
    recorded = {nid: 0.05 for nid in sorted(collected)[:995]}
    output = tmp_path / ".test_durations"
    original = json.dumps(recorded, indent=4, sort_keys=True) + "\n"
    output.write_text(original, encoding="utf-8")

    monkeypatch.setattr(refresh, "ROOT", tmp_path)
    monkeypatch.setattr(refresh, "collect_non_browser_nodeids", lambda _root=None: collected)
    monkeypatch.setattr(refresh, "_verified_base_commit", lambda _base: "base123")
    monkeypatch.setattr(refresh, "_durations_at_commit", lambda _commit, _rel: recorded)

    def _forbid(*_args, **_kwargs):
        raise AssertionError("should not be called when coverage meets threshold")

    monkeypatch.setattr(refresh, "download", _forbid)
    monkeypatch.setattr(refresh, "latest_master_ci_run", _forbid)
    monkeypatch.setattr(refresh, "sync_refresh_pr", _forbid)

    calls: list[list[str]] = []

    def fake_run(cmd: list[str], **_kwargs) -> subprocess.CompletedProcess:
        calls.append(cmd)
        if cmd[:2] == ["git", "ls-remote"] and "refs/heads/master" in cmd:
            return subprocess.CompletedProcess(
                cmd, 0, stdout="base123\trefs/heads/master\n", stderr=""
            )
        if cmd[:3] == ["gh", "pr", "list"]:
            return subprocess.CompletedProcess(
                cmd,
                0,
                stdout=json.dumps(
                    [
                        {
                            "number": 777,
                            "url": "https://github.com/o/r/pull/777",
                            "isCrossRepository": False,
                        }
                    ]
                ),
                stderr="",
            )
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(refresh.subprocess, "run", fake_run)

    # --dry-run does not close any open PR
    rc_dry = main(
        [
            "--latest-master-run",
            "--if-coverage-below",
            "0.995",
            "--open-pr",
            "--dry-run",
            "--repo",
            "owner/repo",
            "--output",
            str(output),
        ]
    )
    assert rc_dry == 0
    assert calls == []
    assert output.read_text(encoding="utf-8") == original

    # Without --dry-run, stale open PR is closed with a comment explaining recovery
    rc = main(
        [
            "--latest-master-run",
            "--if-coverage-below",
            "0.995",
            "--open-pr",
            "--repo",
            "owner/repo",
            "--output",
            str(output),
        ]
    )
    assert rc == 0
    assert output.read_text(encoding="utf-8") == original
    out = capsys.readouterr().out
    assert "skipping refresh" in out
    assert "closed stale open PR #777" in out
    close_cmd = next(cmd for cmd in calls if cmd[:3] == ["gh", "pr", "close"])
    assert "777" in close_cmd
    assert "--comment" in close_cmd
    assert "99.50%" in close_cmd[close_cmd.index("--comment") + 1]


def test_update_test_durations_refreshes_below_threshold_and_honors_dry_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Below --if-coverage-below, dry-run leaves the file untouched while a normal run updates it."""
    collected = {f"tests/test_ci_contracts.py::test_{i}" for i in range(200)}
    recorded = {nid: 0.05 for nid in sorted(collected)[:198]}  # 99.0% < 99.5%
    output = tmp_path / ".test_durations"
    original = json.dumps(recorded, indent=4, sort_keys=True) + "\n"
    output.write_text(original, encoding="utf-8")

    junit = tmp_path / "pytest-results.xml"
    cases = "".join(
        f'<testcase classname="tests.test_ci_contracts" name="test_{i}" time="0.125" />'
        for i in range(200)
    )
    junit.write_text(
        f'<testsuites><testsuite name="pytest">{cases}</testsuite></testsuites>',
        encoding="utf-8",
    )

    monkeypatch.setattr(refresh, "collect_non_browser_nodeids", lambda _root=None: collected)
    monkeypatch.setattr(refresh, "latest_master_ci_run", lambda _repo=None: "123456")
    monkeypatch.setattr(refresh, "download", lambda _run, _repo, _into: [junit])

    rc_dry = main(
        [
            "--latest-master-run",
            "--if-coverage-below",
            "0.995",
            "--dry-run",
            "--output",
            str(output),
        ]
    )
    assert rc_dry == 0
    assert output.read_text(encoding="utf-8") == original

    rc_write = main(
        [
            "--latest-master-run",
            "--if-coverage-below",
            "0.995",
            "--output",
            str(output),
        ]
    )
    assert rc_write == 0
    updated = json.loads(output.read_text(encoding="utf-8"))
    assert len(updated) == 200
    assert updated["tests/test_ci_contracts.py::test_199"] == 0.125


@pytest.mark.parametrize(
    "bad_argv",
    [
        ["--if-coverage-below", "0"],
        ["--if-coverage-below", "1.01"],
        ["--if-coverage-below", "nan"],
        ["--run", "--evil-flag"],
    ],
)
def test_update_test_durations_rejects_invalid_threshold_or_run_id(bad_argv: list[str]) -> None:
    with pytest.raises(SystemExit) as stopped:
        main(bad_argv)
    assert stopped.value.code == 2


@pytest.mark.parametrize(
    ("base_matches", "open_prs", "remote_covered", "expected_action"),
    [
        (True, [], None, "unchanged"),
        (False, [], None, "created"),
        (
            False,
            [
                {
                    "number": 999,
                    "url": "https://github.com/o/r/pull/999",
                    "isCrossRepository": False,
                }
            ],
            996,  # 99.6% >= 99.5%: keep open PR untouched without force-pushing
            "kept",
        ),
        (
            False,
            [
                {
                    "number": 999,
                    "url": "https://github.com/o/r/pull/999",
                    "isCrossRepository": False,
                }
            ],
            990,  # 99.0% < 99.5%: update existing open PR instead of creating duplicate
            "updated",
        ),
    ],
)
def test_sync_refresh_pr_deduplicates_keeps_sufficient_and_skips_unchanged(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    base_matches: bool,
    open_prs: list[dict],
    remote_covered: int | None,
    expected_action: str,
) -> None:
    """sync_refresh_pr skips unchanged files, opens one PR when none exists, keeps an
    already-sufficient open PR untouched (no force-push), and edits a stale open PR."""
    collected = {f"tests/test_ci_contracts.py::test_{i}" for i in range(1000)}
    output = tmp_path / ".test_durations"
    new_bytes = b'{"tests/a.py::test_1": 0.1}\n'
    output.write_bytes(new_bytes)
    monkeypatch.setattr(refresh, "ROOT", tmp_path)

    remote_payload = (
        json.dumps({nid: 0.05 for nid in sorted(collected)[:remote_covered]})
        if remote_covered is not None
        else ""
    )
    calls: list[list[str]] = []

    def fake_run(cmd: list[str], **_kwargs) -> subprocess.CompletedProcess:
        calls.append(cmd)
        if cmd[:2] == ["git", "fetch"] and "refresh-test-durations" in cmd[-1]:
            rc = 0 if open_prs else 1
            return subprocess.CompletedProcess(cmd, rc, stdout="", stderr="")
        if cmd[:2] == ["git", "rev-parse"]:
            if "refresh-test-durations" in cmd[2]:
                return subprocess.CompletedProcess(cmd, 0, stdout="oldsha\n", stderr="")
            return subprocess.CompletedProcess(cmd, 0, stdout="base123\n", stderr="")
        if cmd[:2] == ["git", "show"]:
            if cmd[2].startswith("base123:"):
                payload = new_bytes if base_matches else b"{}\n"
                return subprocess.CompletedProcess(cmd, 0, stdout=payload, stderr=b"")
            return subprocess.CompletedProcess(cmd, 0, stdout=remote_payload, stderr="")
        if cmd[:2] == ["git", "hash-object"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="blob123\n", stderr="")
        if cmd[:2] == ["git", "write-tree"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="tree123\n", stderr="")
        if cmd[:1] == ["git"] and "commit-tree" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout="commit123\n", stderr="")
        if cmd[:2] == ["git", "ls-remote"]:
            if "refs/heads/master" in cmd:
                return subprocess.CompletedProcess(
                    cmd, 0, stdout="base123\trefs/heads/master\n", stderr=""
                )
            out = "oldsha\trefs/heads/ci/refresh-test-durations\n" if open_prs else ""
            return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")
        if cmd[:3] == ["gh", "pr", "list"]:
            return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(open_prs), stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(refresh.subprocess, "run", fake_run)

    before = refresh.CoverageReport(collected=1000, missing=("tests/a.py::test_1",) * 6)
    after = refresh.CoverageReport(collected=1000, missing=())
    action = refresh.sync_refresh_pr(
        output_path=output,
        run_ids=["48975721957"],
        before=before,
        after=after,
        collected=collected,
        min_coverage=0.995,
        repo="owner/repo",
    )
    assert action == expected_action
    if expected_action == "unchanged":
        assert not any(cmd[:2] == ["git", "push"] for cmd in calls)
        assert not any(cmd[:2] == ["gh", "pr"] for cmd in calls)
    elif expected_action == "kept":
        assert not any(cmd[:2] == ["git", "push"] for cmd in calls)
        assert not any("commit-tree" in cmd for cmd in calls)
        assert not any(cmd[:3] == ["gh", "pr", "edit"] for cmd in calls)
        assert not any(cmd[:3] == ["gh", "pr", "create"] for cmd in calls)
    elif expected_action == "created":
        push_cmd = next(cmd for cmd in calls if cmd[:2] == ["git", "push"])
        assert push_cmd[2] == "--force-with-lease=refs/heads/ci/refresh-test-durations:"
        assert any(cmd[:3] == ["gh", "pr", "create"] for cmd in calls)
        assert not any(cmd[:3] == ["gh", "pr", "edit"] for cmd in calls)
        create_cmd = next(cmd for cmd in calls if cmd[:3] == ["gh", "pr", "create"])
        body = create_cmd[create_cmd.index("--body") + 1]
        assert "Release impact: `release:none`" in body
        assert "TEST_DURATIONS_BOT_TOKEN" in body
        assert "48975721957" in body
    else:
        push_cmd = next(cmd for cmd in calls if cmd[:2] == ["git", "push"])
        assert push_cmd[2] == "--force-with-lease=refs/heads/ci/refresh-test-durations:oldsha"
        assert any(cmd[:4] == ["gh", "pr", "edit", "--repo"] for cmd in calls)
        assert not any(cmd[:3] == ["gh", "pr", "create"] for cmd in calls)


def test_fork_pr_with_same_branch_name_is_ignored_for_sync_and_close(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A cross-repository fork PR named ci/refresh-test-durations must never be edited or closed."""
    fork_pr = [
        {
            "number": 4242,
            "url": "https://github.com/owner/repo/pull/4242",
            "isCrossRepository": True,
            "headRepositoryOwner": {"login": "attacker"},
            "headRepository": {"name": "superglm"},
        }
    ]
    output = tmp_path / ".test_durations"
    output.write_bytes(b'{"tests/a.py::test_1": 0.2}\n')
    monkeypatch.setattr(refresh, "ROOT", tmp_path)

    calls: list[list[str]] = []

    def fake_run(cmd: list[str], **_kwargs) -> subprocess.CompletedProcess:
        calls.append(cmd)
        if cmd[:3] == ["gh", "pr", "list"]:
            return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(fork_pr), stderr="")
        if cmd[:2] == ["git", "fetch"] and "refresh-test-durations" in cmd[-1]:
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="")
        if cmd[:2] == ["git", "rev-parse"]:
            if "refresh-test-durations" in cmd[2]:
                return subprocess.CompletedProcess(cmd, 0, stdout="oldsha\n", stderr="")
            return subprocess.CompletedProcess(cmd, 0, stdout="base123\n", stderr="")
        if cmd[:2] == ["git", "show"]:
            return subprocess.CompletedProcess(cmd, 0, stdout=b"{}\n", stderr=b"")
        if cmd[:2] == ["git", "hash-object"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="blob123\n", stderr="")
        if cmd[:2] == ["git", "write-tree"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="tree123\n", stderr="")
        if cmd[:1] == ["git"] and "commit-tree" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout="commit123\n", stderr="")
        if cmd[:2] == ["git", "ls-remote"]:
            if "refs/heads/master" in cmd:
                return subprocess.CompletedProcess(
                    cmd, 0, stdout="base123\trefs/heads/master\n", stderr=""
                )
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(refresh.subprocess, "run", fake_run)

    # close_stale_refresh_pr ignores the fork PR completely
    assert refresh.close_stale_refresh_pr(repo="owner/repo") == "none"
    assert not any(cmd[:3] == ["gh", "pr", "close"] for cmd in calls)

    # sync_refresh_pr ignores the fork PR and creates a same-repo PR instead of editing #4242
    action = refresh.sync_refresh_pr(
        output_path=output,
        run_ids=["48975721957"],
        before=None,
        after=None,
        repo="owner/repo",
    )
    assert action == "created"
    assert not any(cmd[:3] == ["gh", "pr", "edit"] for cmd in calls)
    assert any(cmd[:3] == ["gh", "pr", "create"] for cmd in calls)


@pytest.mark.parametrize("master_event", refresh.MASTER_EVENTS)
def test_split_tokens_use_gh_token_for_actions_and_pr_token_for_pr_ops(
    monkeypatch: pytest.MonkeyPatch, master_event: str
) -> None:
    """gh api / gh run calls keep GH_TOKEN (actions:read); gh pr calls use PR_TOKEN."""
    monkeypatch.setenv("GH_TOKEN", "actions-read-token")
    monkeypatch.setenv("PR_TOKEN", "bot-pr-write-token")
    seen: list[tuple[list[str], str | None]] = []

    def fake_run(cmd: list[str], **kwargs) -> subprocess.CompletedProcess:
        env = kwargs.get("env")
        seen.append((cmd[:3], env.get("GH_TOKEN") if env else None))
        if cmd[:2] == ["gh", "api"]:
            return subprocess.CompletedProcess(
                cmd,
                0,
                stdout=json.dumps(
                    {
                        "path": ".github/workflows/ci.yml",
                        "head_repository": {"full_name": "owner/repo"},
                        "head_branch": "master",
                        "event": master_event,
                        "status": "completed",
                        "conclusion": "success",
                    }
                ),
                stderr="",
            )
        if cmd[:3] == ["gh", "pr", "list"]:
            return subprocess.CompletedProcess(
                cmd,
                0,
                stdout=json.dumps([{"number": 12, "url": "u", "isCrossRepository": False}]),
                stderr="",
            )
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(refresh.subprocess, "run", fake_run)

    refresh.validate_green_master_run("12345", repo="owner/repo")
    assert refresh.close_stale_refresh_pr(repo="owner/repo") == "closed"

    api_token = next(tok for cmd, tok in seen if cmd[:2] == ["gh", "api"])
    pr_list_token = next(tok for cmd, tok in seen if cmd[:3] == ["gh", "pr", "list"])
    pr_close_token = next(tok for cmd, tok in seen if cmd[:3] == ["gh", "pr", "close"])
    assert api_token is None  # inherits GH_TOKEN (actions-read-token)
    assert pr_list_token == "bot-pr-write-token"
    assert pr_close_token == "bot-pr-write-token"


def test_stale_artifacts_or_empty_collection_never_publish_broken_pr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Empty collection fails loudly; stale artifacts leaving 989/1000 (< 99.5%) refuse to
    write .test_durations or publish a broken PR."""
    collected = {f"tests/test_ci_contracts.py::test_{i}" for i in range(1000)}
    recorded = {nid: 0.05 for nid in sorted(collected)[:989]}
    output = tmp_path / ".test_durations"
    original = json.dumps(recorded, indent=4, sort_keys=True) + "\n"
    output.write_text(original, encoding="utf-8")

    # Empty collection raises RuntimeError
    monkeypatch.setattr(refresh, "collect_non_browser_nodeids", lambda _root=None: set())
    with pytest.raises(RuntimeError, match="zero non-browser tests"):
        main(["--if-coverage-below", "0.995", "--output", str(output)])

    # Stale junit covering only the same 989/1000 tests refuses to publish PR
    junit = tmp_path / "pytest-results.xml"
    cases = "".join(
        f'<testcase classname="tests.test_ci_contracts" name="test_{i}" time="0.1" />'
        for i in range(989)
    )
    junit.write_text(
        f'<testsuites><testsuite name="pytest">{cases}</testsuite></testsuites>',
        encoding="utf-8",
    )
    monkeypatch.setattr(refresh, "ROOT", tmp_path)
    monkeypatch.setattr(refresh, "collect_non_browser_nodeids", lambda _root=None: collected)
    monkeypatch.setattr(refresh, "_verified_base_commit", lambda _base: "base123")
    monkeypatch.setattr(refresh, "_durations_at_commit", lambda _commit, _rel: recorded)
    monkeypatch.setattr(refresh, "validate_green_master_run", lambda *_a, **_kw: None)
    monkeypatch.setattr(refresh, "download", lambda _run, _repo, _into: [junit])

    def _forbid(*_a, **_kw):
        raise AssertionError("sync_refresh_pr must not be called when post-refresh coverage < min")

    monkeypatch.setattr(refresh, "sync_refresh_pr", _forbid)

    rc = main(
        [
            "--run",
            "12345",
            "--if-coverage-below",
            "0.995",
            "--open-pr",
            "--output",
            str(output),
        ]
    )
    assert rc == 0
    assert output.read_text(encoding="utf-8") == original
    assert "refusing to publish PR" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("override", "expected_fragment"),
    [
        ({"conclusion": "failure"}, "conclusion"),
        ({"event": "pull_request"}, "event is .*, expected 'schedule' or 'workflow_dispatch'"),
        ({"head_repository": {"full_name": "fork/repo"}}, "head_repository"),
        ({"head_branch": "feature"}, "head_branch"),
        ({"path": ".github/workflows/dev-ci.yml"}, "workflow path"),
    ],
)
def test_validate_green_master_run_rejects_non_green_master_runs(
    monkeypatch: pytest.MonkeyPatch, override: dict, expected_fragment: str
) -> None:
    """Automated publication rejects failed, PR, fork, wrong-branch, and wrong-workflow runs,
    while ordinary local --run still works without validation."""
    base_meta = {
        "path": ".github/workflows/ci.yml",
        "head_repository": {"full_name": "owner/repo"},
        "head_branch": "master",
        "event": "schedule",
        "status": "completed",
        "conclusion": "success",
    }
    meta = {**base_meta, **override}
    monkeypatch.setattr(
        refresh.subprocess,
        "run",
        lambda cmd, **_kw: subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(meta), stderr=""),
    )
    with pytest.raises(RuntimeError, match=expected_fragment) as raised:
        refresh.validate_green_master_run("99999", repo="owner/repo")
    # Multiple problems are joined with '; '; none confirms only the override failed.
    assert ";" not in str(raised.value)


def test_local_run_without_open_pr_skips_green_master_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ordinary local `update_test_durations.py --run <pr_run_id>` does not require green master."""
    junit = tmp_path / "pytest-results.xml"
    junit.write_text(CASES, encoding="utf-8")
    output = tmp_path / ".test_durations"

    def _forbid(*_a, **_kw):
        raise AssertionError("local --run must not require green master validation")

    monkeypatch.setattr(refresh, "validate_green_master_run", _forbid)
    monkeypatch.setattr(refresh, "download", lambda _run, _repo, _into: [junit])

    assert main(["--run", "55555", "--output", str(output)]) == 0
    assert json.loads(output.read_text(encoding="utf-8"))


def test_sync_refresh_pr_publishes_only_durations_from_origin_master_without_clobbering_branch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Running sync_refresh_pr from a non-master branch with extra commits and a staged unrelated
    file pushes a commit parented on origin/master touching ONLY .test_durations, and leaves the
    caller's branch and staged index intact."""
    origin = tmp_path / "origin.git"
    work = tmp_path / "work"
    subprocess.run(["git", "init", "--bare", "-b", "master", str(origin)], check=True)
    subprocess.run(["git", "clone", str(origin), str(work)], check=True)

    git_cfg = [
        "git",
        "-c",
        "user.name=Test",
        "-c",
        "user.email=test@example.com",
    ]
    (work / ".test_durations").write_text('{"tests/a.py::t1": 0.1}\n', encoding="utf-8")
    (work / "README.md").write_text("base\n", encoding="utf-8")
    subprocess.run(["git", "add", ".test_durations", "README.md"], cwd=work, check=True)
    subprocess.run([*git_cfg, "commit", "-m", "initial master"], cwd=work, check=True)
    subprocess.run(["git", "push", "-u", "origin", "master"], cwd=work, check=True)
    master_sha = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=work, check=True, capture_output=True, text=True
    ).stdout.strip()

    # Move caller to a feature branch with an unrelated commit AND a staged unrelated file
    subprocess.run(["git", "checkout", "-b", "feature/wip"], cwd=work, check=True)
    (work / "feature.py").write_text("x = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "feature.py"], cwd=work, check=True)
    subprocess.run([*git_cfg, "commit", "-m", "unrelated wip commit"], cwd=work, check=True)
    (work / "unrelated.txt").write_text("staged work\n", encoding="utf-8")
    subprocess.run(["git", "add", "unrelated.txt"], cwd=work, check=True)

    # Refresh .test_durations in the working tree
    (work / ".test_durations").write_text(
        '{"tests/a.py::t1": 0.1, "tests/a.py::t2": 0.2}\n', encoding="utf-8"
    )

    real_run = subprocess.run
    gh_calls: list[list[str]] = []

    def intercepted_run(cmd: list[str], **kwargs):
        if cmd and cmd[0] == "gh":
            gh_calls.append(cmd)
            if cmd[:3] == ["gh", "pr", "list"]:
                return subprocess.CompletedProcess(cmd, 0, stdout="[]", stderr="")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        return real_run(cmd, **kwargs)

    monkeypatch.setattr(refresh, "ROOT", work)
    monkeypatch.setattr(refresh.subprocess, "run", intercepted_run)

    action = refresh.sync_refresh_pr(
        output_path=work / ".test_durations",
        run_ids=["48975721957"],
        before=None,
        after=None,
        repo="owner/repo",
    )
    assert action == "created"
    assert any(cmd[:3] == ["gh", "pr", "create"] for cmd in gh_calls)

    # Verify pushed branch on origin has parent == origin/master and touches ONLY .test_durations
    pushed_sha = real_run(
        ["git", "rev-parse", f"refs/heads/{refresh.PR_BRANCH}"],
        cwd=origin,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    parent_sha = real_run(
        ["git", "rev-parse", f"{pushed_sha}^"],
        cwd=origin,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    changed_files = real_run(
        ["git", "diff-tree", "--no-commit-id", "--name-only", "-r", pushed_sha],
        cwd=origin,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    assert parent_sha == master_sha
    assert changed_files == [".test_durations"]

    # Verify caller's branch and staged unrelated file were NOT touched
    current_branch = real_run(
        ["git", "rev-parse", "--abbrev-ref", "HEAD"],
        cwd=work,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    staged_files = real_run(
        ["git", "diff", "--cached", "--name-only"],
        cwd=work,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    assert current_branch == "feature/wip"
    assert staged_files == ["unrelated.txt"]


def test_sync_refresh_pr_uses_inspected_remote_sha_for_force_with_lease(
    tmp_path: Path, monkeypatch
) -> None:
    """``--force-with-lease`` pins the exact remote SHA whose coverage was inspected, not a fresh read."""
    work = tmp_path / "work"
    work.mkdir()
    out = work / ".test_durations"
    out.write_text('{"tests/a.py::t1": 0.1, "tests/a.py::t2": 0.2}\n', encoding="utf-8")

    push_cmds: list[list[str]] = []

    def fake_run(cmd: list[str], **kwargs):
        if cmd[:3] == ["gh", "pr", "list"]:
            return subprocess.CompletedProcess(
                cmd,
                0,
                stdout=json.dumps([{"number": 77, "url": "u", "isCrossRepository": False}]),
                stderr="",
            )
        if cmd[:2] == ["git", "ls-remote"]:
            # Simulate a concurrent refresh updating both master (unchanged) or pr_branch (changed!)
            if "refs/heads/master" in cmd:
                return subprocess.CompletedProcess(
                    cmd, 0, stdout="base0001\trefs/heads/master\n", stderr=""
                )
            return subprocess.CompletedProcess(
                cmd, 0, stdout="concurrent999\trefs/heads/ci/refresh-test-durations\n", stderr=""
            )
        if cmd[:2] == ["git", "show"]:
            return subprocess.CompletedProcess(
                cmd, 0, stdout=b'{"tests/a.py::t1": 0.1}\n', stderr=b""
            )
        if cmd[:2] == ["git", "hash-object"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="blob111\n", stderr="")
        if cmd[:2] == ["git", "write-tree"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="tree222\n", stderr="")
        if cmd[0] == "git" and "commit-tree" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout="commit333\n", stderr="")
        if cmd[:2] == ["git", "push"]:
            push_cmds.append(cmd)
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(refresh, "ROOT", work)
    monkeypatch.setattr(refresh.subprocess, "run", fake_run)
    monkeypatch.setattr(
        refresh,
        "_remote_branch_state",
        lambda pr_branch, rel_path: ("inspected_sha_123", {"tests/a.py::t1": 0.1}),
    )

    action = refresh.sync_refresh_pr(
        output_path=out,
        run_ids=["48975721957"],
        before=None,
        after=None,
        collected={"tests/a.py::t1", "tests/a.py::t2"},
        min_coverage=0.995,
        repo="owner/repo",
        base_commit="base0001",
    )
    assert action == "updated"
    assert len(push_cmds) == 1
    assert f"--force-with-lease=refs/heads/{refresh.PR_BRANCH}:inspected_sha_123" in push_cmds[0]


def test_open_pr_refuses_when_checkout_head_differs_from_origin_base(
    tmp_path: Path, monkeypatch
) -> None:
    """``--open-pr`` refuses to evaluate or close PRs when checkout HEAD != ``origin/<base>``."""
    out = tmp_path / ".test_durations"
    out.write_text('{"tests/a.py::t1": 0.1}\n', encoding="utf-8")

    monkeypatch.setattr(refresh, "_fetch_base_commit", lambda base_branch: "remote_master_aaa")

    def fake_run(cmd: list[str], **kwargs):
        if cmd[:3] == ["git", "rev-parse", "HEAD"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="stale_local_bbb\n", stderr="")
        raise AssertionError(f"unexpected subprocess call: {cmd}")

    monkeypatch.setattr(refresh.subprocess, "run", fake_run)
    with pytest.raises(RuntimeError, match="does not match origin/master"):
        refresh.main(
            [
                "--output",
                str(out),
                "--if-coverage-below",
                "0.995",
                "--open-pr",
                "--run",
                "48975721957",
            ]
        )


def test_sync_refresh_pr_aborts_if_origin_base_moved_during_refresh(
    tmp_path: Path, monkeypatch
) -> None:
    """If ``origin/<base>`` advances while artifacts are processed, no stale commit is pushed."""
    work = tmp_path / "work"
    work.mkdir()
    out = work / ".test_durations"
    out.write_text('{"tests/a.py::t1": 0.1, "tests/a.py::t2": 0.2}\n', encoding="utf-8")

    monkeypatch.setattr(refresh, "ROOT", work)
    monkeypatch.setattr(refresh, "_remote_head_sha", lambda branch: "newer_master_999")
    action = refresh.sync_refresh_pr(
        output_path=out,
        run_ids=["48975721957"],
        before=None,
        after=None,
        repo="owner/repo",
        base_commit="older_master_111",
    )
    assert action == "stale-base"


@pytest.mark.parametrize("remote_after", ["newer_master_999", ""])
def test_stale_pr_closure_aborts_if_origin_base_moved_or_missing_during_collection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, remote_after: str
) -> None:
    """If origin/<base> advances or disappears during collection, main() must NOT close the PR."""
    collected = {f"tests/test_ci_contracts.py::test_{i}" for i in range(1000)}
    recorded = {nid: 0.05 for nid in sorted(collected)[:996]}
    out = tmp_path / ".test_durations"
    out.write_text(json.dumps(recorded), encoding="utf-8")

    monkeypatch.setattr(refresh, "ROOT", tmp_path)
    monkeypatch.setattr(refresh, "_verified_base_commit", lambda _base: "base_aaa")
    monkeypatch.setattr(refresh, "_durations_at_commit", lambda _commit, _rel: recorded)
    monkeypatch.setattr(refresh, "collect_non_browser_nodeids", lambda _root=None: collected)
    monkeypatch.setattr(refresh, "_remote_head_sha", lambda _branch: remote_after)

    calls: list[list[str]] = []

    def fake_run(cmd: list[str], **_kw):
        calls.append(cmd)
        if cmd[:3] == ["gh", "pr", "list"]:
            return subprocess.CompletedProcess(
                cmd,
                0,
                stdout=json.dumps([{"number": 888, "url": "u", "isCrossRepository": False}]),
                stderr="",
            )
        raise AssertionError(f"gh pr close must not be called when base moved: {cmd}")

    monkeypatch.setattr(refresh.subprocess, "run", fake_run)

    rc = refresh.main(
        [
            "--latest-master-run",
            "--if-coverage-below",
            "0.995",
            "--open-pr",
            "--repo",
            "owner/repo",
            "--output",
            str(out),
        ]
    )
    assert rc == 0
    assert not any(cmd[:3] == ["gh", "pr", "close"] for cmd in calls)


def test_sync_refresh_pr_aborts_when_remote_base_is_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A missing remote base ref fails closed as stale-base, never proceeding to push."""
    work = tmp_path / "work"
    work.mkdir()
    out = work / ".test_durations"
    out.write_text('{"tests/a.py::t1": 0.1}\n', encoding="utf-8")

    monkeypatch.setattr(refresh, "ROOT", work)
    monkeypatch.setattr(refresh, "_remote_head_sha", lambda _branch: "")

    action = refresh.sync_refresh_pr(
        output_path=out,
        run_ids=["48975721957"],
        before=None,
        after=None,
        repo="owner/repo",
        base_commit="base_aaa",
    )
    assert action == "stale-base"


def test_sync_refresh_pr_aborts_if_origin_base_moves_before_push(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If origin/<base> moves after entry during PR inspection/commit construction, abort before push."""
    work = tmp_path / "work"
    work.mkdir()
    out = work / ".test_durations"
    out.write_text('{"tests/a.py::t1": 0.1, "tests/a.py::t2": 0.2}\n', encoding="utf-8")

    base_checks = iter(["base_aaa", "newer_bbb"])
    monkeypatch.setattr(refresh, "ROOT", work)
    monkeypatch.setattr(refresh, "_remote_head_sha", lambda _branch: next(base_checks))
    monkeypatch.setattr(refresh, "_remote_branch_state", lambda _br, _rel: ("", None))

    calls: list[list[str]] = []

    def fake_run(cmd: list[str], **_kw):
        calls.append(cmd)
        if cmd[:3] == ["gh", "pr", "list"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="[]", stderr="")
        if cmd[:2] == ["git", "show"]:
            return subprocess.CompletedProcess(cmd, 0, stdout=b"{}\n", stderr=b"")
        if cmd[:2] == ["git", "hash-object"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="blob1\n", stderr="")
        if cmd[:2] == ["git", "write-tree"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="tree1\n", stderr="")
        if cmd[:1] == ["git"] and "commit-tree" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout="commit1\n", stderr="")
        if cmd[:2] == ["git", "push"]:
            raise AssertionError("git push must not run when origin/master moved before push")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(refresh.subprocess, "run", fake_run)

    action = refresh.sync_refresh_pr(
        output_path=out,
        run_ids=["48975721957"],
        before=None,
        after=None,
        repo="owner/repo",
        base_commit="base_aaa",
    )
    assert action == "stale-base"
    assert not any(cmd[:2] == ["git", "push"] for cmd in calls)
    assert not any(cmd[:3] == ["gh", "pr", "create"] for cmd in calls)


@pytest.mark.parametrize(
    ("inspected_sha", "expected_lease_oid"),
    [
        ("", ""),  # absent at inspection -> empty lease refuses overwrite of concurrent creation
        ("orphan_sha_456", "orphan_sha_456"),  # pre-existing branch with no PR -> pin inspected SHA
    ],
)
def test_sync_refresh_pr_creation_path_pins_inspected_lease_without_refetch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    inspected_sha: str,
    expected_lease_oid: str,
) -> None:
    """When no open PR exists, sync_refresh_pr inspects the remote branch up front and pins
    that exact SHA (or empty OID if absent) in --force-with-lease, never re-fetching a
    concurrently created branch tip right before push."""
    work = tmp_path / "work"
    work.mkdir()
    out = work / ".test_durations"
    out.write_text('{"tests/a.py::t1": 0.1, "tests/a.py::t2": 0.2}\n', encoding="utf-8")

    push_cmds: list[list[str]] = []

    def fake_run(cmd: list[str], **_kw):
        if cmd[:3] == ["gh", "pr", "list"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="[]", stderr="")
        if cmd[:2] == ["git", "ls-remote"]:
            if "refs/heads/master" in cmd:
                return subprocess.CompletedProcess(
                    cmd, 0, stdout="base_aaa\trefs/heads/master\n", stderr=""
                )
            raise AssertionError("must not re-fetch pr_branch tip after commit construction")
        if cmd[:2] == ["git", "show"]:
            return subprocess.CompletedProcess(cmd, 0, stdout=b"{}\n", stderr=b"")
        if cmd[:2] == ["git", "hash-object"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="blob1\n", stderr="")
        if cmd[:2] == ["git", "write-tree"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="tree1\n", stderr="")
        if cmd[:1] == ["git"] and "commit-tree" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout="commit1\n", stderr="")
        if cmd[:2] == ["git", "push"]:
            push_cmds.append(cmd)
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(refresh, "ROOT", work)
    monkeypatch.setattr(refresh.subprocess, "run", fake_run)
    monkeypatch.setattr(refresh, "_remote_branch_state", lambda _br, _rel: (inspected_sha, None))

    action = refresh.sync_refresh_pr(
        output_path=out,
        run_ids=["48975721957"],
        before=None,
        after=None,
        repo="owner/repo",
        base_commit="base_aaa",
    )
    assert action == "created"
    assert len(push_cmds) == 1
    assert f"--force-with-lease=refs/heads/{refresh.PR_BRANCH}:{expected_lease_oid}" in push_cmds[0]


def test_open_pr_refuses_dirty_checkout_or_external_output_before_closing_pr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Dirty local test deletions or an external --output file must be refused in --open-pr
    mode so they can never falsely close an open refresh PR."""
    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()
    in_repo_out = repo_dir / ".test_durations"
    in_repo_out.write_text('{"tests/a.py::t1": 0.1}\n', encoding="utf-8")
    external_out = tmp_path / "external.json"
    external_out.write_text('{"tests/a.py::t1": 0.1}\n', encoding="utf-8")

    monkeypatch.setattr(refresh, "ROOT", repo_dir)
    monkeypatch.setattr(refresh, "_fetch_base_commit", lambda _base: "base_aaa")

    def _forbid(*_a, **_kw):
        raise AssertionError("must not close PR when checkout is dirty or output is external")

    monkeypatch.setattr(refresh, "close_stale_refresh_pr", _forbid)

    # 1. Dirty local test deletion -> refused before collection / PR closure
    def fake_dirty(cmd: list[str], **_kw):
        if cmd[:3] == ["git", "rev-parse", "HEAD"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="base_aaa\n", stderr="")
        if cmd[:2] == ["git", "status"]:
            return subprocess.CompletedProcess(cmd, 0, stdout=" D tests/test_foo.py\n", stderr="")
        raise AssertionError(f"unexpected call: {cmd}")

    monkeypatch.setattr(refresh.subprocess, "run", fake_dirty)
    with pytest.raises(RuntimeError, match="local modifications"):
        refresh.main(
            [
                "--output",
                str(in_repo_out),
                "--if-coverage-below",
                "0.995",
                "--open-pr",
                "--latest-master-run",
            ]
        )

    # 2. Clean checkout but external --output outside repo -> refused before collection / PR closure
    def fake_clean(cmd: list[str], **_kw):
        if cmd[:3] == ["git", "rev-parse", "HEAD"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="base_aaa\n", stderr="")
        if cmd[:2] == ["git", "status"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        raise AssertionError(f"unexpected call: {cmd}")

    monkeypatch.setattr(refresh.subprocess, "run", fake_clean)
    with pytest.raises(RuntimeError, match="must be inside repository checkout"):
        refresh.main(
            [
                "--output",
                str(external_out),
                "--if-coverage-below",
                "0.995",
                "--open-pr",
                "--latest-master-run",
            ]
        )


def test_sync_refresh_pr_inspects_branch_before_listing_prs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Remote branch state must be inspected before listing open PRs so a concurrent
    publisher opening a sufficient PR cannot have its freshly-pushed SHA adopted as a
    lease and overwritten."""
    work = tmp_path / "work"
    work.mkdir()
    out = work / ".test_durations"
    out.write_text('{"tests/a.py::t1": 0.1, "tests/a.py::t2": 0.2}\n', encoding="utf-8")

    order: list[str] = []
    push_cmds: list[list[str]] = []

    def fake_branch_state(_br: str, _rel: str):
        order.append("branch_state")
        return ("", None)

    def fake_run(cmd: list[str], **_kw):
        if cmd[:3] == ["gh", "pr", "list"]:
            order.append("pr_list")
            return subprocess.CompletedProcess(
                cmd,
                0,
                stdout=json.dumps([{"number": 77, "url": "u", "isCrossRepository": False}]),
                stderr="",
            )
        if cmd[:2] == ["git", "show"]:
            return subprocess.CompletedProcess(cmd, 0, stdout=b"{}\n", stderr=b"")
        if cmd[:2] == ["git", "hash-object"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="blob1\n", stderr="")
        if cmd[:2] == ["git", "write-tree"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="tree1\n", stderr="")
        if cmd[:1] == ["git"] and "commit-tree" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout="commit1\n", stderr="")
        if cmd[:2] == ["git", "push"]:
            push_cmds.append(cmd)
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(refresh, "ROOT", work)
    monkeypatch.setattr(refresh, "_remote_head_sha", lambda _br: "base_aaa")
    monkeypatch.setattr(refresh, "_remote_branch_state", fake_branch_state)
    monkeypatch.setattr(refresh.subprocess, "run", fake_run)

    refresh.sync_refresh_pr(
        output_path=out,
        run_ids=["48975721957"],
        before=None,
        after=None,
        collected={"tests/a.py::t1", "tests/a.py::t2"},
        min_coverage=0.995,
        repo="owner/repo",
        base_commit="base_aaa",
    )
    assert order == ["branch_state", "pr_list"]
    # Because branch was absent at branch_state, the push lease stays empty ("") so git
    # rejects overwriting any branch pushed concurrently before pr_list.
    assert f"--force-with-lease=refs/heads/{refresh.PR_BRANCH}:" in push_cmds[0]


def test_sync_refresh_pr_passes_resolved_output_path_to_hash_object(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A relative output path (e.g. '../.test_durations' from scripts/) must pass its
    resolved absolute path to git hash-object (which runs with cwd=ROOT)."""
    repo_dir = tmp_path / "repo"
    sub_dir = repo_dir / "scripts"
    sub_dir.mkdir(parents=True)
    out = repo_dir / ".test_durations"
    out.write_text('{"tests/a.py::t1": 0.1}\n', encoding="utf-8")

    hash_cmds: list[list[str]] = []

    def fake_run(cmd: list[str], **_kw):
        if cmd[:3] == ["gh", "pr", "list"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="[]", stderr="")
        if cmd[:2] == ["git", "show"]:
            return subprocess.CompletedProcess(cmd, 0, stdout=b"{}\n", stderr=b"")
        if cmd[:2] == ["git", "hash-object"]:
            hash_cmds.append(cmd)
            return subprocess.CompletedProcess(cmd, 0, stdout="blob1\n", stderr="")
        if cmd[:2] == ["git", "write-tree"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="tree1\n", stderr="")
        if cmd[:1] == ["git"] and "commit-tree" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout="commit1\n", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.chdir(sub_dir)
    monkeypatch.setattr(refresh, "ROOT", repo_dir)
    monkeypatch.setattr(refresh, "_remote_head_sha", lambda _br: "base_aaa")
    monkeypatch.setattr(refresh, "_remote_branch_state", lambda _br, _rel: ("", None))
    monkeypatch.setattr(refresh.subprocess, "run", fake_run)

    action = refresh.sync_refresh_pr(
        output_path=Path("../.test_durations"),
        run_ids=["48975721957"],
        before=None,
        after=None,
        repo="owner/repo",
        base_commit="base_aaa",
    )
    assert action == "created"
    assert hash_cmds == [["git", "hash-object", "-w", "--", str(out.resolve())]]
