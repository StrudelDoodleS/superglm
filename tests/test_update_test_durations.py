"""scripts/update_test_durations.py: junit cases map back to the ids pytest-split looks up."""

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


def test_a_push_run_drops_its_coverage_shards_and_a_pull_request_run_keeps_them(
    tmp_path, monkeypatch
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

    monkeypatch.setattr(refresh, "subprocess", fake("push"))
    kept = refresh.download("1", None, tmp_path)
    assert [f.parent.name for f in kept] == ["pytest-Linux-X64-py3.14-1"]
    monkeypatch.setattr(refresh, "subprocess", fake("pull_request"))
    assert len(refresh.download("2", None, tmp_path)) == 2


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

    monkeypatch.setattr(refresh, "collect_non_browser_nodeids", lambda _root=None: collected)

    def _forbid(*_args, **_kwargs):
        raise AssertionError("should not be called when coverage meets threshold")

    monkeypatch.setattr(refresh, "download", _forbid)
    monkeypatch.setattr(refresh, "latest_master_ci_run", _forbid)
    monkeypatch.setattr(refresh, "sync_refresh_pr", _forbid)

    calls: list[list[str]] = []

    def fake_run(cmd: list[str], **_kwargs) -> subprocess.CompletedProcess:
        calls.append(cmd)
        if cmd[:3] == ["gh", "pr", "list"]:
            return subprocess.CompletedProcess(
                cmd,
                0,
                stdout=json.dumps([{"number": 777, "url": "https://github.com/o/r/pull/777"}]),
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
    ("status_stdout", "open_prs", "remote_covered", "expected_action"),
    [
        ("", [], None, "unchanged"),
        (" M .test_durations\n", [], None, "created"),
        (
            " M .test_durations\n",
            [{"number": 999, "url": "https://github.com/o/r/pull/999"}],
            996,  # 99.6% >= 99.5%: keep open PR untouched without force-pushing
            "kept",
        ),
        (
            " M .test_durations\n",
            [{"number": 999, "url": "https://github.com/o/r/pull/999"}],
            990,  # 99.0% < 99.5%: update existing open PR instead of creating duplicate
            "updated",
        ),
    ],
)
def test_sync_refresh_pr_deduplicates_keeps_sufficient_and_skips_unchanged(
    monkeypatch: pytest.MonkeyPatch,
    status_stdout: str,
    open_prs: list[dict],
    remote_covered: int | None,
    expected_action: str,
) -> None:
    """sync_refresh_pr skips unchanged files, opens one PR when none exists, keeps an
    already-sufficient open PR untouched (no force-push), and edits a stale open PR."""
    collected = {f"tests/test_ci_contracts.py::test_{i}" for i in range(1000)}
    remote_payload = (
        json.dumps({nid: 0.05 for nid in sorted(collected)[:remote_covered]})
        if remote_covered is not None
        else ""
    )
    calls: list[list[str]] = []

    def fake_run(cmd: list[str], **_kwargs) -> subprocess.CompletedProcess:
        calls.append(cmd)
        if cmd[:3] == ["git", "status", "--porcelain"]:
            return subprocess.CompletedProcess(cmd, 0, stdout=status_stdout, stderr="")
        if cmd[:3] == ["gh", "pr", "list"]:
            return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(open_prs), stderr="")
        if cmd[:2] == ["git", "show"]:
            return subprocess.CompletedProcess(cmd, 0, stdout=remote_payload, stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(refresh.subprocess, "run", fake_run)

    before = refresh.CoverageReport(collected=1000, missing=("tests/a.py::test_1",) * 6)
    after = refresh.CoverageReport(collected=1000, missing=())
    action = refresh.sync_refresh_pr(
        output_path=refresh.ROOT / ".test_durations",
        run_ids=["48975721957"],
        before=before,
        after=after,
        collected=collected,
        min_coverage=0.995,
        repo="owner/repo",
    )
    assert action == expected_action
    if expected_action == "unchanged":
        assert len(calls) == 1
    elif expected_action == "kept":
        assert not any(cmd[:2] == ["git", "push"] for cmd in calls)
        assert not any(cmd[:2] == ["git", "commit"] for cmd in calls)
        assert not any(cmd[:3] == ["gh", "pr", "edit"] for cmd in calls)
        assert not any(cmd[:3] == ["gh", "pr", "create"] for cmd in calls)
    elif expected_action == "created":
        assert any(cmd[:3] == ["gh", "pr", "create"] for cmd in calls)
        assert not any(cmd[:3] == ["gh", "pr", "edit"] for cmd in calls)
        create_cmd = next(cmd for cmd in calls if cmd[:3] == ["gh", "pr", "create"])
        body = create_cmd[create_cmd.index("--body") + 1]
        assert "Release impact: `release:none`" in body
        assert "TEST_DURATIONS_BOT_TOKEN" in body
        assert "48975721957" in body
    else:
        assert any(cmd[:2] == ["git", "push"] for cmd in calls)
        assert any(cmd[:4] == ["gh", "pr", "edit", "--repo"] for cmd in calls)
        assert not any(cmd[:3] == ["gh", "pr", "create"] for cmd in calls)
