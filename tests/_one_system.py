"""Marker for tests whose outcome does not depend on the operating system or CPU."""

import os
import platform
import sys

import pytest

# Pull-request CI runs these tests on Linux x86-64 only; nightly, manual and local runs
# include them on every system.
one_system = pytest.mark.skipif(
    os.environ.get("GITHUB_EVENT_NAME") == "pull_request"
    and (sys.platform, platform.machine()) != ("linux", "x86_64"),
    reason="pull-request CI runs this on Linux x86-64 only; nightly CI runs it on every system",
)
