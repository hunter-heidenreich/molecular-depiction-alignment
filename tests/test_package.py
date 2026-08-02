"""Smoke tests for packaging.

These exist so the src layout, package discovery, and console entry point are verified by CI from
the first commit rather than found broken later.
"""

import subprocess
import sys

import mdalign


def test_version_is_exposed_when_package_imported():
    assert isinstance(mdalign.__version__, str)
    assert mdalign.__version__


def test_all_subpackages_import_when_package_installed():
    for name in ("align", "config", "data", "eval", "towers"):
        __import__(f"mdalign.{name}")


def test_cli_reports_version_when_invoked_as_module():
    result = subprocess.run(
        [sys.executable, "-m", "mdalign.cli", "--version"],
        capture_output=True,
        text=True,
        check=True,
    )

    assert mdalign.__version__ in result.stdout
