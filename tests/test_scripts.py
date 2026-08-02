"""Every driver in `scripts/` must at least import and parse arguments.

Scripts deliberately hold no logic worth testing, which is why there are no behavioural tests for
them. But "no logic" is not "no failure modes". When `download` and `sha256_of` moved from
`mdalign.data.pubchem` to `mdalign.data.download`, `scripts/11_dedup_eval_sets.py` was updated and
`scripts/10_sample_pubchem.py` was not. Nothing caught it: the script has no tests, and its output
artifact already existed, so nobody re-ran it. A headline artifact could then not be regenerated
from the committed script that claims to produce it, a reproducibility failure and exactly what the
scripts convention ("idempotent, re-runnable") exists to prevent.

These tests are deliberately shallow. `--help` exercises module import and parser construction and
nothing else, which is the whole class of bug above and costs almost nothing to check.
"""

import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPTS = sorted((REPO / "scripts").glob("[0-9]*.py"))


def test_scripts_are_discovered():
    """A glob that silently matched nothing would make every test below vacuous."""
    assert SCRIPTS


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda path: path.stem)
def test_script_imports_and_builds_its_parser(script: Path):
    """`--help` fails on a bad import, a bad parser, or a syntax error."""
    result = subprocess.run(
        [sys.executable, str(script), "--help"],
        capture_output=True,
        text=True,
        cwd=REPO,
        check=False,
    )

    assert result.returncode == 0, f"{script.name} --help failed:\n{result.stderr}"
    assert "usage:" in result.stdout
