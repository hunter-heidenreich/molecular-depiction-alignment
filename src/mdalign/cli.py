"""Console entry point.

Deliberately thin. The pipeline is driven by the stage-ordered numbered scripts in `scripts/`, so
there is no subcommand surface here to keep in sync with them. This reports the installed version
and confirms the package imports.
"""

import argparse

from mdalign import __version__


def build_parser() -> argparse.ArgumentParser:
    """Construct the top-level argument parser."""
    parser = argparse.ArgumentParser(
        prog="mdalign",
        description="Align molecular depictions to a frozen chemistry encoder.",
    )
    parser.add_argument("--version", action="version", version=f"mdalign {__version__}")
    return parser


def main() -> int:
    """Run the CLI. Returns a process exit code."""
    build_parser().parse_args()
    print(f"mdalign {__version__}")
    print("The pipeline runs through the numbered drivers in scripts/; see the README.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
