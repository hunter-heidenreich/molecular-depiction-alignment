"""Fetching source files, and checksumming them for the MANIFEST.

Every dataset is downloaded, not vendored, so the MANIFEST records a sha256 for each. PubChem
regenerates its bulk files regularly, so a URL is not a stable identifier; the checksum lets a clone
verify it consumed the same bytes.

Downloads are idempotent. A completed file is never re-fetched, and an in-flight one is written to
`.part` and renamed on success, so an interrupted transfer is never mistaken for a complete one.
"""

import hashlib
import urllib.request
from collections.abc import Callable
from pathlib import Path


def download(
    url: str,
    dest: Path | None = None,
    chunk_bytes: int = 1 << 20,
    on_progress: Callable[[int, int], None] | None = None,
) -> tuple[Path, str]:
    """Download a file, skipping the work if it is already present.

    Writes to `.part` and renames on success, so no partial file looks complete.

    Args:
        url: Source URL.
        dest: Destination path. Defaults to `data/raw/<filename>`.
        chunk_bytes: Read size.
        on_progress: Called with `(bytes_so_far, total_bytes)`. Reporting is the
            caller's job; this module has no output channel of its own.

    Returns:
        The destination path and the file's sha256.
    """
    if dest is None:
        dest = Path("data/raw") / url.rsplit("/", 1)[-1]
    dest.parent.mkdir(parents=True, exist_ok=True)

    if dest.exists():
        return dest, sha256_of(dest)

    partial = dest.with_suffix(dest.suffix + ".part")
    digest = hashlib.sha256()
    with urllib.request.urlopen(url) as response, partial.open("wb") as handle:
        total = int(response.headers.get("Content-Length", 0))
        seen = 0
        while chunk := response.read(chunk_bytes):
            handle.write(chunk)
            digest.update(chunk)
            seen += len(chunk)
            if on_progress is not None:
                on_progress(seen, total)

    partial.rename(dest)
    return dest, digest.hexdigest()


def sha256_of(path: Path, chunk_bytes: int = 1 << 20) -> str:
    """Checksum a file, for the MANIFEST."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_bytes):
            digest.update(chunk)
    return digest.hexdigest()
