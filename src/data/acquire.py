"""Official UCI Bike Sharing dataset acquisition with SHA-256 verification."""

from __future__ import annotations

import hashlib
import io
import json
import logging
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import pandas as pd
import requests

from src.config import AppConfig, load_config

logger = logging.getLogger(__name__)


def verify_official_uci_url(url: str) -> None:
    """Validate that a dataset URL points strictly to official UCI servers.

    Args:
        url: Candidate download URL.

    Raises:
        ValueError: If the URL is not HTTPS on ``archive.ics.uci.edu``.
    """
    parsed = urlparse(url)
    if parsed.scheme.lower() != "https" or parsed.netloc.lower() != "archive.ics.uci.edu":
        raise ValueError(
            f"Rejected non-official dataset URL: {url!r}. "
            "Only official UCI URLs (https://archive.ics.uci.edu/...) are allowed."
        )


def compute_sha256(file_path: str | Path) -> str:
    """Compute the SHA-256 hex digest of a file using 64 KB streaming chunks.

    Args:
        file_path: Path to the target file.

    Returns:
        Lowercase hexadecimal SHA-256 digest string.
    """
    path = Path(file_path)
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def _extract_archive_members(
    zf: zipfile.ZipFile,
    raw_dir: Path,
    overwrite: bool,
) -> list[Path]:
    """Extract raw dataset files untouched into ``raw_dir``, handling nested zips."""
    extracted: list[Path] = []
    for info in zf.infolist():
        if info.is_dir():
            continue
        member_name = Path(info.filename).name
        if not member_name:
            continue

        if member_name.lower().endswith(".zip"):
            nested_bytes = zf.read(info.filename)
            with zipfile.ZipFile(io.BytesIO(nested_bytes)) as nested_zf:
                extracted.extend(_extract_archive_members(nested_zf, raw_dir, overwrite))
            continue

        target_path = raw_dir / member_name
        if target_path.exists() and not overwrite:
            logger.info("Raw file already exists and overwrite=False: %s", target_path)
            extracted.append(target_path)
            continue

        raw_bytes = zf.read(info.filename)
        with target_path.open("wb") as out_fh:
            out_fh.write(raw_bytes)
        extracted.append(target_path)
    return extracted


def download_uci_dataset(
    config: AppConfig,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Download the official UCI Bike Sharing dataset into ``data/raw/``.

    Downloads the ZIP archive from ``config.dataset.official_urls`` in order,
    extracts raw files untouched, computes SHA-256 checksums and CSV shapes, and
    saves provenance metadata to ``reports/dataset_metadata.json``.

    Args:
        config: Validated application configuration.
        overwrite: Whether to overwrite existing files in ``data/raw/``.

    Returns:
        Metadata dictionary containing source URL, UTC download timestamp, and
        per-file integrity/dimension summaries.

    Raises:
        RuntimeError: If all configured official UCI URLs fail.
    """
    raw_dir = config.dataset.raw_dir
    raw_dir.mkdir(parents=True, exist_ok=True)
    config.reports.reports_dir.mkdir(parents=True, exist_ok=True)

    downloaded_url: str | None = None
    archive_bytes: bytes | None = None
    errors: list[str] = []

    for url in config.dataset.official_urls:
        verify_official_uci_url(url)
        try:
            logger.info("Attempting official UCI download from %s", url)
            response = requests.get(url, timeout=60)
            response.raise_for_status()
            archive_bytes = response.content
            downloaded_url = url
            break
        except requests.RequestException as exc:
            logger.warning("Download failed for %s: %s", url, exc)
            errors.append(f"{url}: {exc}")

    if archive_bytes is None or downloaded_url is None:
        raise RuntimeError(
            "Failed to download dataset from all official UCI URLs: "
            + "; ".join(errors)
        )

    with zipfile.ZipFile(io.BytesIO(archive_bytes)) as zf:
        extracted_paths = _extract_archive_members(zf, raw_dir, overwrite=overwrite)

    downloaded_at_utc = datetime.now(timezone.utc).isoformat()
    files_metadata: dict[str, dict[str, Any]] = {}

    for file_path in sorted(set(extracted_paths), key=lambda p: p.name.lower()):
        entry: dict[str, Any] = {
            "filename": file_path.name,
            "path": file_path.as_posix(),
            "size_bytes": file_path.stat().st_size,
            "sha256": compute_sha256(file_path),
        }
        if file_path.suffix.lower() == ".csv":
            df = pd.read_csv(file_path)
            entry["rows"] = int(df.shape[0])
            entry["columns"] = int(df.shape[1])
            entry["column_names"] = [str(c) for c in df.columns]
        files_metadata[file_path.name] = entry

    metadata: dict[str, Any] = {
        "source_page": config.dataset.source_page,
        "downloaded_url": downloaded_url,
        "downloaded_at_utc": downloaded_at_utc,
        "raw_directory": raw_dir.as_posix(),
        "immutability_note": "Raw files extracted verbatim; never edited in-place.",
        "files": files_metadata,
    }

    metadata_path = config.reports.reports_dir / "dataset_metadata.json"
    with metadata_path.open("w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2)

    logger.info("Saved dataset metadata to %s", metadata_path)
    return metadata


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
    cfg = load_config()
    result = download_uci_dataset(cfg, overwrite=False)
    print(json.dumps(result, indent=2))
