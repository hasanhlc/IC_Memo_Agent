"""Secure, auditable importer for real-world Deep-Tech & VC datasets.

Sources:
1. Local Crunchbase snapshot: backend/data/investments_VC.csv (54k+ real startups)
2. EU Open Data Portal (CORDIS Horizon Europe):
   https://cordis.europa.eu/data/cordis-HORIZONprojects-csv.zip
3. US SBA SBIR / STTR Grants (streaming CSV import, structured columns only):
   https://data.www.sbir.gov/awarddatapublic/award_data.csv

Security guarantees:
- Strict TLS verification (verify=True) over HTTPS to official .europa.eu / .gov hosts.
- Safe ZIP extraction: rejects path traversal ('..', absolute paths), non-CSV members,
  and enforces maximum uncompressed size limits (Zip Bomb protection).
- Streaming download with byte limits and SHA-256 provenance logging.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import zipfile
from pathlib import Path
from typing import Any, Dict, List

import httpx
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
EXTERNAL_DIR = DATA_DIR / "external"
PROVENANCE_PATH = DATA_DIR / "dataset_provenance.json"

CORDIS_HORIZON_URL = "https://cordis.europa.eu/data/cordis-HORIZONprojects-csv.zip"
SBIR_AWARDS_URL = "https://data.www.sbir.gov/awarddatapublic/award_data.csv"

MAX_ZIP_BYTES = 100 * 1024 * 1024  # 100 MB compressed limit
MAX_UNCOMPRESSED_BYTES = 450 * 1024 * 1024  # 450 MB uncompressed limit
ALLOWED_HOSTS = {"cordis.europa.eu", "data.www.sbir.gov", "www.sbir.gov"}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _validate_url(url: str) -> None:
    parsed = httpx.URL(url)
    if parsed.scheme != "https" or parsed.host not in ALLOWED_HOSTS:
        raise ValueError(f"Blocked untrusted download URL: {url}")


def download_and_extract_cordis() -> Dict[str, Any]:
    """Safely download and extract CORDIS Horizon Europe CSVs (project.csv, organization.csv)."""
    _validate_url(CORDIS_HORIZON_URL)
    EXTERNAL_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = EXTERNAL_DIR / "cordis-HORIZONprojects-csv.zip"

    hasher = hashlib.sha256()
    total_bytes = 0
    with httpx.Client(verify=True, follow_redirects=True, timeout=60.0) as client:
        with client.stream("GET", CORDIS_HORIZON_URL) as resp:
            resp.raise_for_status()
            final_host = resp.url.host
            if final_host not in ALLOWED_HOSTS:
                raise ValueError(f"Redirected to untrusted host: {final_host}")
            with open(zip_path, "wb") as out_f:
                for chunk in resp.iter_bytes(chunk_size=65536):
                    total_bytes += len(chunk)
                    if total_bytes > MAX_ZIP_BYTES:
                        raise ValueError("CORDIS archive exceeded maximum allowed download size.")
                    hasher.update(chunk)
                    out_f.write(chunk)

    extracted_files: List[str] = []
    total_uncompressed = 0
    target_dir = EXTERNAL_DIR / "cordis_horizon"
    target_dir.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            member_name = info.filename
            # Zip-Slip & symlink protection
            if member_name.startswith("/") or ".." in Path(member_name).parts:
                raise ValueError(f"Unsafe archive path detected: {member_name}")
            if info.is_dir():
                continue
            if not member_name.lower().endswith(".csv"):
                continue
            # Only keep core project and organization tables
            base_name = Path(member_name).name
            if base_name not in {"project.csv", "organization.csv"}:
                continue

            total_uncompressed += info.file_size
            if total_uncompressed > MAX_UNCOMPRESSED_BYTES:
                raise ValueError("CORDIS uncompressed content exceeded safety limit.")

            dest = (target_dir / base_name).resolve()
            if dest.parent != target_dir.resolve():
                raise ValueError(f"Path traversal blocked for {base_name}")

            with zf.open(info, "r") as src, open(dest, "wb") as dst:
                while True:
                    buf = src.read(65536)
                    if not buf:
                        break
                    dst.write(buf)
            extracted_files.append(str(dest.relative_to(DATA_DIR)))

    # Remove zip archive after safe extraction to keep disk clean
    zip_path.unlink(missing_ok=True)

    return {
        "source_url": CORDIS_HORIZON_URL,
        "zip_sha256": hasher.hexdigest(),
        "zip_bytes": total_bytes,
        "extracted_files": extracted_files,
    }


def stream_import_sbir_summary(max_rows: int = 80000) -> Dict[str, Any]:
    """Stream SBIR/STTR CSV and save only structured company/award columns (no raw abstracts)."""
    _validate_url(SBIR_AWARDS_URL)
    EXTERNAL_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = EXTERNAL_DIR / "sbir_awards_clean.csv"

    keep_cols = [
        "Company",
        "Award Title",
        "Agency",
        "Branch",
        "Phase",
        "Program",
        "Award Year",
        "Award Amount",
        "State",
        "Number Employees",
        "Hubzone Owned",
        "Socially and Economically Disadvantaged",
        "Woman Owned",
    ]

    hasher = hashlib.sha256()
    written_rows = 0

    with httpx.Client(verify=True, follow_redirects=True, timeout=120.0) as client:
        with client.stream("GET", SBIR_AWARDS_URL) as resp:
            resp.raise_for_status()
            if resp.url.host not in ALLOWED_HOSTS:
                raise ValueError(f"Redirected to untrusted host: {resp.url.host}")

            # Decode streamed bytes line-by-line safely without holding 367MB in memory
            text_stream = io.TextIOWrapper(
                _HashingByteReader(resp.iter_bytes(chunk_size=65536), hasher),
                encoding="utf-8",
                errors="replace",
                newline="",
            )
            reader = csv.DictReader(text_stream)
            available_cols = [c for c in keep_cols if c in (reader.fieldnames or [])]

            with open(out_csv, "w", encoding="utf-8", newline="") as dst:
                writer = csv.DictWriter(dst, fieldnames=available_cols)
                writer.writeheader()
                for row in reader:
                    writer.writerow({c: row.get(c, "") for c in available_cols})
                    written_rows += 1
                    if written_rows >= max_rows:
                        break

    return {
        "source_url": SBIR_AWARDS_URL,
        "streamed_sha256_prefix": hasher.hexdigest(),
        "rows_saved": written_rows,
        "columns_kept": available_cols,
        "output_file": str(out_csv.relative_to(DATA_DIR)),
    }


class _HashingByteReader(io.RawIOBase):
    """Wrap an httpx byte iterator into a file-like readable stream while hashing bytes."""

    def __init__(self, byte_iter, hasher) -> None:
        self._iter = iter(byte_iter)
        self._hasher = hasher
        self._buf = bytearray()

    def readable(self) -> bool:
        return True

    def readinto(self, b) -> int:
        while len(self._buf) == 0:
            try:
                chunk = next(self._iter)
                self._hasher.update(chunk)
                self._buf.extend(chunk)
            except StopIteration:
                return 0
        n = min(len(b), len(self._buf))
        b[:n] = self._buf[:n]
        del self._buf[:n]
        return n


def inspect_crunchbase_csv() -> Dict[str, Any]:
    """Verify local Crunchbase investments_VC.csv integrity and summary stats."""
    cb_path = DATA_DIR / "investments_VC.csv"
    if not cb_path.exists():
        raise FileNotFoundError(f"Expected local Crunchbase dataset at {cb_path}")
    df = pd.read_csv(cb_path, encoding="latin1", low_memory=False)
    df.columns = [c.strip() for c in df.columns]
    return {
        "file": str(cb_path.relative_to(DATA_DIR)),
        "sha256": _sha256_file(cb_path),
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "status_distribution": df["status"].fillna("unknown").value_counts().to_dict(),
    }


def run_all_imports() -> Dict[str, Any]:
    """Verify local Crunchbase CSV and safely download CORDIS + SBIR open datasets."""
    provenance: Dict[str, Any] = {}
    provenance["crunchbase"] = inspect_crunchbase_csv()
    provenance["cordis_horizon_europe"] = download_and_extract_cordis()
    provenance["sbir_sttr"] = stream_import_sbir_summary(max_rows=120000)

    with open(PROVENANCE_PATH, "w", encoding="utf-8") as f:
        json.dump(provenance, f, ensure_ascii=False, indent=2)
    return provenance


if __name__ == "__main__":
    summary = run_all_imports()
    print(json.dumps(summary, ensure_ascii=False, indent=2))
