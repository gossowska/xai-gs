"""Small helpers for working with SDSS cutout filenames and CSV rows."""

from __future__ import absolute_import

import csv
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
QUERY_RESULTS_DIR = DATA_DIR / "sdss_query_results"
DEFAULT_CSV_PATH = QUERY_RESULTS_DIR / "DR12_spec_phot_sample_of_2000_gaboss_0.csv"


def _resolve_cutout_path(npy_filename):
    path = Path(npy_filename)
    if path.is_file():
        return path

    if path.is_absolute():
        return path

    for folder in (DATA_DIR, DATA_DIR / "galaxies", DATA_DIR / "stars"):
        candidate = folder / path.name
        if candidate.is_file():
            return candidate

    return path


def _resolve_csv_path(csv_filename):
    if csv_filename is None:
        return DEFAULT_CSV_PATH

    path = Path(csv_filename)
    if path.is_file() or path.is_absolute():
        return path

    candidate = QUERY_RESULTS_DIR / path.name
    if candidate.is_file():
        return candidate

    return path


def find_row(npy_filename, csv_filename):
    """Return the 1-based CSV line number for the row matching a cutout file.

    The SDSS cutout files are named like ``GALAXY.48x48.<objID>.npy``.
    This function extracts ``<objID>`` from the filename, finds the matching
    ``objID`` value in the CSV, and returns its line number in the file.

    The header is line 1, so the first data row is line 2.
    """

    npy_path = _resolve_cutout_path(npy_filename)
    csv_path = _resolve_csv_path(csv_filename)

    base = npy_path.name
    parts = base.split(".")
    if len(parts) < 4 or parts[-1].lower() != "npy":
        raise ValueError("expected a filename like <class>.48x48.<objID>.npy")

    obj_id = parts[-2]

    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for line_no, row in enumerate(reader, start=2):
            if str(row.get("objID")) == obj_id:
                return line_no

    raise ValueError("objID {} not found in {}".format(obj_id, csv_path))
