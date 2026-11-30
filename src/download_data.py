"""Download the IBM Telco Customer Churn dataset into data/raw/.

Usage (from the project root):
    python -m src.download_data

The canonical source is Kaggle, which requires a login, so this script
downloads IBM's own public copy of the same file from GitHub instead. If that
fails, it prints manual download instructions. It never substitutes another
dataset.
"""

from __future__ import annotations

import sys
import urllib.request

import pandas as pd

from src.utils import RAW_DATA_PATH, ensure_dir

IBM_GITHUB_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)
EXPECTED_SHAPE = (7043, 21)

MANUAL_INSTRUCTIONS = f"""
Automatic download failed. Download the file manually:
  1. Go to https://www.kaggle.com/datasets/blastchar/telco-customer-churn
  2. Sign in and click 'Download'.
  3. Unzip and copy WA_Fn-UseC_-Telco-Customer-Churn.csv to:
     {RAW_DATA_PATH}
"""


def main() -> int:
    if RAW_DATA_PATH.exists():
        print(f"Dataset already present: {RAW_DATA_PATH}")
        return 0

    ensure_dir(RAW_DATA_PATH.parent)
    try:
        print(f"Downloading from {IBM_GITHUB_URL} ...")
        urllib.request.urlretrieve(IBM_GITHUB_URL, RAW_DATA_PATH)
    except Exception as exc:  # network errors, HTTP errors, etc.
        print(f"Download error: {exc}")
        print(MANUAL_INSTRUCTIONS)
        return 1

    df = pd.read_csv(RAW_DATA_PATH)
    if df.shape != EXPECTED_SHAPE:
        RAW_DATA_PATH.unlink()
        print(f"Unexpected shape {df.shape}; expected {EXPECTED_SHAPE}. File removed.")
        print(MANUAL_INSTRUCTIONS)
        return 1

    print(f"Saved {df.shape[0]} rows x {df.shape[1]} columns to {RAW_DATA_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
