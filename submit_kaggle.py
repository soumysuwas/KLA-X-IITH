"""
Convert Modal predictions → Kaggle submission.csv

Usage:
    python submit_kaggle.py --pred-dir ./predictions/nafnet
    python submit_kaggle.py --pred-dir ./predictions/restormer

The script:
1. Reads all 400 .npy files from pred-dir
2. Validates: shape (256,256), dtype float32, no NaN/Inf
3. Encodes to base64
4. Writes submission.csv with columns [id, npy_base64]
"""

import os
import sys
import numpy as np
import base64
import pandas as pd
from io import BytesIO
from pathlib import Path
import argparse


def validate_prediction(arr: np.ndarray, filename: str):
    """Strict validation — fail loudly before submitting garbage."""
    assert arr.ndim == 2, \
        f"{filename}: Expected 2D array, got {arr.ndim}D"
    assert arr.shape == (256, 256), \
        f"{filename}: Expected (256,256), got {arr.shape}"
    assert arr.dtype == np.float32, \
        f"{filename}: Expected float32, got {arr.dtype}"
    assert not np.any(np.isnan(arr)), \
        f"{filename}: Contains NaN values!"
    assert not np.any(np.isinf(arr)), \
        f"{filename}: Contains Inf values!"
    assert arr.min() >= -0.01, \
        f"{filename}: Values below 0 (min={arr.min():.4f}) — clip before saving"
    assert arr.max() <= 1.01, \
        f"{filename}: Values above 1 (max={arr.max():.4f}) — clip before saving"


def make_submission(pred_dir: str, output_csv: str = "submission.csv", n_expected: int = 400):
    pred_dir = Path(pred_dir)
    files = sorted([f for f in pred_dir.glob("*.npy")])

    if len(files) != n_expected:
        print(f"[WARNING] Expected {n_expected} files, found {len(files)}")
        if len(files) == 0:
            sys.exit("[ERROR] No .npy files found!")

    print(f"[Submit] Processing {len(files)} files from {pred_dir}")

    rows = []
    for idx, path in enumerate(files, start=1):
        arr = np.load(path)

        # Clip to [0,1] as final safety step, then validate
        arr = np.clip(arr, 0.0, 1.0).astype(np.float32)
        validate_prediction(arr, path.name)

        # Encode to base64
        buffer = BytesIO()
        np.save(buffer, arr)
        encoded = base64.b64encode(buffer.getvalue()).decode()
        rows.append({"id": idx, "npy_base64": encoded})

        if idx % 50 == 0:
            print(f"  [{idx}/{len(files)}] {path.name} ✓")

    df = pd.DataFrame(rows)
    df.to_csv(output_csv, index=False)
    print(f"\n[Submit] ✅ Created {output_csv} with {len(df)} rows")
    print(f"[Submit] File size: {os.path.getsize(output_csv) / 1e6:.1f} MB")
    return output_csv


def download_from_modal_and_submit(model_name: str = "nafnet"):
    """
    Download predictions from Modal volume → local → generate submission.csv
    Run this after inference on Modal.
    """
    import subprocess

    local_pred_dir = f"./predictions/{model_name}"
    os.makedirs(local_pred_dir, exist_ok=True)

    print(f"[Submit] Downloading predictions from Modal volume...")
    # Modal volume download
    cmd = [
        "modal", "volume", "get",
        "klaxiith",
        f"predictions/{model_name}/",
        local_pred_dir,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print("[ERROR] Modal download failed:")
        print(result.stderr)
        sys.exit(1)

    print(f"[Submit] Downloaded to {local_pred_dir}")
    output_csv = f"submission_{model_name}.csv"
    make_submission(local_pred_dir, output_csv)
    return output_csv


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate Kaggle submission.csv")
    parser.add_argument("--pred-dir", type=str, help="Local directory with .npy predictions")
    parser.add_argument("--from-modal", type=str, default=None,
                        help="Download from Modal volume: 'nafnet' or 'restormer'")
    parser.add_argument("--output", type=str, default="submission.csv")
    args = parser.parse_args()

    if args.from_modal:
        download_from_modal_and_submit(args.from_modal)
    elif args.pred_dir:
        make_submission(args.pred_dir, args.output)
    else:
        print("Usage:")
        print("  python submit_kaggle.py --pred-dir ./predictions/nafnet")
        print("  python submit_kaggle.py --from-modal nafnet")
