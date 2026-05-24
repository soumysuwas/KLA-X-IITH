"""
Weighted ensemble of best local predictions.

Best individual scores:
  nafnet_v3 (ep190): 0.87601  <- primary
  nafnet_ep150 (ep104 Phase1): was 0.87237 <- but destroyed/overwritten
  
The two best models we have are nafnet_v3 and restormer_interim.
Real ensemble power comes when models are DIVERSE (different errors).
NAFNet and Restormer architectures are fundamentally different → should ensemble well.

Weight scheme: model with higher score gets higher weight.
Also try: linear regression-based stacking if we had validation set.
"""
import numpy as np
from pathlib import Path

def load_preds(pred_dir: str) -> dict:
    """Load all .npy predictions from a directory."""
    d = {}
    for f in sorted(Path(pred_dir).glob("*.npy")):
        arr = np.load(str(f)).astype(np.float32)
        d[f.name] = arr
    return d


def weighted_ensemble(pred_dirs_weights: list, output_dir: str):
    """
    Weighted average ensemble.
    pred_dirs_weights: list of (pred_dir, weight)
    """
    print(f"\n=== Weighted Ensemble ===")
    for d, w in pred_dirs_weights:
        n = len(list(Path(d).glob("*.npy")))
        print(f"  {d}: {n} files, weight={w:.2f}")

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Get file list from first dir
    first_dir = pred_dirs_weights[0][0]
    files = sorted(Path(first_dir).glob("*.npy"))

    total_weight = sum(w for _, w in pred_dirs_weights)
    
    for f in files:
        combined = None
        for pred_dir, weight in pred_dirs_weights:
            arr_path = Path(pred_dir) / f.name
            if not arr_path.exists():
                print(f"  WARNING: {arr_path} missing, skipping")
                continue
            arr = np.load(str(arr_path)).astype(np.float32)
            if combined is None:
                combined = (weight / total_weight) * arr
            else:
                combined += (weight / total_weight) * arr

        combined = np.clip(combined, 0.0, 1.0).astype(np.float32)
        np.save(str(out / f.name), combined)

    final_count = len(list(out.glob("*.npy")))
    print(f"\n✅ Ensemble saved {final_count} predictions → {out}")
    return str(out)


if __name__ == "__main__":
    import os
    base = "/Users/suwas/Desktop/Antigravity/KLAxIITH/predictions"

    # Available predictions:
    available = {}
    for d in Path(base).iterdir():
        if d.is_dir():
            n = len(list(d.glob("*.npy")))
            if n > 0:
                available[d.name] = n
                print(f"  {d.name}: {n} .npy files")

    print("\nBuilding ensemble...")
    
    # Best: nafnet_v3 (0.876) heavily weighted + restormer_interim (0.853) lightly
    # This might not help much, but worth trying
    ensemble_dir = weighted_ensemble(
        pred_dirs_weights=[
            (f"{base}/nafnet_v3",         0.876),   # weight = score
            (f"{base}/restormer_interim", 0.853),   # weight = score
        ],
        output_dir=f"{base}/ensemble_v3_restint",
    )
    print(f"\nEnsemble dir: {ensemble_dir}")
    print("Run submit_kaggle.py to generate submission CSV")
