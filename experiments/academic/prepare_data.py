"""Lock the published test set and rebuild the cleaned development pool.

The original split.csv is not in the repository. The 147 test paths published in
results/test_tahminleri.csv are therefore the locked test set. Cleaning follows
notebook 01: drop unreadable files, images with a side shorter than 50 px, and
exact MD5 duplicates (keep the first path in sorted order). A published test
file is never discarded as a duplicate.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "Recyclable Waste Image Dataset"
TEST_CSV = ROOT / "results" / "test_tahminleri.csv"
OUT_DIR = ROOT / "results" / "cross_validation"
CLASSES = ["Cardboard", "Glass", "Metal", "Paper", "Plastic"]
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".JPG", ".JPEG", ".PNG"}
MIN_SIDE = 50


def rel_key(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def scan_images() -> pd.DataFrame:
    rows = []
    for path in RAW_DIR.rglob("*"):
        if path.suffix.lower() not in {e.lower() for e in IMG_EXT}:
            continue
        if path.parent.name not in CLASSES:
            continue
        rows.append(
            {
                "path": str(path),
                "rel_path": rel_key(path),
                "label": path.parent.name,
                "source": path.parent.parent.name,
            }
        )
    df = pd.DataFrame(rows).sort_values("rel_path").reset_index(drop=True)
    return df


def clean(df: pd.DataFrame, protected: set[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    records = []
    hashes = []
    for path in df.path:
        rel = df.loc[df.path == path, "rel_path"].iloc[0]
        status = "ok"
        digest = None
        try:
            with Image.open(path) as im:
                im.verify()
            with Image.open(path) as im:
                width, height = im.size
            if min(width, height) < MIN_SIDE:
                status = "too_small"
            else:
                digest = hashlib.md5(Path(path).read_bytes()).hexdigest()
        except Exception as exc:  # noqa: BLE001 - recorded, not hidden
            status = f"corrupt:{type(exc).__name__}"
        hashes.append(digest)
        if status != "ok":
            records.append({"rel_path": rel, "reason": status})
    df = df.copy()
    df["md5"] = hashes
    # Exact copies must not sit on both sides of the locked split.
    # If a hash appears in the published test set, every non-test copy is removed.
    # Otherwise the first sorted path is kept.
    test_hashes = set(df.loc[df.rel_path.isin(protected) & df.md5.notna(), "md5"])
    seen_dev = set()
    for rel, digest in zip(df.rel_path, df.md5):
        if digest is None or rel in protected:
            continue
        if digest in test_hashes or digest in seen_dev:
            records.append({"rel_path": rel, "reason": "duplicate"})
        else:
            seen_dev.add(digest)
    removed = pd.DataFrame(records)
    drop = set(removed.rel_path) if len(removed) else set()
    kept = df[~df.rel_path.isin(drop)].reset_index(drop=True)
    return kept, removed


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    raw = scan_images()
    test_pred = pd.read_csv(TEST_CSV)
    test_keys = set(test_pred.rel_path.str.replace("\\", "/", regex=False))
    missing = sorted(test_keys - set(raw.rel_path))
    if missing:
        raise SystemExit(f"{len(missing)} published test paths are not on disk. Example: {missing[:3]}")
    kept, removed = clean(raw, protected=test_keys)
    test_df = kept[kept.rel_path.isin(test_keys)].copy()
    dev_df = kept[~kept.rel_path.isin(test_keys)].copy()
    if len(test_df) != len(test_keys):
        lost = sorted(test_keys - set(test_df.rel_path))
        raise SystemExit(f"Cleaning removed published test files: {lost[:5]}")
    test_df["split"] = "test"
    dev_df["split"] = "dev"
    locked = pd.concat([dev_df, test_df], ignore_index=True)
    locked[["rel_path", "label", "source", "split", "md5"]].to_csv(OUT_DIR / "locked_split.csv", index=False)
    removed.to_csv(OUT_DIR / "cleaning_log.csv", index=False)
    summary = {
        "raw_images": len(raw),
        "removed": len(removed),
        "cleaned": len(kept),
        "dev": len(dev_df),
        "test": len(test_df),
    }
    print(summary)
    print("removed reasons:\n", removed.reason.value_counts().to_string() if len(removed) else "none")
    print("DEV")
    print(dev_df.label.value_counts().reindex(CLASSES).to_string())
    print("TEST")
    print(test_df.label.value_counts().reindex(CLASSES).to_string())


if __name__ == "__main__":
    main()
