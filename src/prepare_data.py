from pathlib import Path
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split

RAW_DIR = Path("data/raw")
IMG_DIR = RAW_DIR / "imagery/realsense_overhead"
OUT_CSV = Path("data/clean_splits.csv")
VAL_RATIO = 0.15
SEED = 42


def parse_metadata(meta_dir: Path) -> pd.DataFrame:
    rows = []
    for csv_path in sorted(meta_dir.glob("dish_metadata_cafe*.csv")):
        with csv_path.open("r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split(",")
                if len(parts) < 6 or not parts[0].startswith("dish_"):
                    continue
                rows.append({
                    "dish_id": parts[0],
                    "calories": float(parts[1]),
                    "mass": float(parts[2]),
                    "fat": float(parts[3]),
                    "carb": float(parts[4]),
                    "protein": float(parts[5]),
                })
    return pd.DataFrame(rows).drop_duplicates(subset="dish_id")


def read_ids(path: Path) -> set[str]:
    return {line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()}


def is_valid_image(dish_id: str) -> bool:
    img_path = IMG_DIR / dish_id / "rgb.png"
    if not img_path.exists():
        return False
    try:
        with Image.open(img_path) as img:
            img.verify()
        return True
    except Exception:
        return False


def main():
    df = parse_metadata(RAW_DIR / "metadata")
    print(f"Total metadata rows parsed: {len(df)}")

    train_ids = read_ids(RAW_DIR / "dish_ids/splits/rgb_train_ids.txt")
    test_ids = read_ids(RAW_DIR / "dish_ids/splits/rgb_test_ids.txt")

    df["split"] = df["dish_id"].map(
        lambda d: "train" if d in train_ids else ("test" if d in test_ids else "unassigned")
    )
    print("\nBefore image matching:")
    print(df["split"].value_counts().to_string())

    df = df[df["split"].isin(["train", "test"])].copy()
    valid_mask = df["dish_id"].map(is_valid_image)
    print(f"\nValid overhead rgb.png matched: {valid_mask.sum()} / {len(df)}")
    df = df[valid_mask].copy()

    target_cols = ["calories", "fat", "carb", "protein"]
    bad_mask = (
        df[target_cols + ["mass"]].isna().any(axis=1)
        | (df["calories"] <= 0)
        | (df["mass"] <= 0)
        | (df[target_cols] < 0).any(axis=1)
    )
    print(f"Dropped anomalous rows (NaN / cal<=0 / mass<=0 / negative): {bad_mask.sum()}")
    df = df[~bad_mask].copy()

    train_df = df[df["split"] == "train"]
    tr_idx, val_idx = train_test_split(train_df.index, test_size=VAL_RATIO, random_state=SEED)
    df.loc[tr_idx, "split"] = "train"
    df.loc[val_idx, "split"] = "val"

    assert df.isna().sum().sum() == 0, "NaN detected!"
    splits = {s: set(df.loc[df["split"] == s, "dish_id"]) for s in ("train", "val", "test")}
    assert not (splits["train"] & splits["val"])
    assert not (splits["train"] & splits["test"])
    assert not (splits["val"] & splits["test"])

    df = df.sort_values(["split", "dish_id"]).reset_index(drop=True)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False)

    print(f"\nSaved {len(df)} clean rows -> {OUT_CSV}")
    print("\nFinal split counts:")
    print(df["split"].value_counts().to_string())
    print("\nTrain target distribution:")
    print(df[df["split"] == "train"][target_cols].describe().round(2).to_string())


if __name__ == "__main__":
    main()
