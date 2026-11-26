from pathlib import Path
import pandas as pd

CROP_MAP = {
    "app.": "apple", "apple": "apple",
    "pot.": "potato", "potato": "potato",
    "oni.": "onion", "onion": "onion",
}

def clean_training_data(input_path, output_path):
    df = pd.read_csv(input_path)
    df["date"] = pd.to_datetime(df["date"])

    df["crop"] = df["crop"].astype(str).str.strip().str.lower().map(CROP_MAP)

    df.loc[df["chamber"].eq("Chamber 2"), "power_cuts_hours"] /= 60
    df.loc[df["spoilage_pct"].gt(50), "spoilage_pct"] /= 10

    stuck_rows = df["date"].between("2026-02-03", "2026-02-21")
    df = df.loc[~stuck_rows].copy()

    # Recorded after unloading: never use it as a prediction feature.
    df = df.drop(columns=["spoilage_found_at_unloading"])

    df["date"] = df["date"].dt.strftime("%Y-%m-%d")
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return df

if __name__ == "__main__":
    raw_path = Path("data/raw/train.csv")
    if not raw_path.exists():
        raw_path = Path("data/train.csv")
    clean_training_data(raw_path, "data/train_clean.csv")
