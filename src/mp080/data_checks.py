import pandas as pd

SENTINELS = (-1, -999, 999, 9999)

def _longest_constant_run(df, column):
    x = df[["date", column]].copy()
    x["date"] = pd.to_datetime(x["date"])
    x = x.sort_values("date").reset_index(drop=True)
    values = x[column]
    best_start = best_end = 0
    start = 0
    for i in range(1, len(x) + 1):
        if i == len(x) or values.iloc[i] != values.iloc[start]:
            if i - start > best_end - best_start:
                best_start, best_end = start, i
            start = i
    return {
        "length": best_end - best_start,
        "start_date": x.loc[best_start, "date"].strftime("%Y-%m-%d"),
        "end_date": x.loc[best_end - 1, "date"].strftime("%Y-%m-%d"),
        "value": values.iloc[best_start],
    }

def check_data(train_path, holdout_path):
    df = pd.read_csv(train_path)
    holdout = pd.read_csv(holdout_path)

    missing = set(df.columns) - set(holdout.columns)
    leak = "spoilage_found_at_unloading" if "spoilage_found_at_unloading" in missing else None

    medians = df.groupby("chamber")["power_cuts_hours"].median()
    unit_group = medians.idxmax()

    sentinels = [
        {"column": c, "value": v, "count": int(df[c].eq(v).sum())}
        for c in df.select_dtypes(include="number").columns
        for v in SENTINELS if df[c].eq(v).any()
    ]

    sensor_candidates = {
        c: _longest_constant_run(df, c)
        for c in ["door_openings_per_day"]
    }
    stuck_column, stuck_run = max(sensor_candidates.items(), key=lambda item: item[1]["length"])

    crop = df["crop"].astype(str).str.strip().str.lower().replace(
        {"app.": "apple", "pot.": "potato", "oni.": "onion"}
    )

    return {
        "leaking_column": {"present": leak is not None, "column": leak},
        "unit_mixup": {
            "present": bool(medians.max() > medians.median() * 10),
            "column": "power_cuts_hours",
            "group_value": unit_group,
            "factor": 60 if unit_group == "Chamber 2" else None,
            "group_medians": medians.to_dict(),
        },
        "sentinel_value": {"present": bool(sentinels), "matches": sentinels},
        "duplicate_rows": {"present": bool(df.duplicated().sum()), "count": int(df.duplicated().sum())},
        "stuck_sensor": {
            "present": stuck_run["length"] >= 30,
            "column": stuck_column,
            "start_date": stuck_run["start_date"],
            "end_date": stuck_run["end_date"],
            "run_length": stuck_run["length"],
            "value": stuck_run["value"],
        },
        "target_typos": {"present": bool(df["spoilage_pct"].gt(50).any()), "count": int(df["spoilage_pct"].gt(50).sum())},
        "spelling_variants": {"present": df["crop"].nunique() > crop.nunique(), "column": "crop", "true_levels": int(crop.nunique())},
    }
