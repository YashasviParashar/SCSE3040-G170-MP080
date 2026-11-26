
import pandas as pd

tr = pd.read_csv("data/train.csv")
ho = pd.read_csv("data/holdout_features.csv")

print("Train columns:", tr.columns.tolist())
print("Holdout columns:", ho.columns.tolist())

print("\nCorrelation:")
print(tr.corr(numeric_only=True)["spoilage_pct"])

print("\nMissing from holdout:")
print(set(tr.columns) - set(ho.columns))
