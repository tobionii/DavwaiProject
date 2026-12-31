from pathlib import Path
import pandas as pd

# project path anchor
BASE_DIR = Path(__file__).resolve().parent.parent

# filepaths
demo_path = BASE_DIR / "data" / "raw" / "DEMO_L.xpt"
diq_path = BASE_DIR / "data" / "raw" / "DIQ_L.xpt"
ghb_path = BASE_DIR / "data" / "raw" / "GHB_L.xpt"
bmx_path = BASE_DIR / "data" / "raw" / "BMX_L.xpt"
output_path = BASE_DIR / "data" / "processed" / "demo_ghb_bmx_diq_merged.csv"


def inspect_table(df, name):
    """Print quick shape, columns, and SEQN sanity checks for a table."""
    print(f"\n--- {name} ---")
    print("Shape:", df.shape)
    print("Columns:", df.columns.tolist())
    if "SEQN" in df.columns:
        print("SEQN dtype:", df["SEQN"].dtype)
        print("SEQN nulls:", df["SEQN"].isna().sum())       # alias for isnull()
        print("SEQN duplicates:", df["SEQN"].duplicated().sum())
    else:
        print("WARNING: SEQN column not found!")


# load xpt data
demo = pd.read_sas(demo_path, format="xport")
ghb = pd.read_sas(ghb_path, format="xport")
diq = pd.read_sas(diq_path, format="xport")
bmx = pd.read_sas(bmx_path, format="xport")

inspect_table(demo, "DEMO_L")
inspect_table(ghb, "GHB_L")
inspect_table(diq, "DIQ_L")
inspect_table(bmx, "BMX_L")

# merge demo and ghb, also merge bmx body measurements and diq diabetes questionnaire
merged = pd.merge(demo, ghb, on="SEQN", how="left", validate="one_to_one")
merged = merged.merge(bmx, on="SEQN", how="left", validate="one_to_one")
merged = merged.merge(diq, on="SEQN", how="left", validate="one_to_one")

inspect_table(merged, "Merged")

# Check for column collisions and print the missing vals
coll = [column for column in merged.columns if column.endswith(("_x", "_y"))]
print("Column collisions:", coll)

# missing vals in ghb
ghb_cols = [c for c in ghb.columns if c != "SEQN"]
print(merged[ghb_cols].isna().sum())
bmx_cols = [c for c in bmx.columns if c != "SEQN"]
print(merged[bmx_cols].isna().sum())
diq_cols = [c for c in diq.columns if c != "SEQN"]
print(merged[diq_cols].isna().sum())

KEEP_COLS = ['SEQN', 'RIDAGEYR', 'BMXBMI', 'BMXWAIST', 'RIAGENDR', 'RIDRETH3', 'LBXGH', 'DIQ010']
merged = merged[KEEP_COLS].copy()

merged = merged[merged['RIDAGEYR'] >= 20].copy()
print(f"Rows after 20+ filter: {len(merged)}")

both_unknown = merged['LBXGH'].isna() & ~merged['DIQ010'].isin([1, 2, 3])
print(f"\nRows flagged as both_unknown (to drop): {both_unknown.sum()}")

merged = merged[~both_unknown].copy()
merged['diabetes'] = ((merged['LBXGH'] >= 6.5) | (merged['DIQ010'] == 1)).astype(int)
print(f"Rows after removing both_unknown: {len(merged)}")

merged['cycle'] = '2021-2023'

print("\n--- Diabetes counts & rate ---")
print(merged['diabetes'].value_counts().sort_index())
print(f"Diabetes rate: {merged['diabetes'].mean():.3f}")

print("\n--- Missing values (all kept columns) ---")
print(merged.isna().sum())

ds = ['RIDAGEYR', 'BMXBMI', 'BMXWAIST', 'LBXGH']
print("\n--- Numeric summary ---")
print(merged[ds].describe())

print("\n--- Category code counts ---")
for col in ['RIAGENDR', 'RIDRETH3', 'DIQ010']:
    print(f"\n{col}:")
    print(merged[col].value_counts(dropna=False).sort_index())

print("\n--- DIQ010 vs diabetes crosstab (-1 = NaN) ---")
print(pd.crosstab(merged['DIQ010'].fillna(-1), merged['diabetes']))

# Save output cleanly (make sure data/processed/ exists first)
output_path.parent.mkdir(parents=True, exist_ok=True)
merged.to_csv(output_path, index=False)  # index=False avoids an extra 0,1,2... column
print(f"\nSaved merged file to: {output_path}")
